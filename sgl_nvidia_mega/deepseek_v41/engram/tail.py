# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot engram_tail: an Engram layer's gate and attention input in one launch at 1-8 rows.

Problem. With slot engram_publish an Engram layer runs, after hop B wrote the streams and
in series on the main stream: the mailbox collect of the layer's WKV rows, SGLang's
Triton gate and the attention boundary's combine + RMSNorm + MXFP8 quant (about 12.7 us
from hop B's end to wqkv_a at layer 1, 15.9 us at layer 14).

Responsibility. :class:`EngramTail` launches ``tail.cu`` as hop B's programmatic
dependent: before its PDL wait it polls the layer's WKV rows from this rank's mailbox
(the words carry their epoch tag, and the Engram stream published them long before) and
advances the mailbox epoch as the collect does; after it, the gate, the gated streams and
the attention input (BF16 rows, E4M3 values, swizzled UE8M0 scales). The combine uses the
carried pre-mix, which weights streams, not rows (SGLang's ``HcState.with_residual``
keeps it), so the attention's own mix coefficients stay on the stats stream. Every
output is the stock kernels' bit for bit (``tail.cu`` says how); the build checks it at
every width the slot serves and leaves the slot off where it is not.
"""

from __future__ import annotations

import ctypes
import functools
import struct
from pathlib import Path

import torch

from sgl_nvidia_mega.common.jit import compile_source, launch, load

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/engram.py": ("q_weight", "k_weight", "eps", "clamp_value"),
    "srt/layers/layernorm.py": (
        "weight",
        "variance_epsilon",
        "cast_x_before_out_mul",
        "variance_size_override",
    ),
}

SOURCE = Path(__file__).resolve().parent / "tail.cu"
SYMBOL = "dsv41_engram_tail"
NVRTC_OPTIONS = ("-std=c++17", "-default-device")
THREADS = 256  # tail.cu kThreads
HIDDEN, HC = 5120, 4  # tail.cu kHidden, kHc
# the stock combine's quantized path covers one 128-row scale tile; the mailbox up to 8
MAX_ROWS = 8
SCALE_BYTES = (HIDDEN // 32) * 128  # one 128-row tile of 128x4 scales


@functools.cache
def _kernel(device_index: int):
    major, minor = torch.cuda.get_device_capability(device_index)
    cubin = compile_source(
        SOURCE.read_text(), "engram_tail", f"sm_{major}{minor}a", NVRTC_OPTIONS
    )
    with torch.cuda.device(device_index):
        return load(cubin, SYMBOL, (THREADS, 1, 1), 0)


def f32(value: float) -> float:
    """``value`` rounded to FP32, as Triton rounds a float constexpr."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


class _Layer:
    """One Engram layer's tail operands: its mailbox region, the gate's weights and
    constants, and the attention input norm."""

    def __init__(self, engram, norm, payload: int, control: int):
        self.payload, self.control = payload, control
        # Triton's q_weight * k_weight in FP32 (exact for BF16 weights, one rounding for
        # FP32 ones, as the kernel's own product)
        self.weight = (
            engram.q_weight.detach().float() * engram.k_weight.detach().float()
        ).contiguous()
        self.gate_eps = f32(engram.eps)
        self.clamp = f32(engram.clamp_value)
        self.norm_weight = norm.weight.detach()
        self.norm_eps = f32(norm.variance_epsilon)


def reason(engram, norm) -> str:
    """Why the tail cannot serve this Engram layer, or "": the shapes and dtypes the
    kernel (and the stock combine it stands in for) take."""
    w = norm.weight
    if tuple(engram.q_weight.shape) != (HC, HIDDEN) or tuple(engram.k_weight.shape) != (
        HC,
        HIDDEN,
    ):
        return (
            f"the gate weights are {tuple(engram.q_weight.shape)}, not {(HC, HIDDEN)}"
        )
    if engram.q_weight.dtype not in (torch.bfloat16, torch.float32) or (
        engram.k_weight.dtype not in (torch.bfloat16, torch.float32)
    ):
        return "the gate weights are not BF16 or FP32"
    if (
        w.dtype != torch.bfloat16
        or tuple(w.shape) != (HIDDEN,)
        or not w.is_contiguous()
        or getattr(norm, "cast_x_before_out_mul", False)
        or getattr(norm, "variance_size_override", None) is not None
    ):
        return "the attention norm is not the fused combine's BF16 [5120] RMSNorm"
    return ""


class EngramTail:
    """The tail of the Engram layers ``layers`` {layer id: (engram, attention norm)} on
    the mailboxes of ``exchange`` (engram/exchange.py)."""

    def __init__(self, exchange, layers: dict, early_trigger: bool = True):
        if exchange.n != (HC + 1) * HIDDEN:
            raise ValueError(f"{exchange.n} WKV columns, not {(HC + 1) * HIDDEN}")
        self.exchange = exchange
        self.device = exchange.device
        base = exchange.buffer.data_ptr()
        self.layers = {
            i: _Layer(
                e, norm, base + exchange.offsets[i][0], base + exchange.offsets[i][1]
            )
            for i, (e, norm) in sorted(layers.items())
        }
        # the dependents (wqkv_a, the attention's mix coefficients) launch at the start
        # and wait for the whole grid, as after hop B's quantized consumer
        self.early_trigger = early_trigger
        self.max_rows = min(MAX_ROWS, exchange.max_rows)
        self.kernel = _kernel(self.device.index)
        self.inv_sqrt_d = f32(HIDDEN**-0.5)

    def takes(self, layer_id: int, streams: torch.Tensor, pre) -> bool:
        """Whether this call fits: an Engram layer of the tail, 1-8 rows, the streams
        contiguous [rows, 4, 5120] BF16 and the carried pre-mix [rows, 4] FP32."""
        rows = streams.shape[0]
        return (
            layer_id in self.layers
            and 0 < rows <= self.max_rows
            and tuple(streams.shape[1:]) == (HC, HIDDEN)
            and streams.dtype == torch.bfloat16
            and streams.is_contiguous()
            and pre is not None
            and tuple(pre.shape) == (rows, HC)
            and pre.dtype == torch.float32
            and pre.is_contiguous()
        )

    def __call__(self, layer_id: int, streams: torch.Tensor, pre: torch.Tensor):
        """(gated streams [rows, 4, 5120] BF16, attention input [rows, 5120] BF16, its
        E4M3 values [rows, 5120] and 128x4 UE8M0 scales [128 * 160]) of ``layer_id``, on
        the current stream; consumes this step's mailbox rows of the layer."""
        if not self.takes(layer_id, streams, pre):
            raise ValueError(f"the Engram tail does not take layer {layer_id} here")
        layer = self.layers[layer_id]
        rows, device = streams.shape[0], streams.device
        gated = torch.empty_like(streams)
        y = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        q = torch.empty((rows, HIDDEN), dtype=torch.float8_e4m3fn, device=device)
        sf = torch.empty(SCALE_BYTES, dtype=torch.uint8, device=device)
        launch(
            self.kernel,
            (HC, rows, 1),
            [
                ctypes.c_void_p(layer.payload),
                ctypes.c_void_p(layer.control),
                ctypes.c_int(self.exchange.max_rows),
                ctypes.c_int64(self.exchange.timeout_ns),
                ctypes.c_void_p(streams.data_ptr()),
                ctypes.c_void_p(layer.weight.data_ptr()),
                ctypes.c_void_p(pre.data_ptr()),
                ctypes.c_void_p(layer.norm_weight.data_ptr()),
                ctypes.c_void_p(gated.data_ptr()),
                ctypes.c_void_p(y.data_ptr()),
                ctypes.c_void_p(q.data_ptr()),
                ctypes.c_void_p(sf.data_ptr()),
                ctypes.c_float(layer.gate_eps),
                ctypes.c_float(layer.clamp),
                ctypes.c_float(self.inv_sqrt_d),
                ctypes.c_float(layer.norm_eps),
                ctypes.c_int(rows),
                ctypes.c_int(int(self.early_trigger)),
            ],
            torch.cuda.current_stream(device).cuda_stream,
            cluster=(HC, 1, 1),
        )
        return gated, y, q, sf
