# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v2.py (DeepseekV2MLP.forward, its CUDA clamped path).
"""The shared expert of a MoE layer with its gate_up GEMM on the low-latency MXFP8
kernel (``sm103/mxfp8_ll``; slot ``shared_ll``), 3.5-5.7 us
faster than SGLang's dense MXFP8 GEMM at 6-48 rows. On the alternate stream, as SGLang's
shared expert: the rows' MXFP8 quant in the kernel's row-tile layout (bitwise the shared
linear's own quant, scales moved; it triggers the GEMM at once), the GEMM, then SGLang's
clamped SwiGLU and down_proj, as ``DeepseekV2MLP.forward`` runs them. The chain starts
at the layer's fork: one that waits on the routed quant launches after the routed GEMMs
hold every SM and runs in their tail (measured +84 / +242 us a step at batch 1 / 8).

With slot ``shared_fold`` the GEMM runs on an interleaved copy of gate_up whose
epilogue writes the clamped SwiGLU (``sm103/swiglu_ll``), bit for bit SGLang's kernel,
so that launch goes; with ``shared_fold_quant`` it also writes ``down_proj``'s MXFP8
input as FlashInfer's quant would, so ``down_proj`` skips its own quant, and its GEMM
runs on the FlashInfer runner and tactic pinned for the shape and row count
(``pinned_runner``; Rubin TP8), launched here without FlashInfer's autotune state."""

from __future__ import annotations

import logging

import torch

from sgl_nvidia_mega.deepseek_v41 import arch

mxfp8_ll = arch.kernels("mxfp8_ll")
q_norm_quant = arch.kernels("attention.q_norm_quant")

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/deepseek_v2.py": (
        "shared_experts",
        "num_fused_shared_experts",
        "swiglu_limit",
        "allow_fused_down",
        "use_fused_clamp_act_mul",
        "_enable_nvfp4_gemm_swiglu_fusion",
        "gate_up_proj",
        "down_proj",
    ),
    "srt/layers/quantization/fp8.py": (
        "weight_scale_inv_swizzled",
        "mxfp8_dense_backend",
    ),
    "srt/layers/linear.py": (
        "input_is_parallel",
        "reduce_results",
        "use_decode_attn_tp",
    ),
    "srt/layers/quantization/fp8_utils.py": ("is_flashinfer_cutedsl",),
    "srt/layers/quantization/mxfp8_input.py": (
        "Mxfp8SwizzledInput",
        "accepts_mxfp8_swizzled_input",
    ),
}


def why_not(mlp: torch.nn.Module) -> str:
    """Why the layer's shared expert cannot take the slot ("" when it can): it must run
    SGLang's CUDA clamped-SwiGLU path with an MXFP8 gate_up."""
    shared = getattr(mlp, "shared_experts", None)
    if shared is None or mlp.num_fused_shared_experts:
        return "no separate shared expert"
    if not mxfp8_ll.supported():
        return "no low-latency MXFP8 GEMM on this GPU"
    if (
        shared.swiglu_limit is None
        or shared.use_fused_clamp_act_mul
        or getattr(shared, "_enable_nvfp4_gemm_swiglu_fusion", False)
    ):
        return "not SGLang's CUDA clamped SwiGLU"
    down = shared.down_proj
    if (
        shared.allow_fused_down
        and getattr(down, "weight", None) is not None
        and down.weight.dtype == torch.uint8
        and hasattr(down, "weight_scale_inv")
    ):
        return "DeepGEMM's fused down_proj"
    gate_up = shared.gate_up_proj
    if (
        getattr(gate_up, "weight_scale_inv_swizzled", None) is None
        or gate_up.weight.dtype != torch.float8_e4m3fn
        or not gate_up.weight.is_contiguous()
    ):
        return "gate_up has no MXFP8 view"
    n, k = gate_up.weight.shape
    # N: the TP8 shard's 576 (2 x 288) ends in half a 128-row tile, which the kernel's
    # TMA zero-fills and its predicated stores drop; its swizzled scales are padded
    if n % 64 or k % 128:
        return f"gate_up {n} x {k}: the kernel takes N % 64 == 0 and K % 128 == 0"
    return ""


def why_not_quant_fold(mlp: torch.nn.Module) -> str:
    """Why down_proj cannot take the folded MXFP8 input ("" when it can)."""
    try:
        from sglang.srt.layers.quantization.mxfp8_input import (
            accepts_mxfp8_swizzled_input,
        )
    except ImportError:
        return "SGLang has no Mxfp8SwizzledInput"
    shared = mlp.shared_experts
    down = shared.down_proj
    if not accepts_mxfp8_swizzled_input(down):
        return "down_proj does not take FlashInfer's 128x4 MXFP8 input"
    inter = shared.gate_up_proj.weight.shape[0] // 2
    if down.weight.shape[1] != inter or getattr(down, "bias", None) is not None:
        return "down_proj does not read the SwiGLU rows alone"
    return ""


# FlashInfer releases whose dense cute-dsl MXFP8 GEMMs (down_proj's linear on the folded
# quant) were read for where they wait on their producer grid, per kernel directory. sm103:
# 0.7.4 has the same kernel sources and cute-dsl runners as 0.7.3 (mm_mxfp8 adds only the
# opt-in batch_invariant branch and a per-stream workspace), and 0.7.5 and 0.7.5.post1 leave
# flashinfer/gemm and mm_mxfp8 unchanged from 0.7.4. sm107: the persistent and cluster
# split-K GEMMs wait in every warp before their first TMA load, the warp split-K GEMM in
# both its loaders, and the low-M runner launches without PDL, so it starts after the
# whole fold grid.
EARLY_RELEASE_FLASHINFER = {
    "sm103": ("0.7.2", "0.7.3", "0.7.4", "0.7.5", "0.7.5.post1"),
    "sm107": ("0.7.6.post1",),
}
_WARNED: set = set()


def why_not_early_release(mlp: torch.nn.Module) -> str:
    """Why the folded GEMM may not release its dependent at its loads ("" when it
    may): the dependent must be FlashInfer's cute-dsl MXFP8 GEMM from a release read for
    this kernel directory (``EARLY_RELEASE_FLASHINFER``), which does nothing before its
    grid wait that reads the folded quant (it then reads only after the whole fold grid
    completed)."""
    down = mlp.shared_experts.down_proj
    backend = getattr(down.quant_method, "mxfp8_dense_backend", None)
    if backend is None or not backend.is_flashinfer_cutedsl():
        return "down_proj is not FlashInfer's cute-dsl MXFP8 GEMM"
    import flashinfer

    version = flashinfer.__version__
    if version not in EARLY_RELEASE_FLASHINFER[arch.directory()]:
        return f"FlashInfer {version}: its GEMM's wait is unchecked"
    return ""


def takes_early_release(mlp: torch.nn.Module) -> bool:
    """Whether the layer's fold releases down_proj's GEMM at its loads; when it may
    not, says why once (not per layer)."""
    why = why_not_early_release(mlp)
    if why and why not in _WARNED:
        _WARNED.add(why)
        logger.warning(
            "NVIDIA megakernel: shared_fold_early_release off (%s); the fold releases "
            "after its stores",
            why,
        )
    return not why


# FlashInfer's mm_mxfp8(backend="cute-dsl") runners on Rubin, in its private gemm_base
# (FlashInfer 0.7.x): the pinned runner is looked up among them by class name
FLASHINFER_RUNNERS = "_cute_dsl_mxfp8_runners_sm107"
_PIN_SAID: set = set()
# (SM, N, K, rows) -> pinned_runner's answer, shared by the layers
_PICKS: dict = {}
# K -> the row counts whose pin resolved, as last logged
_PINNED_ROWS: dict = {}


def _say_once(key, why: str) -> None:
    if key not in _PIN_SAID:
        _PIN_SAID.add(key)
        logger.warning(
            "NVIDIA megakernel: the shared expert's down_proj keeps FlashInfer's own "
            "pick (%s)",
            why,
        )


def _tactic(t):
    """A tactic as nested tuples (an autotune cache lists its tiles as lists)."""
    return tuple(_tactic(v) for v in t) if isinstance(t, (list, tuple)) else t


def pinned_runner(sm_version: int, n: int, k: int, rows: int, inputs: list):
    """``(runner, tactic)``: FlashInfer's runner and tactic pinned for down_proj's GEMM
    (N, K) at ``rows`` (a ``RunnerTactic`` in ``mxfp8_ll.BUCKET_TACTICS``), found
    without autotune state, or None: no pin for the shape and rows, or the installed
    FlashInfer lacks the runner list, the runner or its tactic (said once), and
    down_proj keeps FlashInfer's own pick. ``inputs``: mm_mxfp8's runner inputs."""
    pin = mxfp8_ll.BUCKET_TACTICS.get((sm_version, n, k, mxfp8_ll.row_bucket(rows)))
    name = getattr(pin, "runner", None)
    if name is None:
        return None
    try:
        from flashinfer.gemm import gemm_base

        runners = getattr(gemm_base, FLASHINFER_RUNNERS)(inputs[4], inputs)
    except Exception as e:
        _say_once(
            FLASHINFER_RUNNERS,
            f"no FlashInfer {FLASHINFER_RUNNERS}: {type(e).__name__}: {e}",
        )
        return None
    for runner in runners:
        if type(runner).__name__ != name:
            continue
        try:
            offered = [_tactic(t) for t in runner.get_valid_tactics(inputs, None)]
        except Exception as e:
            _say_once(name, f"{name} lists no tactics: {type(e).__name__}: {e}")
            return None
        if pin.tactic in offered:
            return runner, pin.tactic
    _say_once(
        (name, pin.tactic, n, k),
        f"FlashInfer offers no {name} {pin.tactic} at N={n} K={k} (first at {rows} "
        "rows)",
    )
    return None


def why_not_pinned_down(mlp: torch.nn.Module) -> str:
    """Why down_proj's GEMM cannot launch on its own ("" when it can): down_proj's
    forward must be its GEMM alone (its input whole, no bias, no all-reduce), and the
    shape must have a pinned runner on this GPU."""
    down = mlp.shared_experts.down_proj
    if (
        not getattr(down, "input_is_parallel", False)
        or getattr(down, "reduce_results", True)
        or getattr(down, "use_decode_attn_tp", False)
        or getattr(down, "bias", None) is not None
    ):
        return "down_proj's forward is more than its GEMM"
    major, minor = torch.cuda.get_device_capability(down.weight.device)
    n, k = down.weight.shape
    if not any(
        key[:3] == (major * 10 + minor, n, k) and hasattr(pin, "runner")
        for key, pin in mxfp8_ll.BUCKET_TACTICS.items()
    ):
        return f"no pinned runner for down_proj {n} x {k}"
    return ""


def _pad(n: int, to: int) -> int:
    return -(-n // to) * to


class PinnedDown:
    """down_proj's GEMM on the folded MXFP8, on the runner and tactic pinned for each
    row count (``pinned_runner``, resolved once per shape and row count); rows without
    one run down_proj (FlashInfer's own pick)."""

    def __init__(self, down: torch.nn.Module):
        self.down_proj = down
        weight, scale = down.weight, down.weight_scale_inv_swizzled
        # mm_mxfp8's operands as SGLang's flashinfer_mxfp8_blockscaled_linear passes them
        self.weight_t = weight.t()
        self.weight_scale = scale.t() if scale.ndim == 2 else scale
        self.n, self.k = weight.shape
        major, minor = torch.cuda.get_device_capability(weight.device)
        self.sm_version = major * 10 + minor
        self.workspace = torch.empty(0, dtype=torch.uint8, device=weight.device)

    def _launch(self, x_q: torch.Tensor, x_s: torch.Tensor):
        """down_proj's output on the pinned runner, or None where this row count has
        none."""
        key = (self.sm_version, self.n, self.k, x_q.shape[0])
        if key in _PICKS and _PICKS[key] is None:
            return None
        out = torch.empty(key[3], self.n, dtype=torch.bfloat16, device=x_q.device)
        inputs = [
            x_q,
            self.weight_t,
            x_s,
            self.weight_scale,
            torch.bfloat16,
            out,
            self.workspace,
        ]
        if key not in _PICKS:
            _PICKS[key] = pinned_runner(*key, inputs)
        pick = _PICKS[key]
        if pick is None:
            return None
        runner, tactic = pick
        runner(inputs=inputs, tactic=tactic)
        return out

    def precompile(self, rows) -> list[int]:
        """Resolve and compile the pinned runner at these row counts (one launch each,
        on zero rows); the row counts it serves."""
        device = self.weight_t.device
        for r in rows:
            x_q = torch.zeros(r, self.k, dtype=torch.float8_e4m3fn, device=device)
            x_s = torch.zeros(
                _pad(r, 128) * _pad(self.k // 32, 4), dtype=torch.uint8, device=device
            )
            self._launch(x_q, x_s)
        key = (self.sm_version, self.n, self.k)
        return sorted(r for r in rows if _PICKS.get((*key, r)) is not None)

    def __call__(self, x) -> torch.Tensor:
        """down_proj's output for the folded ``Mxfp8SwizzledInput``."""
        out = self._launch(x.data, x.scales)
        return self.down_proj(x)[0] if out is None else out


class SharedLL:
    """One layer's shared expert at 1-``max_rows`` rows."""

    def __init__(self, mlp: torch.nn.Module, max_rows: int, widths=None):
        from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS, takes

        shared = mlp.shared_experts
        gate_up = shared.gate_up_proj
        self.weight, self.weight_scale = (
            gate_up.weight,
            gate_up.weight_scale_inv_swizzled,
        )
        self.down_proj = shared.down_proj
        self.limit = float(shared.swiglu_limit)
        self.max_rows = max_rows
        self.fold = None
        self.down_ll_weight = None
        self.down_ll_scale = None
        self._down_ll_out = None
        self.down = None
        if "shared_fold" in SLOTS:
            quant = "shared_fold_quant" in SLOTS and not why_not_quant_fold(mlp)
            early = (
                quant
                and "shared_fold_early_release" in SLOTS
                and takes_early_release(mlp)
            )
            has_ll_width = widths is None or any(w <= mxfp8_ll.MAX_ROWS for w in widths)
            use_down_ll = (
                quant
                and has_ll_width
                and takes("shared_down_ll")
                and self.down_proj.weight.shape[0] % 128 == 0
                and getattr(self.down_proj, "weight_scale_inv_swizzled", None)
                is not None
                and getattr(self.down_proj, "bias", None) is None
                and mxfp8_ll.supported()
            )
            k_pad = -(-(self.weight.shape[0] // 2) // 128) * 128 if use_down_ll else 0
            if use_down_ll:
                self.down_ll_weight, self.down_ll_scale = mxfp8_ll.pad_weight_k_128(
                    self.down_proj.weight, self.down_proj.weight_scale_inv_swizzled
                )
                self._down_ll_out = torch.empty(
                    (min(max_rows, mxfp8_ll.MAX_ROWS), self.down_proj.weight.shape[0]),
                    dtype=torch.bfloat16,
                    device=self.weight.device,
                )
            self.fold = SwigluFold(
                self.weight,
                self.weight_scale,
                self.limit,
                max_rows,
                quant=quant,
                early_release=early,
                q_stride_ll=k_pad,
            )
            if quant and not why_not_pinned_down(mlp):
                self.down = PinnedDown(self.down_proj)

    def precompile(self, widths) -> None:
        """The GEMM's and the quant's kernels for these widths (the quant's row count is
        a compile-time constant); before CUDA graph capture."""
        rows = [w for w in widths if w <= self.max_rows]
        if self.fold is not None:
            self.fold.precompile(rows)
            if self.down_ll_weight is not None:
                ll_rows = [r for r in rows if r <= mxfp8_ll.MAX_ROWS]
                if ll_rows:
                    mxfp8_ll.precompile(self.down_ll_weight, ll_rows)
        else:
            mxfp8_ll.precompile(self.weight, rows)
        if self.down is not None:
            pinned = self.down.precompile(rows)
            if pinned and pinned != _PINNED_ROWS.get(self.down.k):
                _PINNED_ROWS[self.down.k] = pinned
                logger.info(
                    "NVIDIA megakernel: the shared expert's down_proj (K %d) on its "
                    "pinned FlashInfer runner at rows %s",
                    self.down.k,
                    pinned,
                )
        x = torch.zeros(
            max(rows, default=1),
            self.weight.shape[1],
            dtype=torch.bfloat16,
            device=self.weight.device,
        )
        for r in rows:
            q_norm_quant.mxfp8_row_tiles(x[:r])

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The shared expert's output for BF16 rows ``x``, on the current stream."""
        from sgl_nvidia_mega.deepseek_v41 import sglang_ops

        rows = x.shape[0]
        assert 0 < rows <= self.max_rows
        x_q, x_s = q_norm_quant.mxfp8_row_tiles(x)
        if self.fold is not None:
            if self.down_ll_weight is not None and rows <= mxfp8_ll.MAX_ROWS:
                q_pad, s_pad = self.fold.forward_ll(x_q, x_s)
                return mxfp8_ll.linear(
                    q_pad,
                    s_pad,
                    self.down_ll_weight,
                    self.down_ll_scale,
                    out=self._down_ll_out[:rows],
                )
            h = self.fold(x_q, x_s)
            return self.down(h) if self.down is not None else self.down_proj(h)[0]
        gate_up = mxfp8_ll.linear(x_q, x_s, self.weight, self.weight_scale)
        h = gate_up.new_empty((rows, gate_up.shape[1] // 2))
        sglang_ops.silu_and_mul_clamp(gate_up, h, self.limit)
        return self.down_proj(h)[0]


class SwigluFold:
    """The gate_up GEMM with the SwiGLU (and with ``quant`` the MXFP8 quant) in its
    epilogue, on an interleaved copy of the weight (the layer keeps its own)."""

    def __init__(
        self,
        weight,
        weight_scale,
        limit: float,
        max_rows: int,
        *,
        quant: bool,
        early_release: bool = False,
        q_stride_ll: int = 0,
    ):
        swiglu_ll = arch.kernels("swiglu_ll")

        self.weight, self.weight_scale = swiglu_ll.interleave_gate_up(
            weight, weight_scale
        )
        self.limit = swiglu_ll.limit_bits(limit)
        self.inter = weight.shape[0] // 2
        self.early_release = early_release
        self.buffers = (
            mxfp8_ll.swiglu_mxfp8_buffers(weight.device.index, self.inter, max_rows)
            if quant
            else None
        )
        self.buffers_ll = (
            mxfp8_ll.swiglu_mxfp8_buffers(
                weight.device.index,
                self.inter,
                min(max_rows, mxfp8_ll.MAX_ROWS),
                # slot shared_down_ll (sm103 only, SM103_ONLY_SLOTS): SharedLL pads
                # the quant's rows for the padded down_proj there only
                **({"q_stride": q_stride_ll} if q_stride_ll else {}),
            )
            if quant and q_stride_ll
            else None
        )

    def precompile(self, rows) -> None:
        if self.buffers_ll is not None:
            ll_rows = [r for r in rows if r <= mxfp8_ll.MAX_ROWS]
            hi_rows = [r for r in rows if r > mxfp8_ll.MAX_ROWS]
            if ll_rows:
                mxfp8_ll.precompile_swiglu(
                    self.weight,
                    ll_rows,
                    self.limit,
                    self.inter,
                    self.buffers_ll,
                    self.early_release,
                )
            if hi_rows:
                mxfp8_ll.precompile_swiglu(
                    self.weight,
                    hi_rows,
                    self.limit,
                    self.inter,
                    self.buffers,
                    self.early_release,
                )
            return
        mxfp8_ll.precompile_swiglu(
            self.weight,
            list(rows),
            self.limit,
            self.inter,
            self.buffers,
            self.early_release,
        )

    def forward_ll(
        self, x_q: torch.Tensor, x_s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded MXFP8 rows [M, K_pad] and 128x4 scales for ``mxfp8_ll.linear``."""
        return mxfp8_ll.linear_swiglu(
            x_q,
            x_s,
            self.weight,
            self.weight_scale,
            self.limit,
            self.inter,
            buffers=self.buffers_ll,
            early_release=self.early_release,
        )

    def __call__(self, x_q: torch.Tensor, x_s: torch.Tensor):
        """down_proj's input for these MXFP8 rows: BF16 SwiGLU rows, or their MXFP8."""
        out = mxfp8_ll.linear_swiglu(
            x_q,
            x_s,
            self.weight,
            self.weight_scale,
            self.limit,
            self.inter,
            buffers=self.buffers,
            early_release=self.early_release,
        )
        if self.buffers is None:
            return out
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        return Mxfp8SwizzledInput(*out)
