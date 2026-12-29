# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MoE router GEMM and the top-8 route in one launch (``src/router_route.cu``).

``SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED=1`` (default off) replaces, for the pre-routed engine path
(M > FUSED_ROUTE_MAX_M), the two launches ``MoEGate.forward`` (SGLang ``tiny_gemm_bf16``, its
tensor-core kernel, FP32 logits) and ``MoeRouteTop8_Flash`` by one 16-CTA cluster that writes the
same expert ids and weights bit for bit (and, on request, the same FP32 logits).

It serves only where SGLang itself would take the tiny_mma kernel on the [288, 4096] BF16 router
with the schedule the kernel reproduces (4 warps x cluster 8, read from ``_mma_schedule`` at build),
for ``_mma_min_m <= M <= 16``, FP32 correction bias, non-deterministic inference. ``check`` compares
ids, weights and logits with tiny_gemm_bf16 + MoeRouteTop8_Flash at every served M at build and
declines on any difference.
"""

from __future__ import annotations

import ctypes
import logging
import os
from functools import cache
from pathlib import Path
from typing import Optional

import torch

from sgl_nvidia_mega.common.jit import check as _check
from sgl_nvidia_mega.common.jit import compile_source as _compile_source
from sgl_nvidia_mega.common.jit import driver as _driver
from sgl_nvidia_mega.common.jit import launch as _launch
from sgl_nvidia_mega.common.jit import load as _load

# What this module reads from SGLang, checked by test/unit/test_contract.py.
SGLANG_READS = {
    "kernels/ops/gemm/tiny_gemm.py": (
        "_mma_min_m",
        "_mma_schedule",
        "tiny_gemm_bf16",
    ),
    "srt/runtime_context.py": ("get_exec",),
}

logger = logging.getLogger(__name__)

ROUTER_FUSED_ENV = "SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED"

SOURCE = Path(__file__).resolve().parent / "src" / "router_route.cu"
SYMBOL = "glm5_router_route"
N, K, TOP_K = 288, 4096, 8
STOCK_SCHEDULE = (4, 8)  # (warps, cluster) the kernel reproduces
CTAS = 16
THREADS = 576
MAX_ROWS = 16
# largest M the fused path serves (default 8: the B1 verify; at M = 12 (B2) the 16-CTA cluster contends with
# the shared expert for placement and measured B2 +200 us/cycle in-server, so B2 stays on the stock path)
ROUTER_FUSED_MAX_M_ENV = "SGLANG_NVIDIA_MEGA_MOE_ROUTER_FUSED_MAX_M"


def router_fused_max_m() -> int:
    raw = os.environ.get(ROUTER_FUSED_MAX_M_ENV, "").strip()
    return 8 if not raw else max(0, min(int(raw), MAX_ROWS))


def router_fused_enabled() -> bool:
    return os.environ.get(ROUTER_FUSED_ENV, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _smem_bytes(mtiles: int) -> int:
    tokens = 8 * mtiles
    size_x = tokens * (512 + 8) * 2
    off_p = (size_x + 15) // 16 * 16
    size_p = 9 * 2 * mtiles * 32 * 4 * 4
    size_s = tokens * 144 * 4
    return off_p + size_p + size_s + 8 * N * 4 + 2 * N * 4


@cache
def load_router_route(device_index: int, mtiles: int, fast_topk: bool = True):
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        options = (
            "-std=c++17",
            f"-DRR_MTILES={mtiles}",
            f"-DRR_FAST_TOPK={int(fast_topk)}",
        )
        cubin = _compile_source(
            SOURCE.read_text(),
            f"glm5_router_route_m{mtiles}{'' if fast_topk else '_slowtopk'}",
            f"sm_{major}{minor}a",
            options,
        )
        kernel = _load(cubin, SYMBOL, (THREADS, 1, 1), _smem_bytes(mtiles))
        cu = _driver()
        _check(
            cu.cuFuncSetAttribute(
                kernel.function,
                cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
                1,
            ),
            "cuFuncSetAttribute(non-portable cluster)",
        )
        return kernel


def kernel_attributes(device_index: int, mtiles: int) -> dict:
    cu = _driver()
    k = load_router_route(device_index, mtiles)
    out = {}
    for name in (
        "NUM_REGS",
        "LOCAL_SIZE_BYTES",
        "SHARED_SIZE_BYTES",
        "MAX_THREADS_PER_BLOCK",
    ):
        (v,) = _check(
            cu.cuFuncGetAttribute(
                getattr(cu.CUfunction_attribute, f"CU_FUNC_ATTRIBUTE_{name}"),
                k.function,
            ),
            name,
        )
        out[name.lower()] = int(v)
    out["dynamic_smem"] = k.shared_memory_bytes
    return out


def stock_min_m() -> Optional[int]:
    """The smallest M SGLang serves the [288, 4096] router on tiny_mma with the reproduced schedule."""
    from sglang.kernels.ops.gemm.tiny_gemm import _mma_min_m, _mma_schedule

    sched = _mma_schedule(N, K)
    if (int(sched.num_warps), int(sched.cluster_size)) != STOCK_SCHEDULE:
        return None
    return int(_mma_min_m(N, K, torch.bfloat16))


class FusedRouterRoute:
    """Router GEMM + top-8 for one GLM-5.3-Flash MoE gate (weight [288, 4096] BF16, FP32 bias)."""

    def __init__(
        self, device: torch.device, min_rows: int, max_rows: int, fast_topk: bool = True
    ):
        self.device = device
        self.min_rows = int(min_rows)
        self.max_rows = int(max_rows)
        idx = device.index if device.index is not None else torch.cuda.current_device()
        self.kernels = {
            mt: load_router_route(idx, mt, fast_topk)
            for mt in (1, 2)
            if 8 * (mt - 1) < self.max_rows
        }

    @staticmethod
    def why_not(gate, bias: Optional[torch.Tensor]) -> str:
        from sglang.srt.runtime_context import get_exec

        w = getattr(gate, "weight", None)
        if (
            w is None
            or w.dtype != torch.bfloat16
            or tuple(w.shape) != (N, K)
            or not w.is_contiguous()
        ):
            return f"router weight {None if w is None else (w.dtype, tuple(w.shape))}"
        if (
            bias is None
            or bias.dtype != torch.float32
            or bias.numel() != N
            or not bias.is_contiguous()
        ):
            return "correction bias not FP32 [288]"
        if get_exec().deterministic.enable_deterministic_inference:
            return "deterministic inference routes on torch.mm"
        return ""

    def serves(self, gate, x: torch.Tensor) -> bool:
        m = int(x.shape[0])
        return (
            self.min_rows
            <= m
            <= min(self.max_rows, int(getattr(gate, "tiny_router_gemm_max_tokens", 0)))
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.shape[1] == K
            and x.stride(1) == 1
            and x.stride(0) % 8 == 0
            and x.data_ptr() % 16 == 0
        )

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        scale: float,
        ids_out: torch.Tensor,
        weights_out: torch.Tensor,
        logits_out: Optional[torch.Tensor] = None,
        stream: Optional[int] = None,
    ) -> None:
        m = int(x.shape[0])
        kernel = self.kernels[1 if m <= 8 else 2]
        if stream is None:
            stream = torch.cuda.current_stream(x.device).cuda_stream
        _launch(
            kernel,
            (CTAS, 1, 1),
            [
                ctypes.c_void_p(x.data_ptr()),
                ctypes.c_void_p(weight.data_ptr()),
                ctypes.c_void_p(bias.data_ptr()),
                ctypes.c_float(float(scale)),
                ctypes.c_void_p(ids_out.data_ptr()),
                ctypes.c_void_p(weights_out.data_ptr()),
                ctypes.c_void_p(0 if logits_out is None else logits_out.data_ptr()),
                ctypes.c_int64(x.stride(0)),
                ctypes.c_uint32(m),
            ],
            stream,
            cluster=(CTAS, 1, 1),
        )


def stock_route(rt, x, weight, bias, scale, ids_out, wts_out):
    """SGLang tiny_gemm_bf16 + MoeRouteTop8_Flash (the served path), for checks and benches."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

    logits = tiny_gemm_bf16(x, weight, out_dtype=torch.float32)
    fn = rt._get_route(False, False, False)
    fn(
        Int64(logits.data_ptr()),
        Int64(bias.data_ptr()),
        Float32(scale),
        Int64(ids_out.data_ptr()),
        Int64(wts_out.data_ptr()),
        Int32(int(x.shape[0])),
        cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )
    return logits


def check(
    fused: FusedRouterRoute, rt, weight: torch.Tensor, bias: torch.Tensor, scale: float
) -> str:
    """ "" when ids, weights and logits equal the stock path's bit for bit at every served M on
    random rows (wide exponent range, plus duplicated rows), else why not."""
    dev = weight.device
    g = torch.Generator(device=dev).manual_seed(54)
    for m in range(fused.min_rows, fused.max_rows + 1):
        x = torch.randn(m, K, device=dev, generator=g) * torch.exp2(
            torch.randint(-6, 4, (m, 1), device=dev, generator=g).float()
        )
        x = x.bfloat16()
        if m >= 2:
            x[m - 1] = x[0]
        ids_a = torch.full((m, TOP_K), -1, dtype=torch.int32, device=dev)
        wts_a = torch.full((m, TOP_K), -1.0, dtype=torch.float32, device=dev)
        ids_b, wts_b = ids_a.clone(), wts_a.clone()
        lg_b = torch.full((m, N), -1.0, dtype=torch.float32, device=dev)
        lg_a = stock_route(rt, x, weight, bias, scale, ids_a, wts_a)
        fused(x, weight, bias, scale, ids_b, wts_b, lg_b)
        torch.cuda.synchronize(dev)
        if not torch.equal(lg_a.view(torch.int32), lg_b.view(torch.int32)):
            return f"logits differ at M={m}"
        if not torch.equal(ids_a, ids_b) or not torch.equal(
            wts_a.view(torch.int32), wts_b.view(torch.int32)
        ):
            return f"ids/weights differ at M={m}"
    return ""


_FUSED: dict = {}


def get_fused_router_route(rt, gate, bias) -> Optional[FusedRouterRoute]:
    """The per-device fused router, built and checked once (on the first gate seen), or None."""
    dev = gate.weight.device
    key = dev.index
    if key in _FUSED:
        return _FUSED[key]
    fused = None
    why = FusedRouterRoute.why_not(gate, bias)
    if not why:
        min_m = stock_min_m()
        if min_m is None:
            why = (
                "SGLang's tiny_mma schedule for [288, 4096] is not (4 warps, cluster 8)"
            )
        else:
            max_m = min(
                MAX_ROWS, int(getattr(gate, "tiny_router_gemm_max_tokens", 0)), rt.max_m
            )
            lo = max(min_m, rt.fused_route_max_m + 1)
            if lo > max_m:
                why = f"no M served (min {lo}, max {max_m})"
            else:
                try:
                    fused = FusedRouterRoute(dev, lo, max_m)
                    why = check(fused, rt, gate.weight, bias, 2.5)
                except Exception as exc:  # noqa: BLE001
                    why = f"build failed: {exc!r}"
                if why:
                    fused = None
    if fused is None:
        logger.warning("fused router+route declined: %s", why)
    else:
        logger.info(
            "fused router+route active for M %d..%d (bitwise check PASS)",
            fused.min_rows,
            fused.max_rows,
        )
    _FUSED[key] = fused
    return fused


class DeviceCheck:
    """Test hook (SGLANG_NVIDIA_MEGAKERNEL_ROUTER_FUSED_CHECK): stock path + on-device bitwise compare per fused call (graph-capturable); counters in mapped host
    memory, logged by a daemon thread (no CUDA call off the main thread)."""

    def __init__(self, device: torch.device):
        import threading
        import time

        cu = _driver()
        idx = device.index if device.index is not None else torch.cuda.current_device()
        major, minor = torch.cuda.get_device_capability(device)
        cubin = _compile_source(
            SOURCE.read_text(),
            "glm5_router_route_cmp",
            f"sm_{major}{minor}a",
            ("-std=c++17",),
        )
        self.kernel = _load(cubin, "glm5_router_route_cmp", (128, 1, 1), 0)
        self.n = 32
        (self.hptr,) = _check(
            cu.cuMemHostAlloc(
                4 * self.n, cu.CU_MEMHOSTALLOC_DEVICEMAP | cu.CU_MEMHOSTALLOC_PORTABLE
            ),
            "cuMemHostAlloc",
        )
        self.host = (ctypes.c_uint32 * self.n).from_address(int(self.hptr))
        for i in range(self.n):
            self.host[i] = 0
        (self.dptr,) = _check(
            cu.cuMemHostGetDevicePointer(self.hptr, 0), "cuMemHostGetDevicePointer"
        )
        self.ids = torch.empty((MAX_ROWS, TOP_K), dtype=torch.int32, device=device)
        self.wts = torch.empty((MAX_ROWS, TOP_K), dtype=torch.float32, device=device)
        self.rank = idx

        def _log():
            while True:
                time.sleep(30)
                v = list(self.host)
                by_m = {m: v[2 + m] for m in range(self.n - 2) if v[2 + m]}
                logger.warning(
                    "ROUTER_FUSED_CHECK dev=%d calls=%d bad=%d by_m=%s",
                    self.rank,
                    v[0],
                    v[1],
                    by_m,
                )

        threading.Thread(target=_log, daemon=True).start()

    def run(self, rt, x, weight, bias, scale, ids_fused, wts_fused) -> None:
        m = int(x.shape[0])
        stock_route(rt, x, weight, bias, scale, self.ids, self.wts)
        _launch(
            self.kernel,
            (1, 1, 1),
            [
                ctypes.c_void_p(ids_fused.data_ptr()),
                ctypes.c_void_p(wts_fused.data_ptr()),
                ctypes.c_void_p(self.ids.data_ptr()),
                ctypes.c_void_p(self.wts.data_ptr()),
                ctypes.c_uint32(m),
                ctypes.c_void_p(int(self.dptr)),
            ],
            torch.cuda.current_stream(x.device).cuda_stream,
        )
