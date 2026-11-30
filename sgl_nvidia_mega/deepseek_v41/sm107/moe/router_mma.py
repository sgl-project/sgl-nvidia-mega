# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot gate_route_early: the router GEMM that SGLang's ``MoEGate`` runs at decode widths
(``tiny_gemm_bf16``'s tensor-core kernel, FP32 logits), rebuilt from ``src/router_mma.cu``
with its programmatic dependents released once its weight loads are issued (TensorRT-LLM's
low-M router GEMM's release point), so the router's top-k launches while the GEMM runs
instead of after it.

The schedule (warps, cluster, token tiles) and the row range are SGLang's own
(``_mma_schedule``, ``_mma_min_m``, ``MoEGate.tiny_router_gemm_max_tokens``), read for
the layer's gate; any call SGLang would serve on another kernel (fewer rows than the MMA
kernel takes, more rows than the tiny router GEMM takes, FP32 weights, deterministic
inference) runs ``MoEGate.forward``. ``EarlyRouter.build`` checks the logits against
``tiny_gemm_bf16`` bit for bit on the layer's weight at every served width and declines
otherwise.
"""

from __future__ import annotations

import ctypes
import os
from functools import cache
from pathlib import Path
from typing import Optional

import torch

from sgl_nvidia_mega.common.jit import compile_source as _compile_source
from sgl_nvidia_mega.common.jit import launch as _launch
from sgl_nvidia_mega.common.jit import load as _load
from sgl_nvidia_mega.common.jit import pointer as _pointer

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "kernels/ops/gemm/tiny_gemm.py": (
        "_mma_schedule",
        "_mma_min_m",
        "tiny_gemm_bf16",
        "num_warps",
        "cluster_size",
        "max_m_tiles",
    ),
    "srt/models/deepseek_v2.py": ("tiny_router_gemm_max_tokens", "MoEGate"),
    "srt/runtime_context.py": ("get_exec",),
}

SOURCE = Path(__file__).resolve().parent / "src" / "router_mma.cu"
# Where the one-launch top-k behind the early router releases GEMM1 (gate_route.cuh
# GATE_ROUTE_RELEASE): 3 = after the row's top-k (default; GEMM1's CTAs then no longer
# take the SMs ahead of the layer's shared expert chain), 1 = after its grid-dependency
# wait, 2 = at its completion (TensorRT-LLM's one-cluster route), 0 = at entry
# (gate_route's own release, which also launches GEMM1 early and lets its CTAs hold SMs
# while the router still runs). GEMM1 reads the top-k's outputs only after its own
# grid-dependency wait, so every release point is bitwise.
RELEASE_ENV = "SGL_NVIDIA_MEGA_GATE_ROUTE_EARLY_RELEASE"


def gate_route_release() -> int:
    value = os.environ.get(RELEASE_ENV, "3")
    if value not in ("0", "1", "2", "3"):
        raise ValueError(f"{RELEASE_ENV} must be 0, 1, 2 or 3, got {value!r}")
    return int(value)


# slot draft_moe_front: where its launch releases GEMM1. 4 (default): the router
# CTAs after their cluster reduction (SGLang's router kernel's point) and the gate CTA at
# entry, so GEMM1 launches while the gate polls and takes the top-k and its launch hides
# under them, yet after the shared expert's fork at hop A's end has its SMs; the gate CTA
# (router CTAs at their weight loads, router_mma.cu FRONT_RELEASE) after the top-k (3:
# gate_route_early's point, which measured ~0.3 us later at L0: the front completes too
# soon after its top-k to hide GEMM1's launch), after its grid-dependency wait (1), at entry
# (0) or never (2, GEMM1 at the grid's completion). Every point is bitwise.
FRONT_RELEASE_ENV = "SGL_NVIDIA_MEGA_DRAFT_MOE_FRONT_RELEASE"
# slot moe_front: the same points for the target's front (its own variable). 3
# (default), the gate CTAs after the top-k: the one point that measured no slower than the
# router GEMM + gate_route_quant chain at any of rows 1-8 with or without an HBM-streaming
# side stream at L0 (4 measured near flat; 1 and 0 measured fastest at most widths but
# slower at 4 rows without the side stream)
TARGET_FRONT_RELEASE_ENV = "SGL_NVIDIA_MEGA_MOE_FRONT_RELEASE"
FRONT_RELEASES = (0, 1, 2, 3, 4)
# router (experts, top_k) -> (its release variable, the default point)
_FRONT_RELEASE = {
    (128, 3): (FRONT_RELEASE_ENV, 4),  # the DSpark draft's router (draft_moe_front)
    (384, 6): (TARGET_FRONT_RELEASE_ENV, 3),  # the target's (moe_front)
}


def front_release(experts: int = 128, top_k: int = 3) -> int:
    """Where the front of the (``experts``, top-``top_k``) router releases GEMM1 (default:
    the DSpark draft's)."""
    env, default = _FRONT_RELEASE[(experts, top_k)]
    value = os.environ.get(env, str(default))
    if value not in tuple(str(r) for r in FRONT_RELEASES):
        raise ValueError(f"{env} must be one of {FRONT_RELEASES}, got {value!r}")
    return int(value)


SYMBOL = "dsv41_router_mma"
# rows of one token tile: the plugin's decode widths (1-8 rows) take one tile per CTA
TILE_M = 8
MAX_ROWS = 8
TILE_N = 16
# the gate references the ROUTER_FIRST routing slots (router_mma.cu), which the
# MoE fronts build on, score as (the warp router's, whose float operations gate_topk.cuh
# writes as PTX; the Triton reference needs flush-to-zero options that would reach the
# router's own sums), and the hidden width the routed input's quant covers
FIRST_REFERENCES = (1, 2)
FIRST_HIDDEN = 5120  # route_quant.cuh kHidden
# slots draft_moe_front and moe_front: the ROUTER_FRONT build (router_mma.cu), the
# router and the one-launch top-k + route record + routed-input quant in one grid, for
# these routers (experts, top_k): the DSpark draft's (draft_moe_front) and the target's
# (moe_front). Its headers: ROUTER_FIRST's and route.cuh.
FRONT_VARIANTS = frozenset(_FRONT_RELEASE)
# slot moe_front: the target's ROUTER_FRONT build takes one row a gate CTA
# (router_mma.cu FRONT_ROW_CTAS: the gate cluster's CTA r routes row r, CTA 0 builds the
# record); the DSpark draft's keeps one gate CTA for every row
FRONT_OPTIONS = {(384, 6): ("-DFRONT_ROW_CTAS=1",)}
FRONT_HEADERS = ("gate_topk.cuh", "route.cuh", "route_quant.cuh")
_front_slots: dict[tuple[int, int], torch.Tensor] = {}


def front_slots(device: torch.device, experts: int) -> torch.Tensor:
    """Slots draft_moe_front and moe_front: the device's posted routing slots
    ([MAX_ROWS, experts] uint64 as int64, all ones between launches: the gate CTA re-arms
    what it reads), one buffer per router width. One buffer for every layer of that width:
    each launch's routers post after their PDL wait, which follows the previous launch's
    grid. Allocated at bind, never inside a capture."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _front_slots.get((index, experts))
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the MoE front's slots are allocated before graph capture"
            )
        buf = torch.full((MAX_ROWS, experts), -1, dtype=torch.int64, device=device)
        _front_slots[(index, experts)] = buf
    return buf


@cache
def load_router_mma(
    device_index: int,
    n: int,
    k: int,
    warps: int,
    cluster: int,
    early_release: bool = True,
    front: Optional[tuple[int, int, int]] = None,
):
    """The router GEMM for an [n, k] BF16 weight on SGLang's (warps, cluster) schedule, one
    token tile per CTA; ``early_release`` False keeps SGLang's release point (after the
    cluster reduction), for the kernel tests and the chain bench. ``front`` = (reference,
    top_k, release) (slots draft_moe_front and moe_front): the ROUTER_FRONT build,
    whose grid also takes the top-k and builds the route record (one more cluster),
    scoring as ``reference`` (1 or 2), releasing its dependents at ``release``
    (gate_route.cuh's points)."""
    device = torch.device("cuda", device_index)
    with torch.cuda.device(device):
        torch.zeros(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)
        if front is not None and front[2] == 4:
            early_release = False  # the routers release after their cluster reduction
        options = (
            "-std=c++17",
            f"-DROUTER_N={n}",
            f"-DROUTER_K={k}",
            f"-DROUTER_WARPS={warps}",
            f"-DROUTER_CLUSTER={cluster}",
            "-DROUTER_MTILES=1",
            f"-DROUTER_EARLY_RELEASE={int(early_release)}",
        )
        name = f"router_mma_n{n}_k{k}_w{warps}_c{cluster}" + (
            "" if early_release else "_late"
        )
        headers = None
        if front is not None:
            reference, top_k, release = front
            if reference not in FIRST_REFERENCES:
                raise ValueError(
                    f"the MoE front scores as gate reference {FIRST_REFERENCES}, "
                    f"got {reference}"
                )
            if (n, top_k) not in FRONT_VARIANTS:
                raise ValueError(f"no MoE front build for ({n}, top-{top_k})")
            if release not in FRONT_RELEASES:
                raise ValueError(f"no MoE front release point {release}")
            extra = FRONT_OPTIONS.get((n, top_k), ())
            options += (
                "-DROUTER_FRONT=1",
                f"-DFRONT_TOP_K={top_k}",
                f"-DFRONT_RELEASE={0 if release == 4 else release}",
                f"-DDSV41_GATE_REFERENCE={reference}",
                *extra,
            )
            name += f"_front{reference}_k{top_k}_r{release}" + (
                "_rows" if extra else ""
            )
            headers = {h: (SOURCE.parent / h).read_text() for h in FRONT_HEADERS}
        cubin = _compile_source(
            SOURCE.read_text(), name, f"sm_{major}{minor}a", options, headers
        )
        return _load(cubin, SYMBOL, (32 * warps, 1, 1), 0)


def sglang_schedule(n: int, k: int) -> Optional[tuple[int, int, int]]:
    """SGLang's tiny_mma schedule for an [n, k] BF16 weight as (warps, cluster, smallest
    MMA row count), or None when SGLang would never take its MMA kernel there."""
    from sglang.kernels.ops.gemm.tiny_gemm import _mma_min_m, _mma_schedule

    min_m = _mma_min_m(n, k, torch.bfloat16)
    if min_m > MAX_ROWS:
        return None
    schedule = _mma_schedule(n, k)
    return int(schedule.num_warps), int(schedule.cluster_size), int(min_m)


class EarlyRouter:
    """A layer's router GEMM on ``router_mma.cu`` at the widths SGLang's ``MoEGate`` would
    serve on its MMA kernel (``serves``), else None from ``build``."""

    def __init__(self, gate: torch.nn.Module, warps: int, cluster: int, min_rows: int):
        self.gate = gate
        self.weight = gate.weight
        self.n, self.k = (int(d) for d in gate.weight.shape)
        self.min_rows = min_rows
        self.max_rows = min(MAX_ROWS, int(gate.tiny_router_gemm_max_tokens))
        self.ctas = self.n // TILE_N * cluster
        self.cluster = cluster
        self.warps = warps
        self.kernel = load_router_mma(
            gate.weight.device.index, self.n, self.k, warps, cluster
        )
        # slots draft_moe_front / moe_front: the ROUTER_FRONT build (bind_front),
        # else None
        self.front_kernel = None
        self.front_top_k = 0

    def bind_front(self, reference: int, top_k: int, release: int) -> str:
        """Slots draft_moe_front / moe_front: build this router's ROUTER_FRONT
        variant (top-``top_k``, scoring as gate reference ``reference``, releasing GEMM1
        at ``release``); "" when built, else why not."""
        if reference not in FIRST_REFERENCES:
            return f"gate reference {reference} (the MoE front scores as {FIRST_REFERENCES})"
        if self.k != FIRST_HIDDEN:
            return f"router K {self.k} (the routed input's quant covers {FIRST_HIDDEN})"
        if (self.n, top_k) not in FRONT_VARIANTS:
            return f"router ({self.n} experts, top-{top_k}) (built for {sorted(FRONT_VARIANTS)})"
        self.front_kernel = load_router_mma(
            self.weight.device.index,
            self.n,
            self.k,
            self.warps,
            self.cluster,
            front=(reference, top_k, release),
        )
        self.front_top_k = top_k
        front_slots(self.weight.device, self.n)
        return ""

    def serves_front(self, x: torch.Tensor) -> bool:
        """Slots draft_moe_front / moe_front take this call's router: the early router
        does, and the routed input's quant can read ``x`` (16-byte rows)."""
        return self.front_kernel is not None and self.serves(x)

    def front(
        self,
        x: torch.Tensor,
        bias: torch.Tensor,
        alt,
        num_valid: Optional[torch.Tensor],
        scale: float,
        eps: float,
        outputs,
        experts: int,
        expert_offset: int,
        logits: Optional[torch.Tensor] = None,
    ) -> None:
        """The ROUTER_FRONT launch: the router, the top-k and the route record of
        ``x``'s rows and the routed input's MXFP8, what the early router + gate_route_quant
        write. ``outputs`` = (weights, ids, permuted, record, x_q, x_s); ``alt`` =
        (bias_alt, input_ids, token id) or None; ``experts`` / ``expert_offset``: the
        record's (route.cuh). ``logits`` (tests): also the router's logits."""
        weights, ids, permuted, record, x_q, x_s = outputs
        bias_alt, input_ids, alt_token_id = alt if alt is not None else (None, None, -1)
        _launch(
            self.front_kernel,
            (self.ctas + self.cluster, 1, 1),
            [
                _pointer(x),
                _pointer(self.weight),
                ctypes.c_void_p(0) if logits is None else _pointer(logits),
                ctypes.c_int64(x.stride(0)),
                ctypes.c_uint32(x.size(0)),
                _pointer(bias),
                ctypes.c_void_p(0) if bias_alt is None else _pointer(bias_alt),
                ctypes.c_void_p(0) if input_ids is None else _pointer(input_ids),
                ctypes.c_int32(
                    input_ids is not None and input_ids.dtype == torch.int64
                ),
                ctypes.c_int64(alt_token_id),
                _pointer(front_slots(x.device, self.n)),
                _pointer(x_q),
                _pointer(x_s),
                ctypes.c_void_p(0) if num_valid is None else _pointer(num_valid),
                _pointer(weights),
                _pointer(ids),
                _pointer(permuted),
                _pointer(record),
                ctypes.c_float(scale),
                ctypes.c_float(eps),
                ctypes.c_int32(experts),
                ctypes.c_int32(expert_offset),
            ],
            torch.cuda.current_stream(x.device).cuda_stream,
            cluster=(self.cluster, 1, 1) if self.cluster > 1 else None,
        )

    @staticmethod
    def why_not(gate: torch.nn.Module) -> str:
        """Why the layer's gate cannot take the early router ("" when it can)."""
        from sglang.srt.runtime_context import get_exec

        w = gate.weight
        if w.dtype != torch.bfloat16:
            return f"router weight {w.dtype}"
        if (
            w.dim() != 2
            or w.size(0) % TILE_N
            or w.size(1) % 64
            or not w.is_contiguous()
        ):
            return f"router weight {tuple(w.shape)}"
        if get_exec().deterministic.enable_deterministic_inference:
            return "deterministic inference routes on torch.mm"
        if sglang_schedule(int(w.size(0)), int(w.size(1))) is None:
            return "SGLang serves this router shape off its MMA kernel"
        return ""

    @classmethod
    def build(cls, gate: torch.nn.Module) -> tuple[Optional[EarlyRouter], str]:
        """The early router of ``gate`` and "" when it serves at least one width bit for
        bit with ``tiny_gemm_bf16``, else None and why."""
        why = cls.why_not(gate)
        if why:
            return None, why
        warps, cluster, min_rows = sglang_schedule(*gate.weight.shape)
        router = cls(gate, warps, cluster, min_rows)
        if router.min_rows > router.max_rows:
            return None, "no decode width takes SGLang's MMA router"
        why = router.check()
        return (None, why) if why else (router, "")

    def serves(self, x: torch.Tensor) -> bool:
        return (
            self.min_rows <= x.size(0) <= self.max_rows
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.size(1) == self.k
            and x.stride(1) == 1
            and x.stride(0) % 16 == 0
            and x.data_ptr() % 32 == 0
        )

    def __call__(
        self, x: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        rows = x.size(0)
        if out is None:
            out = torch.empty((rows, self.n), dtype=torch.float32, device=x.device)
        _launch(
            self.kernel,
            (self.ctas, 1, 1),
            [
                _pointer(x),
                _pointer(self.weight),
                _pointer(out),
                ctypes.c_int64(x.stride(0)),
                ctypes.c_uint32(rows),
            ],
            torch.cuda.current_stream(x.device).cuda_stream,
            cluster=(self.cluster, 1, 1) if self.cluster > 1 else None,
        )
        return out

    def check(self) -> str:
        """ "" when the logits equal ``tiny_gemm_bf16``'s bit for bit at every served width
        (the layer's weight, random rows with a wide exponent range), else why not."""
        from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

        generator = torch.Generator(device=self.weight.device).manual_seed(41)
        for rows in range(self.min_rows, self.max_rows + 1):
            x = torch.randn(
                rows, self.k, device=self.weight.device, generator=generator
            ) * torch.exp2(
                torch.randint(
                    -8, 8, (rows, 1), device=self.weight.device, generator=generator
                ).float()
            )
            x = x.bfloat16()
            want = tiny_gemm_bf16(x, self.weight, out_dtype=torch.float32)
            got = self(x)
            torch.cuda.synchronize(self.weight.device)
            if not torch.equal(want.view(torch.int32), got.view(torch.int32)):
                return f"logits differ from tiny_gemm_bf16 at {rows} rows"
        return ""
