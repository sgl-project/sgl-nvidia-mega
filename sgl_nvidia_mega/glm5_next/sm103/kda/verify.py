# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Host wrappers and GB300 (SM103, 152 SM) cluster schedule for KdaClusterSplit."""

from __future__ import annotations

from functools import cache
from typing import Optional, Tuple

import torch

SUPPORTED_GLM53_HEADS = (8, 16, 32, 64)


def _cute_deps():
    """Lazily import CuTe DSL dependencies so CPU schedule planners stay importable."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream

    from .kernel import KdaClusterSplit
    from .primitives import fake, layout, stream, to_cute

    return (
        cutlass,
        cute,
        make_fake_stream,
        KdaClusterSplit,
        fake,
        layout,
        stream,
        to_cute,
    )


def decode_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    """Convert [3 * D, 1, W] or [3 * D, W] conv weight into [3, W, D] contiguous FP32."""
    w = weight.detach()
    if w.ndim == 3:
        w = w.squeeze(1)
    width = w.shape[-1]
    return w.view(3, -1, width).transpose(1, 2).contiguous().float()


# TP4 verify schedules measured on GB300 in a PDL chain (FlashInfer qkvbfg GEMM -> KDA -> FlashInfer
# o_proj). Opt-in: SGLANG_NVIDIA_MEGA_KDA_VERIFY_TUNED_SCHEDULES=1 -> the B=2/3 entries; =2 -> also B=1.
# Schedule = (early, lanes, occ, C, evict, trigger, owned_gates); every entry is bit-exact to the
# stock one (same per-row math and reduction order; only the CTA split, launch bounds and the
# folded g_b dot of tokens a CTA never writes differ). Keys (heads, B) or (heads, B, T).
KDA_TUNED_SCHEDULES_ENV = "SGLANG_NVIDIA_MEGA_KDA_VERIFY_TUNED_SCHEDULES"
_TP4_BATCH_SCHEDULES = {
    # chain us/layer stock -> entry (v4): T=6 28.58 -> 23.33, T=5 27.44 -> 21.73. occ 1 (no
    # 204-register cap; 128 CTAs fit one per SM) + owned gates.
    (16, 2): (0, 8, 1, 4, 0, 0, 1),
    # T=6 32.91 -> 28.07, T=5 28.72 -> 24.46: occ 2 kept (192 CTAs; every 1-CTA/SM split is
    # slower: C=4 occ 1 two waves, C=3 clusters do not co-schedule), owned gates.
    (16, 3): (0, 8, 2, 4, 0, 0, 1),
}
_TP4_B1_SCHEDULES = {
    # T=6 22.68 -> 20.64, T=5 21.10 -> 19.33 (owned gates; occ 1 at T=5).
    (16, 1, 6): (0, 8, 0, 4, 0, 0, 1),
    (16, 1, 5): (0, 8, 1, 4, 0, 0, 1),
}


@cache
def _sched_overrides():
    import os

    table = {}
    level = os.environ.get(KDA_TUNED_SCHEDULES_ENV, "0").strip().lower()
    if level in ("1", "2", "true", "yes"):
        table.update(_TP4_BATCH_SCHEDULES)
    if level == "2":
        table.update(_TP4_B1_SCHEDULES)
    return table


def select_verify_schedule(
    heads: int,
    requests: int,
    queries: int,
    device=None,
    *,
    allow_large_grid_c2: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """Select calibrated GB300 (SM103, 152 SM) cluster-split KDA schedule (early, lanes, occ, C).

    Returns None when C=1 is preferred (caller falls through to kda_decode_mtp +
    fused o_norm). Calibrated on GB300 SM103:
      - occ=0 (unrestricted 255 regs/thread) when total CTAs <= 128 (<= 1 CTA/SM).
      - occ=2 (204 regs/thread, zero spills) for 128 < total CTAs <= 256; avoid occ=3
        which spills history/wr to local memory.
      - C=4 beats C=8 at H=16 B=1 and beats C=2 at H=64 B=1 on GB300.
      - At H*B >= 256 (e.g. H=32 B=8, H=64 B=8/16), 1-CTA/head kda_decode_mtp wins.
    """
    if queries < 2 or queries > 16 or requests < 1:
        return None
    if queries <= 8:
        table = _sched_overrides()
        forced = table.get((heads, requests, queries), table.get((heads, requests)))
        if forced is not None:
            return forced
    occ_multi = 1 if queries > 8 else 2
    if heads == 8:  # TP8
        if requests == 1:
            return (0, 8, 0, 8)
        if requests == 2:
            return (0, 8, occ_multi, 8)
        if requests <= 4:
            return (0, 8, occ_multi, 4)
        if requests <= 8:
            return (0, 8, occ_multi, 2)
        return (0, 8, occ_multi, 2) if allow_large_grid_c2 else None
    if heads == 16:  # TP4
        if requests == 1:
            return (0, 8, 0, 4)
        if requests <= 4:
            return (0, 8, occ_multi, 4)
        if requests <= 8:
            return (0, 8, occ_multi, 2)
        return (0, 8, occ_multi, 2) if allow_large_grid_c2 else None
    if heads == 32:  # TP2
        if requests == 1:
            return (0, 8, 0, 4)
        if requests <= 4:
            return (0, 8, occ_multi, 2)
        return (0, 8, occ_multi, 2) if allow_large_grid_c2 else None
    if heads == 64:  # TP1 / DEP
        if requests == 1:
            return (0, 8, occ_multi, 4)
        if requests == 2:
            return (0, 8, occ_multi, 2)
        return (0, 8, occ_multi, 2) if allow_large_grid_c2 else None
    grid1 = heads * requests
    if grid1 <= 16:
        return (0, 8, 0 if grid1 * 4 <= 128 else occ_multi, 4)
    if grid1 <= 64:
        return (0, 8, occ_multi, 4)
    if grid1 <= 128:
        return (0, 8, occ_multi, 2)
    return (0, 8, occ_multi, 2) if allow_large_grid_c2 else None


def select_decode_schedule(
    heads: int,
    batch: int,
    device=None,
) -> Optional[Tuple[int, int, int, int]]:
    """Select GB300 cluster schedule for Q=1 plain decode (C in {2, 4, 8})."""
    if batch < 1:
        return None
    grid1 = heads * batch
    if grid1 <= 16:
        return (0, 8, 2, 8)
    if grid1 <= 32:
        return (0, 8, 2, 4)
    if grid1 <= 128:
        return (0, 8, 2, 2)
    return None


def _ensure_row_aligned_bf16(tensor: torch.Tensor) -> torch.Tensor:
    """Guarantee 16-byte base & row alignment for BF16 vector loads (zero-copy if already aligned)."""
    if (
        tensor.stride(-1) == 1
        and tensor.stride(0) % 8 == 0
        and tensor.data_ptr() % 16 == 0
    ):
        return tensor
    return tensor.contiguous()


@cache
def _compile_verify_executable(
    specs,
    heads: int,
    requests: int,
    queries: int,
    gate_mode: int,
    has_bias: bool,
    device_index: int,
    schedule: Tuple[int, ...],
    fast_math: bool,
    separate_ring_index: bool,
    zero_slot_valid: bool,
    ring_rows_arg: bool = False,
    fold_gate_proj: bool = False,
):
    cutlass, cute, make_fake_stream, KdaClusterSplit, fake, _, _, _ = _cute_deps()
    args = tuple(fake(*spec) for spec in specs)
    kernel = KdaClusterSplit(
        ring_rows_arg=ring_rows_arg,
        fold_gate_proj=fold_gate_proj,
        heads=heads,
        batch=requests,
        gate_mode=gate_mode,
        has_bias=has_bias,
        schedule=schedule,
        tokens=queries,
        replayssm=True,
        fast_math=fast_math,
        separate_ring_index=separate_ring_index,
        zero_slot_valid=zero_slot_valid,
    )
    scalars = tuple(cutlass.Float32(v) for v in (-5.0, 128**-0.5, 1e-5))
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )


@cache
def _compile_decode_executable(
    specs,
    heads: int,
    batch: int,
    gate_mode: int,
    has_bias: bool,
    device_index: int,
    schedule: Tuple[int, ...],
    fast_math: bool,
    zero_slot_valid: bool,
):
    cutlass, cute, make_fake_stream, KdaClusterSplit, fake, _, _, _ = _cute_deps()
    args = tuple(fake(*spec) for spec in specs)
    kernel = KdaClusterSplit(
        heads=heads,
        batch=batch,
        gate_mode=gate_mode,
        has_bias=has_bias,
        schedule=schedule,
        tokens=1,
        replayssm=False,
        fast_math=fast_math,
        separate_ring_index=False,
        zero_slot_valid=zero_slot_valid,
    )
    scalars = tuple(cutlass.Float32(v) for v in (-5.0, 128**-0.5, 1e-5))
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )


class PreparedGlmKdaVerify:
    """Prepared SM103 cluster-split KDA ReplaySSM verify executor for GLM-5.3-Flash.

    Accepts separate unpacked inputs:
        mixed_qkv : BF16 [M, 3*D]   (from NVFP4 qkv_proj)
        f_a       : BF16 [M, 128]   (zero-copy slice of fused_bfg_a_proj or f_a_proj)
        beta      : BF16 [M, H]     (zero-copy slice of fused_bfg_a_proj or b_proj)
        onorm_g   : BF16 [M, D]     (from g_b_proj)

    Fuses f_b_proj (warp 4 MMA + safe-gate + DSMEM decay multicast) and gated o_norm.
    Persistent conv_state and ssm_state are read-only; writes conv_window and the
    4 ReplaySSM rings (optionally indexed by scratch_rows when separate_ring_index=True).
    """

    def __init__(
        self,
        *,
        conv_weight: torch.Tensor,
        f_b_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        lower_bound: float = -5.0,
        eps: float = 1e-5,
        conv_dim_first: bool = False,
        gate_mode: int = 0,
        fast_math: bool = False,
        separate_ring_index: bool = False,
        zero_slot_valid: bool = True,
        g_b_weight: Optional[torch.Tensor] = None,
    ):
        self.heads = int(a_log.numel())
        self.dim = self.heads * 128
        self.device = dt_bias.device
        self.has_bias = False
        self.conv_dim_first = bool(conv_dim_first)
        self.gate_mode = int(gate_mode)
        self.fast_math = bool(fast_math)
        self.separate_ring_index = bool(separate_ring_index)
        self.zero_slot_valid = bool(zero_slot_valid)
        # Layer-megakernel step 1: g_b_proj folded into the kernel (run(..., onorm_g=g_a)).
        self.g_b_weight = None
        if g_b_weight is not None:
            gb = g_b_weight.detach().contiguous()
            if gb.shape != (self.dim, 128) or gb.dtype != torch.bfloat16:
                raise ValueError(
                    f"Expected g_b_weight BF16[{(self.dim, 128)}], got {gb.dtype}{tuple(gb.shape)}"
                )
            self.g_b_weight = gb

        conv_w = decode_conv_weight(conv_weight)
        fb = f_b_weight.detach().contiguous()
        if fb.shape != (self.dim, 128) or fb.dtype != torch.bfloat16:
            raise ValueError(
                f"Expected f_b_weight BF16[{(self.dim, 128)}], got {fb.dtype}{tuple(fb.shape)}"
            )
        norm_w = norm_weight.detach().float().contiguous()
        if norm_w.shape != (128,):
            raise ValueError(
                f"Expected norm_weight FP32[(128,)], got {tuple(norm_w.shape)}"
            )

        self.weights = (
            conv_w,
            dt_bias.detach().reshape(-1).contiguous(),  # dummy bias
            fb,
            a_log.detach().reshape(-1).contiguous(),
            dt_bias.detach().reshape(-1).contiguous(),
            norm_w,
        )
        cutlass, *_ = _cute_deps()
        self.scalars = tuple(
            map(cutlass.Float32, (float(lower_bound), 128**-0.5, float(eps)))
        )

    def _operands(
        self,
        mixed_qkv: torch.Tensor,
        f_a: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        out: torch.Tensor,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        scratch_rows: torch.Tensor,
        conv_window: torch.Tensor,
        rings: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ):
        conv = conv_state if self.conv_dim_first else conv_state.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        return (
            _ensure_row_aligned_bf16(mixed_qkv),
            w,
            bias,
            conv,
            _ensure_row_aligned_bf16(f_a),
            beta,
            a_log,
            dt,
            state_slots,
            ssm_state,
            _ensure_row_aligned_bf16(out),
            _ensure_row_aligned_bf16(onorm_g),
            norm,
            fb,
            scratch_rows,
            conv_window.transpose(-1, -2),
            *rings,
        )

    def run(
        self,
        mixed_qkv: torch.Tensor,
        f_a: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        scratch_rows: torch.Tensor,
        conv_window: torch.Tensor,
        rings: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        query_width: int,
        schedule: Optional[Tuple[int, ...]] = None,
        ring_rows: Optional[torch.Tensor] = None,
        fold_gate_proj: bool = False,
    ) -> torch.Tensor:
        """``ring_rows``: request-scoped ReplaySSM ring rows [B_req] (else the ring is
        indexed like ``separate_ring_index`` says). ``fold_gate_proj``: ``onorm_g`` is
        g_a [M, 128] and the kernel applies g_b_weight itself."""
        if fold_gate_proj and self.g_b_weight is None:
            raise ValueError("fold_gate_proj needs g_b_weight at construction")
        total_tokens = mixed_qkv.shape[0]
        if total_tokens % query_width != 0:
            raise ValueError(
                f"Dense verify requires total_tokens ({total_tokens}) % query_width ({query_width}) == 0"
            )
        requests = total_tokens // query_width
        if schedule is None:
            schedule = select_verify_schedule(
                self.heads, requests, query_width, self.device
            )
            if schedule is None:
                raise ValueError(
                    f"No cluster schedule (C>=2) for H={self.heads}, B={requests}, Q={query_width}; "
                    "fall through to kda_decode_mtp + fused o_norm"
                )
        if out is None:
            out = torch.empty(
                (total_tokens, self.dim),
                dtype=torch.bfloat16,
                device=mixed_qkv.device,
            )
        if beta.ndim == 3:
            beta = beta.squeeze(0)
        ops = self._operands(
            mixed_qkv,
            f_a,
            beta,
            onorm_g,
            out,
            conv_state=conv_state,
            ssm_state=ssm_state,
            state_slots=state_slots[:requests],
            scratch_rows=scratch_rows[:requests],
            conv_window=conv_window,
            rings=rings,
        )
        if ring_rows is not None:
            ops = (*ops, ring_rows[:requests])
        if fold_gate_proj:
            ops = (*ops, self.g_b_weight)
        _, _, _, _, _, layout, stream, to_cute = _cute_deps()
        specs = tuple(layout(t) for t in ops)
        exe = _compile_verify_executable(
            specs,
            self.heads,
            requests,
            query_width,
            self.gate_mode,
            self.has_bias,
            self.device.index,
            tuple(schedule),
            self.fast_math,
            self.separate_ring_index,
            self.zero_slot_valid,
            ring_rows is not None,
            bool(fold_gate_proj),
        )
        views = tuple(to_cute(t, 16) for t in ops)
        exe(*views[:13], *self.scalars, *views[13:], stream(self.device))
        return out


class PreparedGlmKdaDecode:
    """Prepared SM103 cluster-split KDA Q=1 plain decode executor (in-place state/conv)."""

    def __init__(
        self,
        *,
        conv_weight: torch.Tensor,
        f_b_weight: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_weight: torch.Tensor,
        lower_bound: float = -5.0,
        eps: float = 1e-5,
        conv_dim_first: bool = False,
        gate_mode: int = 0,
        fast_math: bool = False,
        zero_slot_valid: bool = True,
    ):
        self.heads = int(a_log.numel())
        self.dim = self.heads * 128
        self.device = dt_bias.device
        self.has_bias = False
        self.conv_dim_first = bool(conv_dim_first)
        self.gate_mode = int(gate_mode)
        self.fast_math = bool(fast_math)
        self.zero_slot_valid = bool(zero_slot_valid)

        self.weights = (
            decode_conv_weight(conv_weight),
            dt_bias.detach().reshape(-1).contiguous(),
            f_b_weight.detach().contiguous(),
            a_log.detach().reshape(-1).contiguous(),
            dt_bias.detach().reshape(-1).contiguous(),
            norm_weight.detach().float().contiguous(),
        )
        cutlass, *_ = _cute_deps()
        self.scalars = tuple(
            map(cutlass.Float32, (float(lower_bound), 128**-0.5, float(eps)))
        )

    def run(
        self,
        mixed_qkv: torch.Tensor,
        f_a: torch.Tensor,
        beta: torch.Tensor,
        onorm_g: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        *,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        state_slots: torch.Tensor,
        schedule: Optional[Tuple[int, ...]] = None,
    ) -> torch.Tensor:
        batch = mixed_qkv.shape[0]
        if schedule is None:
            schedule = select_decode_schedule(self.heads, batch, self.device)
            if schedule is None:
                raise ValueError(
                    f"No cluster decode schedule (C>=2) for H={self.heads}, B={batch}"
                )
        if out is None:
            out = torch.empty(
                (batch, self.dim), dtype=torch.bfloat16, device=mixed_qkv.device
            )
        if beta.ndim == 3:
            beta = beta.squeeze(0)
        conv = conv_state if self.conv_dim_first else conv_state.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        ops = (
            _ensure_row_aligned_bf16(mixed_qkv),
            w,
            bias,
            conv,
            _ensure_row_aligned_bf16(f_a),
            beta,
            a_log,
            dt,
            state_slots[:batch],
            ssm_state,
            _ensure_row_aligned_bf16(out),
            _ensure_row_aligned_bf16(onorm_g),
            norm,
            fb,
        )
        _, _, _, _, _, layout, stream, to_cute = _cute_deps()
        specs = tuple(layout(t) for t in ops)
        exe = _compile_decode_executable(
            specs,
            self.heads,
            batch,
            self.gate_mode,
            self.has_bias,
            self.device.index,
            tuple(schedule),
            self.fast_math,
            self.zero_slot_valid,
        )
        views = tuple(to_cute(t, 16) for t in ops)
        exe(*views[:13], *self.scalars, *views[13:], stream(self.device))
        return out
