# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Unified runtime for fused 1-shot rotating-sentinel AllReduce + single-pass mHC:
  - TP2 / TP4: Intra-tray NVLink 1-shot rotating-sentinel IPC AllReduce
  - TP8:       2-tray MNNVL NVSwitch hardware multicast 1-shot sentinel AllReduce
               (``MCAST_1SHOT``, with explicit ``UNICAST_1SHOT`` when multicast is unavailable)
fused with single-pass SM103 4-stream mHC boundary and:
  - Plain BF16 partial (``run_ar_mhc``)
  - FlashInfer top_k=8 deferred MoE finalize + shared-add (``run_deferred_moe_ar_mhc``)
  - MegaMoE (``Nvfp4MoeSmallM_Flash``) FP32 atomic buffer read + in-place zero +
    shared-add (``run_deferred_fp32_ar_mhc``)
"""

from __future__ import annotations

import logging
import os
import weakref
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist

from sgl_nvidia_mega.glm5_next.sm103 import load_sm103_cpp_extension

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "srt/layers/dp_attention.py": ("is_dp_attention_enabled",),
    "srt/runtime_context.py": (
        "get_parallel",
        '"tp_size"',
        '"pp_size"',
        '"attn_cp_size"',
        '"tp_group"',
    ),
}

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_EXT_IPC = None
_EXT_TP8 = None
_RUNTIME: Optional[OneshotArMhcRuntime] = None

ONESHOT_AR_MHC_MAX_M = 32
ONESHOT_AR_MHC_HIDDEN = 4096
ONESHOT_AR_MHC_HC_MULT = 4
ONESHOT_AR_MHC_POST_MULT = 2.0


def _deadline_ns(deadline_s: float) -> int:
    ns = int(round(float(deadline_s) * 1e9))
    if ns <= 0:
        raise ValueError(f"oneshot_ar_mhc requires deadline_s > 0, got {deadline_s!r}")
    return ns


def _build_ext(name: str, source_file: str, arch_override: Optional[str] = None):
    flags = ["--use_fast_math"]
    # SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL=1 builds the cluster AR+mHC kernels with the parallel lane poll
    # (every pending lane checked before the still-pending ones are reloaded; bit-identical outputs).
    if (
        os.environ.get("SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL", "0") not in ("", "0")
        and "ar_mhc" in name
    ):
        flags.append("-DARMHC_PARALLEL_POLL")
        name = name + "_ppoll"
    return load_sm103_cpp_extension(
        name=name,
        build_subdir=name,
        sources=[str(_THIS_DIR / source_file)],
        extra_include_paths=[str(_THIS_DIR)],
        extra_cuda_cflags=flags,
        arch_override=arch_override,
    )


def load_oneshot_ar_mhc_extension(arch_override: Optional[str] = None):
    """Compile (with flock) and load TP2/TP4 IPC extension."""
    global _EXT_IPC
    if _EXT_IPC is None:
        _EXT_IPC = _build_ext(
            "oneshot_ar_mhc_sm103_ext",
            "oneshot_ar_mhc_sm103.cu",
            arch_override=arch_override,
        )
    return _EXT_IPC


def load_oneshot_mnnvl_tp8_extension(arch_override: Optional[str] = None):
    """Compile (with flock) and load TP8 MNNVL extension."""
    global _EXT_TP8
    if _EXT_TP8 is None:
        _EXT_TP8 = _build_ext(
            "oneshot_mnnvl_tp8_sm103_ext",
            "oneshot_mnnvl_tp8_sm103.cu",
            arch_override=arch_override,
        )
    return _EXT_TP8


def _alloc_mnnvl_symmetric_buffer(
    nbytes: int, tp_group, device: torch.device
) -> Tuple[str, List[int], int, object]:
    """Allocate 8-rank cross-tray MNNVL symmetric buffer with multicast mapping."""
    world_size = int(tp_group.world_size)
    rank = int(tp_group.rank_in_group)
    err_symm = None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        pg = getattr(tp_group, "device_group", None) or dist.group.WORLD
        if hasattr(symm_mem, "enable_symm_mem_for_group"):
            symm_mem.enable_symm_mem_for_group(pg.group_name)
        storage = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(storage, pg)
        ptrs = [int(p) for p in handle.buffer_ptrs]
        mc = int(handle.multicast_ptr or 0)
        if len(ptrs) == world_size:
            return "torch_symm_mem", ptrs, mc, (storage, handle)
        err_symm = f"len(ptrs)={len(ptrs)} != {world_size}"
    except (ImportError, RuntimeError) as e:
        err_symm = repr(e)

    from flashinfer.comm.mnnvl import McastGPUBuffer, TorchDistBackend

    buf = McastGPUBuffer(
        nbytes, world_size, rank, device, TorchDistBackend(group=tp_group.cpu_group)
    )
    ptrs = [int(buf.get_unicast_ptr(r)) for r in range(world_size)]
    mc = int(buf.get_multicast_ptr() or 0)
    return f"flashinfer_mcast (symm_mem note: {err_symm})", ptrs, mc, (buf,)


def _pick_splits_k_tp8(m: int) -> int:
    # SM103 TP8 MCAST_1SHOT split-K schedule:
    #   M<=12 -> sk16, 13<=M<=24 -> sk8, 25<=M<=32 -> sk4
    if m <= 12:
        return 16
    if m <= 24:
        return 8
    return 4


class OneshotArMhcRuntime:
    """Singleton per-rank ring and scratch buffers for fused 1-shot AR + mHC (TP2/TP4 IPC & TP8 MNNVL)."""

    def __init__(
        self,
        tp_group,
        *,
        deadline_s: float,
        max_m: int = ONESHOT_AR_MHC_MAX_M,
    ) -> None:
        self.tp_size = int(tp_group.world_size)
        self.tp_rank = int(tp_group.rank_in_group)
        self.max_m = int(max_m)
        self.deadline_ns = _deadline_ns(deadline_s)
        self.ring_id = 0
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.use_pdl = True
        # Deferred Sinkhorn (needs the cluster path): a boundary writes the raw comb
        # logits and the next boundary finishes Sinkhorn under its all-reduce. Raw outputs are
        # tracked by identity; finalize_comb() converts one for any other reader.
        self.defer_sinkhorn = os.environ.get(
            "SGLANG_NVIDIA_MEGA_ARMHC_DEFER_SINKHORN", "0"
        ) not in ("", "0")
        self._raw_combs = {}
        self._hc_eps = None
        self.is_tp8 = self.tp_size == 8
        self._symm_keepalive = None
        self.tp8_mode = 0
        self.tp8_backend = ""
        # TP8 cluster AR+mHC (the TP4 cluster/PUSH/XFIRST/deferred-Sinkhorn kernels at world size 8) on a
        # second MNNVL fabric ring. SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER=1 (needs ARMHC_CLUSTER=1 + EARLY_PDL=1);
        # M above the co-resident 16-CTA cluster count keeps the stock oneshot_mnnvl_tp8 kernel.
        self.tp8_cluster = False
        self.ext_cl = None
        self.row_steps_cl = None
        self.ring_cl = 1

        if self.tp_size not in (2, 4, 8):
            raise ValueError(
                f"oneshot_ar_mhc requires TP2, TP4, or TP8, got TP{self.tp_size}"
            )

        if self.is_tp8:
            self.ext = load_oneshot_mnnvl_tp8_extension()
            nbytes = int(self.ext.ring_bytes_required(self.max_m))
            backend, peer_ptrs, mcast_ptr, keepalive = _alloc_mnnvl_symmetric_buffer(
                nbytes, tp_group, self.device
            )
            self._symm_keepalive = keepalive
            self.tp8_backend = backend
            # Prefer MCAST_1SHOT when NVSwitch multicast is mapped; select UNICAST_1SHOT explicitly otherwise.
            if mcast_ptr == 0:
                if self.tp_rank == 0:
                    logger.info(
                        "oneshot_ar_mhc TP8: multicast_ptr==0 on %s, using UNICAST_1SHOT",
                        backend,
                    )
                self.tp8_mode = 1
            else:
                self.tp8_mode = 0
            self.ext.init_mnnvl_ring(
                self.ring_id,
                self.tp_rank,
                self.max_m,
                peer_ptrs,
                mcast_ptr,
            )
            # Barrier after sentinel fill so no peer pushes before all 8 rings are armed.
            dist.barrier(group=tp_group.cpu_group)
            if os.environ.get("SGLANG_NVIDIA_MEGA_ARMHC_TP8_CLUSTER", "0") not in (
                "",
                "0",
            ) and os.environ.get("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER", "0") not in (
                "",
                "0",
            ):
                self._init_tp8_cluster(tp_group)
        else:
            self.ext = load_oneshot_ar_mhc_extension()
            local_handle = self.ext.alloc_ipc_ring_buf(
                self.ring_id, self.tp_size, self.max_m
            )
            local_bytes = local_handle.cpu().numpy().tobytes()
            gathered_bytes = [None] * self.tp_size
            dist.all_gather_object(
                gathered_bytes, local_bytes, group=tp_group.cpu_group
            )
            all_handles = [
                torch.frombuffer(bytearray(b), dtype=torch.uint8).clone()
                for b in gathered_bytes
            ]
            self.ext.init_ipc_ring(
                self.ring_id,
                self.tp_rank,
                self.tp_size,
                self.max_m,
                all_handles,
            )
            dist.barrier(group=tp_group.cpu_group)
            # 16-CTA cluster AR+mHC kernel (default off). Prepare it here, outside
            # CUDA-graph capture (sets the non-portable cluster-size attribute, checks occupancy).
            if os.environ.get("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER", "0") not in ("", "0"):
                cl = self.ext.set_ar_mhc_cluster_mode(-1, -1, -1, self.tp_size)
                if self.tp_rank == 0:
                    logger.info(
                        "oneshot_ar_mhc cluster path: enabled=%d flags=%d max_m=%d max_active_clusters=%d",
                        *cl,
                    )
                    # Multi-row cluster kernel (SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_RPC_MAX_M, default 0 = off)
                    rp = self.ext.set_ar_mhc_cluster_rpc(-1)
                    logger.info(
                        "oneshot_ar_mhc cluster RPC path: rpc_max_m=%d max_active_rpc=%d",
                        *rp,
                    )

        # Static workspace tensors (reused across all layers & CUDA-graph replays).
        self.part_ws = torch.zeros(
            (self.max_m * 32 * 32,), dtype=torch.float32, device=self.device
        )
        self.tickets = torch.zeros((self.max_m,), dtype=torch.int32, device=self.device)
        self.row_steps = torch.zeros(
            (self.max_m,), dtype=torch.int32, device=self.device
        )

        if self.tp_rank == 0:
            if self.is_tp8:
                mode_name = "MCAST_1SHOT" if self.tp8_mode == 0 else "UNICAST_1SHOT"
                logger.info(
                    "oneshot_ar_mhc TP8 MNNVL initialized (backend=%s, mode=%s, max_m=%d, pdl=%s, deadline_s=%.3f)",
                    self.tp8_backend,
                    mode_name,
                    self.max_m,
                    self.use_pdl,
                    self.deadline_ns * 1e-9,
                )
            else:
                logger.info(
                    "oneshot_ar_mhc IPC initialized (tp=%d, max_m=%d, pdl=%s, deadline_s=%.3f)",
                    self.tp_size,
                    self.max_m,
                    self.use_pdl,
                    self.deadline_ns * 1e-9,
                )

    def _init_tp8_cluster(self, tp_group) -> None:
        ext = load_oneshot_ar_mhc_extension()
        nbytes = int(ext.mnnvl8_ring_bytes(self.max_m))
        backend, peer_ptrs, mcast_ptr, keepalive = _alloc_mnnvl_symmetric_buffer(
            nbytes, tp_group, self.device
        )
        self._symm_keepalive_cl = keepalive
        ext.init_mnnvl8_ring(
            self.ring_cl, self.tp_rank, self.max_m, peer_ptrs, int(mcast_ptr)
        )
        dist.barrier(group=tp_group.cpu_group)
        cl = ext.set_ar_mhc_cluster_mode(-1, -1, -1, 8)
        self.row_steps_cl = torch.zeros(
            (self.max_m,), dtype=torch.int32, device=self.device
        )
        self.ext_cl = ext
        # The TP8 instantiations are built with the early PDL trigger only (SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1).
        self.tp8_cluster = bool(cl[0]) and int(cl[3]) > 0 and bool(int(cl[1]) & 2)
        if bool(cl[0]) and not self.tp8_cluster and self.tp_rank == 0:
            logger.warning(
                "oneshot_ar_mhc TP8 cluster path off (needs SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1 and a co-resident "
                "16-CTA cluster): flags=%d max_active_clusters=%d; TP8 boundaries run the stock kernel",
                cl[1],
                cl[3],
            )
        if self.tp_rank == 0:
            logger.info(
                "oneshot_ar_mhc TP8 cluster path: on=%s backend=%s mode=%s enabled=%d flags=%d max_m=%d "
                "max_active_clusters=%d",
                self.tp8_cluster,
                backend,
                "MCAST" if mcast_ptr else "UNICAST",
                *cl,
            )

    def _cl8(self, m: int) -> bool:
        return self.tp8_cluster and bool(
            self.ext_cl.ar_mhc_cluster_will_run(m, 8, self.use_pdl)
        )

    def supports_m(self, m: int) -> bool:
        return 1 <= m <= self.max_m

    def _alloc_outputs(self, m: int, device: torch.device):
        residual_out = torch.empty(
            (m, ONESHOT_AR_MHC_HC_MULT * ONESHOT_AR_MHC_HIDDEN),
            dtype=torch.bfloat16,
            device=device,
        )
        x_normed = torch.empty(
            (m, ONESHOT_AR_MHC_HIDDEN), dtype=torch.bfloat16, device=device
        )
        next_post = torch.empty(
            (m, ONESHOT_AR_MHC_HC_MULT), dtype=torch.float32, device=device
        )
        next_comb = torch.empty(
            (m, ONESHOT_AR_MHC_HC_MULT * ONESHOT_AR_MHC_HC_MULT),
            dtype=torch.float32,
            device=device,
        )
        return residual_out, x_normed, next_post, next_comb

    def is_raw_comb(self, t: Optional[torch.Tensor]) -> bool:
        if t is None:
            return False
        r = self._raw_combs.get(id(t))
        return r is not None and r() is t

    def finalize_comb(self, t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Raw comb logits (deferred Sinkhorn) -> Sinkhorn comb; any other tensor is returned as is."""
        if not self.is_raw_comb(t):
            return t
        out = torch.empty_like(t)
        (self.ext_cl if self.is_tp8 else self.ext).finalize_raw_comb(
            t, out, float(self._hc_eps)
        )
        return out

    def _set_comb_flags(
        self, m: int, prev_comb: torch.Tensor, hc_eps: float, raw_ok: bool
    ):
        """Returns (prev_comb, out_raw) after arming the next launch's deferred-Sinkhorn flags."""
        if self.is_tp8 and not self.tp8_cluster:
            return self.finalize_comb(prev_comb), False
        ext = self.ext_cl if self.is_tp8 else self.ext
        self._hc_eps = hc_eps
        in_raw = self.is_raw_comb(prev_comb)
        cluster = (in_raw or self.defer_sinkhorn) and bool(
            ext.ar_mhc_cluster_will_run(m, self.tp_size, self.use_pdl)
        )
        if in_raw and not cluster:
            prev_comb, in_raw = self.finalize_comb(prev_comb), False
        out_raw = bool(self.defer_sinkhorn and raw_ok and cluster)
        if in_raw or out_raw:
            ext.set_ar_mhc_next_comb_flags((1 if in_raw else 0) | (2 if out_raw else 0))
        return prev_comb, out_raw

    def _mark_raw(self, t: torch.Tensor) -> None:
        self._raw_combs = {k: v for k, v in self._raw_combs.items() if v() is not None}
        self._raw_combs[id(t)] = weakref.ref(t)

    @staticmethod
    def _prep_prev(prev_post: torch.Tensor, prev_comb: torch.Tensor, m: int):
        if not prev_post.is_contiguous():
            prev_post = prev_post.contiguous()
        if not prev_comb.is_contiguous():
            prev_comb = prev_comb.contiguous()
        return prev_post, prev_comb

    def run_ar_mhc(
        self,
        *,
        x_local: torch.Tensor,
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        hc_post_mult: float = ONESHOT_AR_MHC_POST_MULT,
        next_comb_raw_ok: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = int(x_local.shape[0])
        res_in = residual if residual.is_contiguous() else residual.contiguous()
        prev_post, prev_comb = self._prep_prev(prev_post, prev_comb, m)
        out_raw = False
        residual_out, x_normed, next_post, next_comb = self._alloc_outputs(
            m, x_local.device
        )
        if self.is_tp8 and not self._cl8(m):
            prev_comb = self.finalize_comb(prev_comb)
            self.ext.oneshot_tp8_ar_mhc_run(
                self.ring_id,
                self.tp8_mode,
                x_local.contiguous(),
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                _pick_splits_k_tp8(m),
                self.use_pdl,
                self.deadline_ns,
            )
        else:
            prev_comb, out_raw = self._set_comb_flags(
                m, prev_comb, hc_eps, next_comb_raw_ok
            )
            ext, ring, row_steps = (
                (self.ext_cl, self.ring_cl, self.row_steps_cl)
                if self.is_tp8
                else (self.ext, self.ring_id, self.row_steps)
            )
            ext.oneshot_ar_mhc_run(
                ring,
                x_local.contiguous(),
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                0,
                self.use_pdl,
                self.deadline_ns,
            )
        if out_raw:
            self._mark_raw(next_comb)
        return x_normed, residual_out, next_comb, next_post

    def run_deferred_moe_ar_mhc(
        self,
        *,
        routed_output: torch.Tensor,
        expert_weights: torch.Tensor,
        permuted_indices: torch.Tensor,
        shared_output: Optional[torch.Tensor],
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        hc_post_mult: float = ONESHOT_AR_MHC_POST_MULT,
        next_comb_raw_ok: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = int(expert_weights.shape[0])
        res_in = residual if residual.is_contiguous() else residual.contiguous()
        prev_post, prev_comb = self._prep_prev(prev_post, prev_comb, m)
        out_raw = False
        residual_out, x_normed, next_post, next_comb = self._alloc_outputs(
            m, routed_output.device
        )
        shared_arg = (
            shared_output.contiguous()
            if (shared_output is not None and shared_output.numel() > 0)
            else None
        )
        if self.is_tp8 and not self._cl8(m):
            prev_comb = self.finalize_comb(prev_comb)
            self.ext.oneshot_tp8_deferred_moe_ar_mhc_run(
                self.ring_id,
                self.tp8_mode,
                routed_output.contiguous(),
                expert_weights.contiguous(),
                permuted_indices.contiguous(),
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                _pick_splits_k_tp8(m),
                self.use_pdl,
                self.deadline_ns,
            )
        else:
            prev_comb, out_raw = self._set_comb_flags(
                m, prev_comb, hc_eps, next_comb_raw_ok
            )
            ext, ring, row_steps = (
                (self.ext_cl, self.ring_cl, self.row_steps_cl)
                if self.is_tp8
                else (self.ext, self.ring_id, self.row_steps)
            )
            ext.oneshot_deferred_moe_ar_mhc_run(
                ring,
                routed_output.contiguous(),
                expert_weights.contiguous(),
                permuted_indices.contiguous(),
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                0,
                self.use_pdl,
                self.deadline_ns,
            )
        if out_raw:
            self._mark_raw(next_comb)
        return x_normed, residual_out, next_comb, next_post

    def run_deferred_fp32_ar_mhc(
        self,
        *,
        moe_fp32: torch.Tensor,
        shared_output: Optional[torch.Tensor],
        residual: torch.Tensor,
        prev_post: torch.Tensor,
        prev_comb: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_eps: float,
        norm_eps: float,
        hc_post_mult: float = ONESHOT_AR_MHC_POST_MULT,
        next_comb_raw_ok: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Consume & zero MegaMoE out_fp32[M, 4096] in-place + optional shared BF16 add -> AR + mHC."""
        m = int(moe_fp32.shape[0])
        res_in = residual if residual.is_contiguous() else residual.contiguous()
        prev_post, prev_comb = self._prep_prev(prev_post, prev_comb, m)
        out_raw = False
        residual_out, x_normed, next_post, next_comb = self._alloc_outputs(
            m, moe_fp32.device
        )
        shared_arg = (
            shared_output.contiguous()
            if (shared_output is not None and shared_output.numel() > 0)
            else None
        )
        if self.is_tp8 and not self._cl8(m):
            prev_comb = self.finalize_comb(prev_comb)
            self.ext.oneshot_tp8_deferred_fp32_ar_mhc_run(
                self.ring_id,
                self.tp8_mode,
                moe_fp32,
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                self.row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                _pick_splits_k_tp8(m),
                self.use_pdl,
                self.deadline_ns,
            )
        else:
            prev_comb, out_raw = self._set_comb_flags(
                m, prev_comb, hc_eps, next_comb_raw_ok
            )
            ext, ring, row_steps = (
                (self.ext_cl, self.ring_cl, self.row_steps_cl)
                if self.is_tp8
                else (self.ext, self.ring_id, self.row_steps)
            )
            ext.oneshot_deferred_fp32_ar_mhc_run(
                ring,
                moe_fp32,
                shared_arg,
                res_in,
                prev_post,
                prev_comb,
                hc_fn,
                hc_scale,
                hc_base,
                norm_weight,
                residual_out,
                x_normed,
                next_post,
                next_comb,
                self.part_ws,
                self.tickets,
                row_steps,
                float(rms_eps),
                float(hc_eps),
                float(norm_eps),
                float(hc_post_mult),
                0,
                self.use_pdl,
                self.deadline_ns,
            )
        if out_raw:
            self._mark_raw(next_comb)
        return x_normed, residual_out, next_comb, next_post


def init_oneshot_ar_mhc_runtime(
    tp_group,
    *,
    deadline_s: float,
    max_m: int = ONESHOT_AR_MHC_MAX_M,
) -> Optional[OneshotArMhcRuntime]:
    """Collectively initialize the singleton fused 1-shot AR + mHC runtime before CUDA-graph capture."""
    global _RUNTIME
    _deadline_ns(deadline_s)
    if _RUNTIME is not None:
        return _RUNTIME
    if tp_group is None or int(tp_group.world_size) not in (2, 4, 8):
        return None
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return None
    _RUNTIME = OneshotArMhcRuntime(
        tp_group=tp_group, deadline_s=deadline_s, max_m=max_m
    )
    return _RUNTIME


def get_oneshot_ar_mhc_runtime() -> Optional[OneshotArMhcRuntime]:
    return _RUNTIME


def prepare_oneshot_ar_mhc_runtime(
    *, deadline_s: float
) -> Optional[OneshotArMhcRuntime]:
    """Initialize the fused 1-shot AR + mHC ring once on TP2/TP4/TP8 SM103 before CUDA-graph capture."""
    global _RUNTIME
    _deadline_ns(deadline_s)
    if _RUNTIME is not None:
        return _RUNTIME
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return None
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    if is_dp_attention_enabled():
        return None
    parallel = get_parallel()
    if (
        parallel.tp_size not in (2, 4, 8)
        or parallel.pp_size != 1
        or parallel.attn_cp_size != 1
    ):
        return None
    _RUNTIME = OneshotArMhcRuntime(
        parallel.tp_group,
        deadline_s=deadline_s,
        max_m=ONESHOT_AR_MHC_MAX_M,
    )
    return _RUNTIME
