# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""host3: per-rank host-side levers of the TEP16 DFlash decode round. Each lever produces the same integers on the
same rank (bit-exact).

H3_CACC=1  dflash_utils.block_accept_tokens (the committed block: drafted tokens shifted left, bonus scattered at
  accept_len, commit lens = accept_len + 1; ~8 eager torch ops) as one Triton launch. DFlashWorkerV2._accept_block
  calls it when it does not use the Triton dflash_commit_block; HookRegistry also rebinds dflash_worker_v2's and
  dfly_worker_v2's ``from`` imports of it.
H3_BLOC=1  DFlashDraftKVRing.block_locs on a paged ring (index min_pos, subtract, ring-locs kernel, add sink: ~5 ops)
  as one Triton launch with the same integer arithmetic.

H3_MESH and H3_ENS belong to the SGLang-side host3 plugin, not to this copy; setting them here only logs that this
copy ignores them.
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("host3_plugin")

_CACC = os.environ.get("H3_CACC", "0") not in ("", "0")
_BLOC = os.environ.get("H3_BLOC", "0") not in ("", "0")


# ------------------------------------------------------------------------------------------------ per-rank levers
_K = {}


def _kernels():
    if _K:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def _h3_commit_kernel(
        cand_ptr,
        acc_ptr,
        bonus_ptr,
        out_ptr,
        clen_ptr,
        cand_s0,
        cand_s1,
        acc_s0,
        bonus_s0,
        K: tl.constexpr,
        KP: tl.constexpr,
    ):
        b = tl.program_id(0)
        j = tl.arange(0, KP)
        acc = tl.load(acc_ptr + b * acc_s0).to(tl.int64)
        bonus = tl.load(bonus_ptr + b * bonus_s0).to(tl.int64)
        c = tl.load(
            cand_ptr + b * cand_s0 + (j + 1) * cand_s1, mask=j < K - 1, other=0
        ).to(tl.int64)
        tl.store(
            out_ptr + b * K + j, tl.where(j.to(tl.int64) == acc, bonus, c), mask=j < K
        )
        tl.store(clen_ptr + b, (acc.to(tl.int32) + 1))

    @triton.jit
    def _h3_bloc_kernel(
        rpi_ptr,
        pos_ptr,
        minpos_ptr,
        out_ptr,
        num_tokens,
        rpi_s0,
        pos_s0,
        block_size,
        rows_per_req,
        sink_rows,
        POS32: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_tokens
        req = tl.load(rpi_ptr + (offs // block_size) * rpi_s0, mask=mask, other=0).to(
            tl.int64
        )
        mp = tl.load(minpos_ptr + req, mask=mask, other=0)
        p = tl.load(pos_ptr + offs * pos_s0, mask=mask, other=0)
        if POS32:  # stock: positions (int32) - min_pos.to(int32), in int32
            pos = (p - mp.to(tl.int32)).to(tl.int64)
        else:
            pos = p.to(tl.int64) - mp.to(tl.int64)
        row = pos % rows_per_req
        row = tl.where(row < 0, row + rows_per_req, row)  # floor mod, as torch
        tl.store(out_ptr + offs, sink_rows + req * rows_per_req + row, mask=mask)

    _K["commit"] = _h3_commit_kernel
    _K["bloc"] = _h3_bloc_kernel
    _K["np2"] = triton.next_power_of_2
    _K["cdiv"] = triton.cdiv
    return _K


def _cacc_around(orig, candidates, accept_len, bonus_tokens):
    import torch

    if (
        candidates.dim() != 2
        or accept_len.dim() != 1
        or bonus_tokens.dim() != 1
        or candidates.shape[1] < 2
        or not candidates.is_cuda
        or candidates.dtype not in (torch.int32, torch.int64)
        or bonus_tokens.dtype != torch.int64
    ):
        return orig(candidates, accept_len, bonus_tokens)
    bs, k = candidates.shape
    out = torch.empty((bs, k), dtype=torch.int64, device=candidates.device)
    clen = torch.empty((bs,), dtype=torch.int32, device=candidates.device)
    if bs:
        K = _kernels()
        K["commit"][(bs,)](
            candidates,
            accept_len,
            bonus_tokens,
            out,
            clen,
            candidates.stride(0),
            candidates.stride(1),
            accept_len.stride(0),
            bonus_tokens.stride(0),
            K=k,
            KP=K["np2"](k),
            num_warps=1,
        )
    return out, clen


def _bloc_around(orig, self, req_pool_indices, positions, block_size):
    import torch

    if (
        not self.paged
        or self.dcp_size != 1
        or req_pool_indices.dim() != 1
        or positions.dim() != 1
        or positions.dtype not in (torch.int32, torch.int64)
        or int(req_pool_indices.numel()) * int(block_size) != int(positions.numel())
    ):
        return orig(self, req_pool_indices, positions, block_size)
    n = int(positions.numel())
    out = torch.empty(n, dtype=torch.int64, device=positions.device)
    if n:
        K = _kernels()
        blk = min(1024, K["np2"](n))
        K["bloc"][(K["cdiv"](n, blk),)](
            req_pool_indices,
            positions,
            self.min_pos,
            out,
            n,
            req_pool_indices.stride(0),
            positions.stride(0),
            int(block_size),
            int(self.rows_per_req),
            int(self.sink_rows),
            POS32=positions.dtype == torch.int32,
            BLOCK=blk,
            num_warps=1 if blk <= 128 else 4,
        )
    return out


_COMMIT_TARGET = "sglang.srt.speculative.dflash_utils.block_accept_tokens"


def register():
    ignored = [
        k for k in ("H3_MESH", "H3_ENS") if os.environ.get(k, "0") not in ("", "0")
    ]
    if ignored:
        logger.warning(
            "host3 (megakernel copy): %s ignored here (SGLang-side levers, not part of this copy)",
            ignored,
        )
    if not (_CACC or _BLOC):
        logger.warning("host3 plugin loaded: inert (no H3_CACC / H3_BLOC switch)")
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    R, A = HookRegistry.register, HookType.AROUND
    if _CACC:
        R(_COMMIT_TARGET, _cacc_around, A)
    if _BLOC:
        R(
            "sglang.srt.speculative.dflash_draft_ring.DFlashDraftKVRing.block_locs",
            _bloc_around,
            A,
        )
    logger.warning("host3 plugin loaded: cacc=%s bloc=%s", _CACC, _BLOC)
