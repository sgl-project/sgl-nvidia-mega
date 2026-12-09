"""HOST-3 (SGLang 1119 / 6b374a55 plugin, megakernel copy for SGLang 1207 11249fb587ad): the per-rank B1 decode-loop
levers of the TEP16 DFLASH round. Q1 only: every lever produces the same values on the same rank.

H3_CACC=1  the committed block (drafted tokens shifted left, bonus scattered at accept_len, commit lens = accept_len +
  1; ~8 eager torch ops) as one Triton launch. Integer copies: bit-exact. Mode h3cacc=0|1.
  1119 hooked dflash_worker_v2._commit_accept. 1207 removed it: DFlashWorkerV2._accept_block commits with the Triton
  dflash_commit_block (kernels/ops/speculative/dflash.py l.237, one launch, the same integer arithmetic plus
  new_seq_lens) whenever _use_triton_accept_bonus (CUDA / HIP / XPU, dflash_worker_v2.py l.836-838, l.3083-3095), so
  on the GPU this lever is the stock path; the eager body moved verbatim to dflash_utils.block_accept_tokens (l.1331,
  same signature and ops as 1119's _commit_accept l.287-294), which _accept_block calls otherwise (l.3097). The hook
  is on that function (HookRegistry also rebinds dflash_worker_v2's and dfly_worker_v2's ``from`` imports of it).
H3_BLOC=1  DFlashDraftKVRing.block_locs on a paged ring (index min_pos, subtract, ring-locs kernel, add sink: ~5 ops)
  as one Triton launch with the same integer arithmetic. Bit-exact. Mode h3bloc=0|1. (block_locs and
  dflash_ring_block_locs are unchanged 1119 -> 1207.)
H3_CHECK=N (with mode token h3chk=1): every N-th CACC / BLOC call also runs the stock function and compares
  (torch.equal, a sync; skipped during graph capture); "host3 check" lines log totals and any mismatch.
Mode tokens are read from H3_MODE_FILE (or HOST1_MODE_FILE).

Not in this copy (they are SGLang-side levers, not megakernel code): H3_MESH (HierTagExchange leader TCP full mesh,
scheduler control plane) and H3_ENS (DFlashDraftInputV2._ensure_prepare_length_buffers early return). Setting them
here only logs that this copy ignores them.
"""
from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger("host3_plugin")

_CACC = os.environ.get("H3_CACC", "0") not in ("", "0")
_BLOC = os.environ.get("H3_BLOC", "0") not in ("", "0")
_CHECK = int(os.environ.get("H3_CHECK", "0"))
_MODE_FILE = os.environ.get("H3_MODE_FILE") or os.environ.get("HOST1_MODE_FILE")


class _St:
    mode = None
    mode_t = 0.0
    on = {"h3cacc": True, "h3bloc": True, "h3chk": False}  # per-rank mode tokens
    n = {"cacc": 0, "bloc": 0, "chk": 0, "chk_bad": 0}
    rank = None


def _rank():
    if _St.rank is None:
        try:
            from sglang.srt.runtime_context import get_parallel
            _St.rank = int(get_parallel().tp_rank)
        except Exception:
            return -1
    return _St.rank


def _poll_mode():
    if not _MODE_FILE:
        return
    now = time.monotonic()
    if now - _St.mode_t < 2.0:
        return
    _St.mode_t = now
    try:
        line = open(_MODE_FILE).readline().strip()
    except OSError:
        return
    if not line or line == _St.mode:
        return
    _St.mode = line
    for tok in line.split():
        k, _, v = tok.partition("=")
        if k in _St.on:
            _St.on[k] = v not in ("", "0")


# ------------------------------------------------------------------------------------------------ per-rank levers
_K = {}


def _kernels():
    if _K:
        return _K
    import triton
    import triton.language as tl

    @triton.jit
    def _h3_commit_kernel(cand_ptr, acc_ptr, bonus_ptr, out_ptr, clen_ptr, cand_s0, cand_s1, acc_s0, bonus_s0,
                          K: tl.constexpr, KP: tl.constexpr):
        b = tl.program_id(0)
        j = tl.arange(0, KP)
        acc = tl.load(acc_ptr + b * acc_s0).to(tl.int64)
        bonus = tl.load(bonus_ptr + b * bonus_s0).to(tl.int64)
        c = tl.load(cand_ptr + b * cand_s0 + (j + 1) * cand_s1, mask=j < K - 1, other=0).to(tl.int64)
        tl.store(out_ptr + b * K + j, tl.where(j.to(tl.int64) == acc, bonus, c), mask=j < K)
        tl.store(clen_ptr + b, (acc.to(tl.int32) + 1))

    @triton.jit
    def _h3_bloc_kernel(rpi_ptr, pos_ptr, minpos_ptr, out_ptr, num_tokens, rpi_s0, pos_s0, block_size, rows_per_req,
                        sink_rows, POS32: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < num_tokens
        req = tl.load(rpi_ptr + (offs // block_size) * rpi_s0, mask=mask, other=0).to(tl.int64)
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


def _check(name, got, ref_fn):
    import torch
    if not (_CHECK and _St.on["h3chk"]) or _St.n[name] % _CHECK or torch.cuda.is_current_stream_capturing():
        return
    ref = ref_fn()
    got_t = got if isinstance(got, tuple) else (got,)
    ref_t = ref if isinstance(ref, tuple) else (ref,)
    ok = len(got_t) == len(ref_t) and all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(got_t, ref_t))
    _St.n["chk"] += 1
    if not ok:
        _St.n["chk_bad"] += 1
        logger.warning("host3 check MISMATCH %s (tp rank %s): got %s ref %s", name, _rank(), got_t, ref_t)
    if _St.n["chk"] % 200 == 0 or not ok:
        logger.warning("host3 check (tp rank %s): %d checks, %d mismatches", _rank(), _St.n["chk"], _St.n["chk_bad"])


def _cacc_around(orig, candidates, accept_len, bonus_tokens):
    import torch
    _poll_mode()
    if (not _St.on["h3cacc"] or candidates.dim() != 2 or accept_len.dim() != 1 or bonus_tokens.dim() != 1
            or candidates.shape[1] < 2 or not candidates.is_cuda or candidates.dtype not in (torch.int32, torch.int64)
            or bonus_tokens.dtype != torch.int64):
        return orig(candidates, accept_len, bonus_tokens)
    bs, k = candidates.shape
    out = torch.empty((bs, k), dtype=torch.int64, device=candidates.device)
    clen = torch.empty((bs,), dtype=torch.int32, device=candidates.device)
    if bs:
        K = _kernels()
        K["commit"][(bs,)](candidates, accept_len, bonus_tokens, out, clen, candidates.stride(0), candidates.stride(1),
                           accept_len.stride(0), bonus_tokens.stride(0), K=k, KP=K["np2"](k), num_warps=1)
    _St.n["cacc"] += 1
    _check("cacc", (out, clen), lambda: orig(candidates, accept_len, bonus_tokens))
    return out, clen


def _bloc_around(orig, self, req_pool_indices, positions, block_size):
    import torch
    _poll_mode()
    if (not _St.on["h3bloc"] or not self.paged or self.dcp_size != 1 or req_pool_indices.dim() != 1
            or positions.dim() != 1 or positions.dtype not in (torch.int32, torch.int64)
            or int(req_pool_indices.numel()) * int(block_size) != int(positions.numel())):
        return orig(self, req_pool_indices, positions, block_size)
    n = int(positions.numel())
    out = torch.empty(n, dtype=torch.int64, device=positions.device)
    if n:
        K = _kernels()
        blk = min(1024, K["np2"](n))
        K["bloc"][(K["cdiv"](n, blk),)](req_pool_indices, positions, self.min_pos, out, n, req_pool_indices.stride(0),
                                       positions.stride(0), int(block_size), int(self.rows_per_req),
                                       int(self.sink_rows), POS32=positions.dtype == torch.int32, BLOCK=blk,
                                       num_warps=1 if blk <= 128 else 4)
    _St.n["bloc"] += 1
    _check("bloc", out, lambda: orig(self, req_pool_indices, positions, block_size))
    return out


_COMMIT_TARGET = "sglang.srt.speculative.dflash_utils.block_accept_tokens"


def register():
    ignored = [k for k in ("H3_MESH", "H3_ENS") if os.environ.get(k, "0") not in ("", "0")]
    if ignored:
        logger.warning("host3 (megakernel copy): %s ignored here (SGLang-side levers, not part of this copy)", ignored)
    if not (_CACC or _BLOC):
        logger.warning("host3 plugin loaded: inert (no H3_CACC / H3_BLOC switch)")
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    R, A = HookRegistry.register, HookType.AROUND
    if _CACC:
        R(_COMMIT_TARGET, _cacc_around, A)
    if _BLOC:
        R("sglang.srt.speculative.dflash_draft_ring.DFlashDraftKVRing.block_locs", _bloc_around, A)
    logger.warning("host3 plugin loaded: cacc=%s bloc=%s mode_file=%s", _CACC, _BLOC, _MODE_FILE)
