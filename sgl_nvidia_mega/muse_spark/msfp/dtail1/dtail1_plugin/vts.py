# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""vtail-s (MINTAIL-3): vocab-parallel DFLASH verify tail for SMALL M (M < flashinfer's FilteredTopK row threshold,
49 rows at V 202048, i.e. B1-6 at block 8), plus a sparse rejection sampler over the merged top-k support.

Stock tail per verify step at small M, every TP rank (sglang 6b374a55, flashinfer 0.7.4):
  all-gather fp32 shards [W, M, S] -> gathered softcap -> [M, V] -> radix_topk(64) (RadixTopKMultiCTA, deterministic)
  -> /T, softmax(64) -> zeros [M, V] + scatter -> dense q [bs, 7, V] scatter -> 2 x torch.rand -> chain sampler (split
  over 4096-column tiles) -> bonus gather -> q unscatter.
Here: local softcap + top-64 + argmax partials (vtail v0.3 kernels, different pad offset), 4 KB/rank exchange, an exact
merge under the multi-CTA order, then the stock /T + softmax on [M, 64] (bitwise p), the same two torch.rand draws, and
one sparse chain kernel.

Why the merge is exact (Q1) for M < FilteredTopK rows (fp32, deterministic, sorted):
  RadixTopKMultiCTA splits a row into ctas = ceil(V / capacity) contiguous chunks of C = round_up(ceil(V / ctas), 4)
  columns (C = 50512 = V / 4 on GB300, probe0 + topk.cuh GetRadixTopKLaunchConfig). Its deterministic collect emits,
  per CTA in CTA order, the elements above the pivot and then the first eq_needed pivot ties, each in thread-major order
  inside the CTA (thread t holds chunk columns t, t + 1024, ...), and StableSortTopKByValue then stable-sorts by
  ordered key. So the output is the top-k under the total order
      B = (ordered key desc, cta = g // C, t = (g % C) % 1024, j = (g % C) // 1024)  ascending,
  emitted in that order. With C % S == 0 every shard lies inside one chunk; left-padding the shard by
  off_r = ((r * S) % C) % 1024 makes the local FilteredTopK order A (i % 1024, i // 1024) equal B restricted to the
  shard, so each local top-64 holds every element of the global top-64 that lies in that shard (a prefix of the shard's
  elements under B). The global top-k under B is therefore the top-k under B of the union of the local top-64s.

Sparse sampler (accept decisions Q1; bonus Q2):
  p(tok) and q(tok) are the exact dense values (p from the stock softmax on the merged top-k; q = the selector's q rows,
  0 off its 16 ids), coins are the stock coins, so accept_len is bit-identical. The final (bonus) draw uses the same
  residual max(p - q, 0) (or p when all drafts are accepted) on the 64-id support, but sums it in a different order
  than the stock 4096-tile sums (and scans the CDF over the sorted support, not over V): the bonus differs only when
  the final coin lands within a few ulps of a CDF boundary (Q2).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# vtail v0.3 kernels (AGGDEC-4), vendored so this plugin does not need the aggdec4 plugin on the path
from ._vtail_v03 import (  # noqa: F401
    BLOCK,
    K_LOCAL,
    _ord_key,
    _pack_kernel,
    _sc_pad_argmax_kernel,
)


def multicta_chunk(V, ctas=4, vec=4):
    """flashinfer GetRadixTopKLaunchConfig chunk for fp32 rows of V columns at `ctas` CTAs per row."""
    return (-(-(-(-V // ctas)) // vec)) * vec


@triton.jit
def _merge_mcta_kernel(
    pay_ptr,
    M,
    C,
    out_v_ptr,
    out_i_ptr,
    out_am_ptr,
    W: tl.constexpr,
    K: tl.constexpr,
    KSEL: tl.constexpr,
    PAYW: tl.constexpr,
):
    """Global top-KSEL under order B (multi-CTA radix rule) from the W x K local candidates, in stock output order;
    plus the global sampling argmax (vtail v0.3 rule)."""
    row = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, W * K)
    w = (n // K).to(tl.int64)
    j = n % K
    pay = tl.load(pay_ptr + (w * M + row) * PAYW + j)
    bits = (pay >> 32) & 0xFFFFFFFF
    g = pay & 0xFFFFFFFF
    od = _ord_key(bits) - 2147483648
    cta = g // C
    wi = g - cta * C
    prio = (cta << 20) | ((wi & 1023) << 10) | (wi >> 10)
    key = od * 4294967296 + (4294967295 - prio)
    s = tl.sort(key, 0, descending=True)
    odb = s >> 32
    ordered = odb + 2147483648
    vb = tl.where(ordered >= 2147483648, ordered ^ 0x80000000, (~ordered) & 0xFFFFFFFF)
    v = vb.to(tl.int32).to(tl.float32, bitcast=True)
    pr = 4294967295 - (s & 0xFFFFFFFF)
    gb = (pr >> 20) * C + (pr & 1023) * 1024 + ((pr >> 10) & 1023)
    m = n < KSEL
    tl.store(out_v_ptr + row * KSEL + n, v, mask=m)
    tl.store(out_i_ptr + row * KSEL + n, gb, mask=m)
    a = tl.arange(0, W).to(tl.int64)
    ak = tl.load(pay_ptr + (a * M + row) * PAYW + K)
    best = tl.max(ak, axis=0)
    ab = (best >> 32) + 2147483648
    gbest = 4294967295 - (best & 0xFFFFFFFF)
    gbest = tl.where(ab == 0x007FFFFF, 0, gbest)
    tl.store(out_am_ptr + row, gbest)


@triton.jit
def _sparse_chain_kernel(
    cand_ptr,
    s_cb,
    s_cs,
    ridx_ptr,
    s_ib,
    s_is,
    cid_ptr,
    s_kb,
    s_ks,
    q_ptr,
    s_qb,
    s_qs,
    p_ptr,
    id_ptr,
    u_ptr,
    s_ub,
    uf_ptr,
    pred_ptr,
    aidx_ptr,
    s_ab,
    s_as,
    atn_ptr,
    bonus_ptr,
    V,
    NS: tl.constexpr,
    KSEL: tl.constexpr,
    KQ: tl.constexpr,
):
    """speculative_sampling_classic_kernel (non-block) on sparse rows: target row r of request b = (id_ptr, p_ptr)
    [b * NS + r, KSEL]; draft row r = selector (cid, q) [b, r, KQ]."""
    b = tl.program_id(0).to(tl.int64)
    kk = tl.arange(0, KSEL)
    qq = tl.arange(0, KQ)
    root = tl.load(ridx_ptr + b * s_ib)
    tl.store(aidx_ptr + b * s_ab, root)
    last = root
    num_accept = 0
    cur = 0
    step = 1
    cont = 1
    while (step < NS) and (cont == 1):
        tok = tl.load(cand_ptr + b * s_cb + step * s_cs).to(tl.int64)
        rp = b * NS + cur
        ids = tl.load(id_ptr + rp * KSEL + kk)
        ps = tl.load(p_ptr + rp * KSEL + kk)
        p = tl.sum(tl.where(ids == tok, ps, 0.0), axis=0)
        cids = tl.load(cid_ptr + b * s_kb + cur * s_ks + qq).to(tl.int64)
        qs = tl.load(q_ptr + b * s_qb + cur * s_qs + qq).to(tl.float32)
        q = tl.sum(tl.where(cids == tok, qs, 0.0), axis=0)
        coin = tl.load(u_ptr + b * s_ub + (step - 1))
        if (q > 0.0) & (q <= 1.0) & (coin * q < p):
            num_accept += 1
            cur = step
            tl.store(pred_ptr + last, tok)
            last = tl.load(ridx_ptr + b * s_ib + step * s_is)
            tl.store(aidx_ptr + b * s_ab + num_accept * s_as, last)
            step += 1
        else:
            cont = 0
    tl.store(atn_ptr + b, num_accept)
    rp = b * NS + cur
    ids = tl.load(id_ptr + rp * KSEL + kk)
    ps = tl.load(p_ptr + rp * KSEL + kk)
    if num_accept == NS - 1:
        val = ps
    else:
        cids = tl.load(cid_ptr + b * s_kb + cur * s_ks + qq).to(tl.int64)
        qs = tl.load(q_ptr + b * s_qb + cur * s_qs + qq).to(tl.float32)
        qv = tl.sum(tl.where(ids[:, None] == cids[None, :], qs[None, :], 0.0), axis=1)
        qv = tl.where((qv >= 0.0) & (qv <= 1.0), qv, 0.0)
        diff = 1.0 * ps - qv
        val = tl.where(diff > 0.0, diff, 0.0)
    norm = tl.sum(val, axis=0)
    target_u = tl.load(uf_ptr + b) * norm
    vbits = val.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    sk = tl.sort(ids * 4294967296 + vbits, 0)
    sid = sk >> 32
    sval = (sk & 0xFFFFFFFF).to(tl.int32).to(tl.float32, bitcast=True)
    cs = tl.cumsum(sval, 0)
    first = tl.min(tl.where(cs > target_u, kk, KSEL), axis=0)
    fin = tl.sum(tl.where(kk == first, sid, 0), axis=0)
    fin = tl.where(first < KSEL, fin, V - 1)
    tl.store(pred_ptr + last, fin)
    tl.store(bonus_ptr + b, fin)


class VtsBuffers:
    """Per-(device, rank) state for small-M rows: padded softcap buffer (row stride off + S, pad = -inf), argmax
    partials, payload, gathered payloads, merge outputs, sampler outputs."""

    def __init__(self, device, S, rank, world, max_rows, C):
        assert C % S == 0, (C, S)
        self.S, self.rank, self.world, self.max_rows, self.C = (
            S,
            rank,
            world,
            max_rows,
            C,
        )
        self.base = rank * S
        self.off = ((rank * S) % C) % 1024
        self.stride = self.off + S
        self.nb = triton.cdiv(S, BLOCK)
        self.buf = torch.empty(
            max_rows * self.stride, dtype=torch.float32, device=device
        )
        if self.off:
            self.buf.view(max_rows, self.stride)[:, : self.off].fill_(float("-inf"))
        self.pv = torch.empty(max_rows * self.nb, dtype=torch.float32, device=device)
        self.pi = torch.empty(max_rows * self.nb, dtype=torch.int32, device=device)
        self.payw = K_LOCAL + 1
        self.pay = torch.empty(max_rows * self.payw, dtype=torch.int64, device=device)
        self.gath = torch.empty(
            world * max_rows * self.payw, dtype=torch.int64, device=device
        )
        self.flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.nbp = triton.next_power_of_2(self.nb)
        self._views, self._outs = {}, {}

    def views(self, M):
        v = self._views.get(M)
        if v is None:
            v = (
                self.buf[: M * self.stride].view(M, self.stride),
                self.pv[: M * self.nb],
                self.pi[: M * self.nb],
                self.pay[: M * self.payw].view(M, self.payw),
                self.gath[: self.world * M * self.payw].view(self.world * M, self.payw),
            )
            self._views[M] = v
        return v

    def outs(self, M, ksel):
        o = self._outs.get((M, ksel))
        if o is None:
            dev = self.buf.device
            o = (
                torch.empty(M, ksel, dtype=torch.float32, device=dev),
                torch.empty(M, ksel, dtype=torch.int64, device=dev),
                torch.empty(M, dtype=torch.int64, device=dev),
            )
            self._outs[(M, ksel)] = o
        return o


def local_stage(logits, softcap, bufs: VtsBuffers, topk_fn):
    M, S = logits.shape
    assert S == bufs.S and M <= bufs.max_rows and logits.stride(1) == 1
    pad, pv, pi, pay, _ = bufs.views(M)
    _sc_pad_argmax_kernel[(bufs.nb, M)](
        logits,
        logits.stride(0),
        pad,
        bufs.stride,
        bufs.off,
        pv,
        pi,
        S,
        bufs.nb,
        float(softcap) if softcap else 1.0,
        BLOCK_SIZE=BLOCK,
        APPLY_SOFTCAP=bool(softcap),
    )
    tv, ti = topk_fn(pad, K_LOCAL)
    _pack_kernel[(M,)](
        tv,
        ti,
        pv,
        pi,
        pay,
        bufs.flag,
        bufs.off,
        bufs.base,
        bufs.nb,
        K=K_LOCAL,
        NBP=bufs.nbp,
        PAYW=bufs.payw,
        num_warps=2,
    )
    return pay


def merge_stage(gathered, M, world, ksel, C, out, num_warps=4):
    out_v, out_i, out_am = out
    _merge_mcta_kernel[(M,)](
        gathered,
        M,
        C,
        out_v,
        out_i,
        out_am,
        W=world,
        K=K_LOCAL,
        KSEL=ksel,
        PAYW=K_LOCAL + 1,
        num_warps=num_warps,
    )
    return out_v, out_i, out_am


def target_probs_sparse(vals, temps, top_ks, NS, V, max_top_k, uniform_top_k_value):
    """build_speculative_verify_target_probs (sglang 6b374a55) sparse top-k branch up to the softmax, on the merged
    top-k: the exact torch ops on the same [M, k] tensors, so the probabilities are the stock ones bit for bit."""
    import torch.nn.functional as F

    expanded_temperature = torch.repeat_interleave(temps, NS, dim=0)
    topk_logits = vals / expanded_temperature
    if uniform_top_k_value is None or int(uniform_top_k_value) != max_top_k:
        repeated_top_ks = torch.repeat_interleave(top_ks, NS, dim=0).to(
            dtype=torch.int64
        )
        repeated_top_ks.clamp_(min=1, max=V)
        ranks = torch.arange(max_top_k, device=vals.device, dtype=torch.int64)[None, :]
        valid = ranks < repeated_top_ks.unsqueeze(1)
        topk_logits = topk_logits.masked_fill(~valid, float("-inf"))
    return F.softmax(topk_logits, dim=-1)


def sparse_accept(candidates, cid, q, probs, ids, V, chain, bonus, gamma):
    """The two stock coin draws + the sparse chain kernel. chain = (retrieve_index, predicts, accept_index,
    accept_token_num) chain-verify buffer views for bs. Returns (accept_token_num view, bonus)."""
    bs, NS = candidates.shape
    ridx, pred, aidx, atn = chain
    dev = candidates.device
    u = torch.rand((bs, gamma), dtype=torch.float32, device=dev)
    uf = torch.rand((bs,), dtype=torch.float32, device=dev)
    _sparse_chain_kernel[(bs,)](
        candidates,
        candidates.stride(0),
        candidates.stride(1),
        ridx,
        ridx.stride(0),
        ridx.stride(1),
        cid,
        cid.stride(0),
        cid.stride(1),
        q,
        q.stride(0),
        q.stride(1),
        probs,
        ids,
        u,
        u.stride(0),
        uf,
        pred,
        aidx,
        aidx.stride(0),
        aidx.stride(1),
        atn,
        bonus,
        V,
        NS=NS,
        KSEL=probs.shape[1],
        KQ=cid.shape[-1],
        num_warps=1,
    )
    return atn, bonus
