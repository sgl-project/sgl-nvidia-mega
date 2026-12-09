"""[vendored copy of cluster/aggdec4/py/aggdec4_plugin/vtail.py, AGGDEC-4 v0.3, for mintail3_plugin] Vocab-parallel DFLASH verify tail (AGGDEC-4, agg_tp4_decode.md s6 / s12): kernels + the exact merge.

Stock (served) tail per verify step, every TP rank:
  all-gather fp32 vocab shards [W, M, S] -> gathered_softcap_logits -> [M, V] fp32
  -> radix_topk(64) (flashinfer FilteredTopK, deterministic) -> softmax(64) -> dense [M, V] probs -> sampling verify
  -> (synthetic acceptance) sampling_argmax of the forced row.
Here every rank keeps its shard:
  1. softcap the shard into a left-padded buffer [M, off_r + S] (pad = -inf, off_r = (r*S) % 1024) and write per-1024-col
     argmax partials (same softcap expression as the stock kernels);
  2. radix_topk(64) on the padded shard (the same flashinfer kernel as stock);
  3. pack (value bits, global col) + the local argmax into int64 [M, K+1], all-gather that (216 KB/rank at B52, not 84 MB);
  4. merge per row: the exact global top-k under stock FilteredTopK order + the exact global argmax.

Why it is bit-exact (Q1), for M >= min(64, max(16, V // 4096)) rows, where stock runs FilteredTopK too (fp32, deterministic):
  FilteredTopK (1024-thread CTA per row) selects every element whose ordered key is above the pivot plus the first
  `eq_needed` pivot-equal elements in thread-strided order, i.e. ascending (i % 1024, i // 1024) over the row index i,
  then outputs the selection sorted by (ordered key desc, index asc) with the values' exact bits.  That is the top-k
  under the total order A = (ordered desc, (i % 1024, i // 1024) asc).  With the left pad off_r, the local index of
  global column g is g - 1024 * floor(r*S / 1024): same (g % 1024), shifted (g // 1024), so the local FilteredTopK ranks
  the shard's elements under the same order A; the global top-k under A is the top-k under A of the union of the
  local top-ks.  Pads are -inf and softcapped logits are finite, so pads never enter a local top-k with S >= k.
  The argmax matches sglang's sampling argmax (strict `>` scan: NaN never wins, ties and +-0 take the lowest index,
  all -inf/NaN -> 0).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

K_LOCAL = 64
BLOCK = 1024  # softcap / argmax partial block (columns)
_I32MAX = 2147483647


@triton.jit
def _sc_pad_argmax_kernel(x_ptr, x_stride, out_ptr, out_stride, out_off, pv_ptr, pi_ptr, ncols, NB, softcapping_value,
                          BLOCK_SIZE: tl.constexpr, APPLY_SOFTCAP: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    pid = tl.program_id(0)
    cols = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = cols < ncols
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask).to(tl.float32)
    if APPLY_SOFTCAP:
        # identical to sglang softcap_inplace_logits_kernel / _gathered_softcap_logits_kernel
        x = x / softcapping_value
        x = libdevice.tanh(x)
        x = x * softcapping_value
    tl.store(out_ptr + row * out_stride + out_off + cols, x, mask=mask)
    xm = tl.where(mask & (x == x), x, -float("inf"))
    top = tl.max(xm, axis=0)
    idx = tl.min(tl.where(xm == top, cols.to(tl.int32), 2147483647), axis=0)
    tl.store(pv_ptr + row * NB + pid, top)
    tl.store(pi_ptr + row * NB + pid, idx)


@triton.jit
def _ord_key(bits):
    # bits: int64 holding a uint32 fp32 bit pattern -> uint32 ordered key (flashinfer / sglang to_ordered), as int64
    neg = (bits >> 31) & 1
    return tl.where(neg == 1, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


@triton.jit
def _pack_kernel(tv_ptr, ti_ptr, pv_ptr, pi_ptr, pay_ptr, flag_ptr, off, base, NB,
                 K: tl.constexpr, NBP: tl.constexpr, PAYW: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    j = tl.arange(0, K)
    v = tl.load(tv_ptr + row * K + j)
    li = tl.load(ti_ptr + row * K + j)
    g = li - off + base
    bits = v.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    tl.store(pay_ptr + row * PAYW + j, (bits << 32) | (g & 0xFFFFFFFF))
    bad = tl.sum((li < off).to(tl.int32), axis=0)
    b = tl.arange(0, NBP)
    bm = b < NB
    pv = tl.load(pv_ptr + row * NB + b, mask=bm, other=-float("inf"))
    pi = tl.load(pi_ptr + row * NB + b, mask=bm, other=2147483647)
    top = tl.max(pv, axis=0)
    ai = tl.min(tl.where(pv == top, pi, 2147483647), axis=0).to(tl.int64) + base
    tb = top.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    tb = tl.where((tb & 0x7FFFFFFF) == 0, 0, tb)  # -0 and +0 key as +0 (they tie under `>`)
    akey = (_ord_key(tb) - 2147483648) * 4294967296 + (4294967295 - ai)
    tl.store(pay_ptr + row * PAYW + K, akey)
    if bad > 0:
        tl.atomic_add(flag_ptr, bad)


@triton.jit
def _merge_kernel(pay_ptr, M, out_v_ptr, out_i_ptr, out_am_ptr,
                  W: tl.constexpr, K: tl.constexpr, KSEL: tl.constexpr, PAYW: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, W * K)
    w = (n // K).to(tl.int64)
    j = n % K
    pay = tl.load(pay_ptr + (w * M + row) * PAYW + j)
    bits = (pay >> 32) & 0xFFFFFFFF
    g = pay & 0xFFFFFFFF
    od = _ord_key(bits) - 2147483648  # signed so int64 order == (ordered, low) order
    prio = ((g & 1023) << 8) | (g >> 10)
    key_a = od * 4294967296 + (4294967295 - prio)
    key_b = od * 4294967296 + (4294967295 - g)
    # rank under order A (keys are unique: g is unique)
    rank_a = tl.sum((key_a[None, :] > key_a[:, None]).to(tl.int32), axis=1)
    sel = rank_a < KSEL
    kb = tl.where(sel, key_b, -9223372036854775807)
    rank_b = tl.sum((kb[None, :] > kb[:, None]).to(tl.int32), axis=1)
    v = bits.to(tl.int32).to(tl.float32, bitcast=True)
    tl.store(out_v_ptr + row * KSEL + rank_b, v, mask=sel)
    tl.store(out_i_ptr + row * KSEL + rank_b, g, mask=sel)
    a = tl.arange(0, W).to(tl.int64)
    ak = tl.load(pay_ptr + (a * M + row) * PAYW + K)
    best = tl.max(ak, axis=0)
    ordered = (best >> 32) + 2147483648
    gbest = 4294967295 - (best & 0xFFFFFFFF)
    gbest = tl.where(ordered == 0x007FFFFF, 0, gbest)  # every value -inf (or NaN): sampling argmax gives 0
    tl.store(out_am_ptr + row, gbest)


@triton.jit
def _merge_sort_kernel(pay_ptr, M, out_v_ptr, out_i_ptr, out_am_ptr,
                       W: tl.constexpr, K: tl.constexpr, KSEL: tl.constexpr, PAYW: tl.constexpr):
    """Same result as _merge_kernel with two bitonic sorts of the W*K keys instead of O((W*K)^2) rank counts."""
    row = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, W * K)
    w = (n // K).to(tl.int64)
    j = n % K
    pay = tl.load(pay_ptr + (w * M + row) * PAYW + j)
    bits = (pay >> 32) & 0xFFFFFFFF
    g = pay & 0xFFFFFFFF
    od = _ord_key(bits) - 2147483648
    prio = ((g & 1023) << 8) | (g >> 10)
    key_a = od * 4294967296 + (4294967295 - prio)
    sa = tl.sort(key_a, 0, descending=True)
    thr = tl.max(tl.where(n == KSEL - 1, sa, -9223372036854775807), axis=0)
    kb = tl.where(key_a >= thr, od * 4294967296 + (4294967295 - g), -9223372036854775807)
    sb = tl.sort(kb, 0, descending=True)
    odb = sb >> 32  # arithmetic: the signed high word
    gb = 4294967295 - (sb & 0xFFFFFFFF)
    ordered = odb + 2147483648
    vb = tl.where(ordered >= 2147483648, ordered ^ 0x80000000, (~ordered) & 0xFFFFFFFF)
    v = vb.to(tl.int32).to(tl.float32, bitcast=True)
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


class VTailBuffers:
    """Persistent per-(device, rank) state: the padded softcap buffer (row stride off + S; the pad columns are -inf
    for every row up to max_rows, so any M <= max_rows views the same storage), partials, payloads, outputs."""

    def __init__(self, device, S, rank, world, max_rows):
        self.S, self.rank, self.world, self.max_rows = S, rank, world, max_rows
        self.off = (rank * S) % 1024
        self.base = rank * S
        self.stride = self.off + S
        self.nb = triton.cdiv(S, BLOCK)
        self.buf = torch.empty(max_rows * self.stride, dtype=torch.float32, device=device)
        if self.off:
            self.buf.view(max_rows, self.stride)[:, : self.off].fill_(float("-inf"))
        self.pv = torch.empty(max_rows * self.nb, dtype=torch.float32, device=device)
        self.pi = torch.empty(max_rows * self.nb, dtype=torch.int32, device=device)
        self.payw = K_LOCAL + 1
        self.pay = torch.empty(max_rows * self.payw, dtype=torch.int64, device=device)
        self.gath = torch.empty(world * max_rows * self.payw, dtype=torch.int64, device=device)
        self.flag = torch.zeros(1, dtype=torch.int32, device=device)
        self.nbp = triton.next_power_of_2(self.nb)
        self._views = {}
        self._outs = {}

    def padded(self, M):
        return self.buf[: M * self.stride].view(M, self.stride)

    def views(self, M):
        """(pad, pv, pi, pay, gath) for M rows, cached (host cost: the step tail is eager)."""
        v = self._views.get(M)
        if v is None:
            v = (self.padded(M), self.pv[: M * self.nb], self.pi[: M * self.nb],
                 self.pay[: M * self.payw].view(M, self.payw),
                 self.gath[: self.world * M * self.payw].view(self.world * M, self.payw))
            self._views[M] = v
        return v

    def outs(self, M, ksel):
        """Persistent merge outputs per (M, ksel): consumed within the step, stream-ordered before the next one."""
        o = self._outs.get((M, ksel))
        if o is None:
            dev = self.buf.device
            o = (torch.empty(M, ksel, dtype=torch.float32, device=dev), torch.empty(M, ksel, dtype=torch.int64, device=dev),
                 torch.empty(M, dtype=torch.int64, device=dev))
            self._outs[(M, ksel)] = o
        return o


def local_stage(logits, softcap, bufs: VTailBuffers, topk_fn):
    """Steps 1-3 on this rank's fp32 shard [M, S]: returns the payload [M, K+1] int64 (a view of bufs.pay)."""
    M, S = logits.shape
    assert S == bufs.S and M <= bufs.max_rows and logits.stride(1) == 1
    pad, pv, pi, pay, _ = bufs.views(M)
    _sc_pad_argmax_kernel[(bufs.nb, M)](
        logits, logits.stride(0), pad, bufs.stride, bufs.off, pv, pi, S, bufs.nb,
        float(softcap) if softcap else 1.0, BLOCK_SIZE=BLOCK, APPLY_SOFTCAP=bool(softcap))
    tv, ti = topk_fn(pad, K_LOCAL)
    assert ti.dtype == torch.int64 and tv.is_contiguous() and ti.is_contiguous()
    _pack_kernel[(M,)](tv, ti, pv, pi, pay, bufs.flag, bufs.off, bufs.base, bufs.nb,
                       K=K_LOCAL, NBP=bufs.nbp, PAYW=bufs.payw, num_warps=2)
    return pay


def merge_stage(gathered, M, world, ksel, device, impl="sort", num_warps=4, out=None):
    """Step 4: gathered = rank-major [world * M, K+1] int64 -> (vals fp32 [M, ksel], ids int64 [M, ksel] in stock
    radix_topk output order, argmax int64 [M])."""
    if out is None:
        out = (torch.empty(M, ksel, dtype=torch.float32, device=device),
               torch.empty(M, ksel, dtype=torch.int64, device=device),
               torch.empty(M, dtype=torch.int64, device=device))
    out_v, out_i, out_am = out
    kern = _merge_sort_kernel if impl == "sort" else _merge_kernel
    kern[(M,)](gathered, M, out_v, out_i, out_am, W=world, K=K_LOCAL, KSEL=ksel, PAYW=K_LOCAL + 1,
               num_warps=num_warps if impl == "sort" else 8)
    return out_v, out_i, out_am


def filtered_topk_min_rows(V):
    """flashinfer ShouldUseFilteredTopK, fp32 + deterministic, max_len > 16384 (FLASHINFER_TOPK_ALGO unset)."""
    if V <= 16384:
        return 1
    return min(64, max(16, V // 4096))
