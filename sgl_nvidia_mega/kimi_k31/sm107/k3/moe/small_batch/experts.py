# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Small-batch routed experts: ``ClusterExpertsTP8`` (B1, one six-CTA cluster per
routing slot)."""

from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64
from cutlass.cute.arch import store_async_dsmem

from ...common.primitives import (
    acquire_tensormap_asm,
    alloc,
    bits_float,
    chunk_mma,
    copy_evict,
    fence_tmem,
    fp8_bits,
    launch,
    load_tma3,
    load_tmem,
    load_words,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    release_tmem,
    shared_address,
    smem_desc,
    store_bf16_pair,
    store_shared_words,
    thread,
    view,
    wait,
    wait_tmem,
)
from ..experts import hidden_exponent
from ..math import routed_situ as situ


@cute.jit
def quantize_mx8(packed, row):
    """(E8M0 scale, FP8 words) of eight FP32 values; four lanes share a 32-block."""
    values = cute.make_rmem_tensor(8, Float32)
    for k in cutlass.range_constexpr(8):
        values[k] = bits_float(packed[row, k])
    amax = Float32(0)
    for k in cutlass.range_constexpr(8):
        amax = max(amax, abs(values[k]))
    for k in (1, 2):
        amax = max(amax, cute.arch.shuffle_sync_bfly(amax, k))
    sb = mx_exponent(max(amax, Float32(1e-10)))
    rs = mx_rescale(sb)
    lo, hi = (pack_fp8([values[4 * h + k] * rs for k in range(4)]) for h in (0, 1))
    return sb, (lo, hi)


class _ClusterExperts:
    """Shared launch of the six-CTA-cluster expert kernels."""

    kernel: Any
    threads: int

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 96, self.threads, cluster=6, min_blocks_per_mp=1)


def _align_1024(value):
    return (value + 1023) // 1024 * 1024


class ClusterExpertsTP8(_ClusterExperts):
    """FP4 x MXFP8 FC1 -> SiTU -> MXFP8 -> FC2 of x FP32 [3584] and IDs int32 [16] into
    BF16 [16, 3584]. Weights stay in the loaded MoE weights' shuffled layout (three TMA
    maps, two scale arrays); mailbox mode consumes/re-arms IDs and the latent row via a
    grid ticket."""

    slots = 6
    slot_bytes = 32768
    off_sfa = slots * slot_bytes
    off_x = _align_1024(off_sfa + slots * 1024)
    off_xsf = _align_1024(off_x + 27 * 128 + 1024)
    off_h = _align_1024(off_xsf + 28 * 128 + 384)
    off_hsf = off_h + 3 * 1024
    off_hsc = off_hsf + 3 * 128 + 384
    off_partial = off_hsc + 32
    off_stage = off_partial + 1024
    off_amax = off_stage + 64
    off_bar = off_amax + 16
    off_tmem = off_bar + (2 * slots + 8 + 3) * 8
    smem_bytes = off_tmem + 16
    threads = 256

    @cute.jit
    def issue(self, sm, maps, scales, index, row, chunk, offset, n, full, empty, count):
        slot = n % 6
        phase = (n // 6) % 2
        if n >= 6:
            wait(empty.iterator + slot, phase ^ 1)
        cute.arch.mbarrier_arrive_and_expect_tx(full.iterator + slot, count * 8704)
        dst, desc = sm.iterator + slot * 32768, maps.iterator + index * 128
        load_tma3(dst, desc, full.iterator + slot, row, chunk)
        dst, src = sm.iterator + self.off_sfa + slot * 1024, scales.iterator + offset
        copy_evict(dst, src, size=count * 512, barrier=full.iterator + slot)

    @cute.kernel
    def kernel(self, args):
        x, ids, maps, s13, s2, output, counter, *situ_args = args
        tid, warp, lane, cta = thread()
        rank, j = cta % 6, cta // 6
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem_bytes, 1024)
        full = view(sm.iterator, self.off_bar, Uint64, 6)
        empty = view(sm.iterator, self.off_bar + 48, Uint64, 6)
        accb = view(sm.iterator, self.off_bar + 96, Uint64, 8)
        xbar, hbar = accb.iterator + 8, accb.iterator + 9
        hsc = view(sm.iterator, self.off_hsc, Uint32, 6)
        tmem_base = view(sm.iterator, self.off_tmem, Uint32, 1)
        t2lo, t2hi = 28 * rank // 6, 28 * (rank + 1) // 6
        if tid == 0:
            for s in cutlass.range_constexpr(6):
                cute.arch.mbarrier_init(full.iterator + s, 1)
                cute.arch.mbarrier_init(empty.iterator + s, 1)
            for a in cutlass.range_constexpr(8):
                cute.arch.mbarrier_init(accb.iterator + a, 1)
            cute.arch.mbarrier_init(xbar, 6)
            cute.arch.mbarrier_init(hbar, 1)
            cute.arch.mbarrier_arrive_and_expect_tx(hbar, 6 * 68)
            cute.arch.mbarrier_init_fence()
            for i in cutlass.range_constexpr(3):
                acquire_tensormap_asm(maps.iterator + i * 128)
        if warp == 1:
            cute.arch.alloc_tmem(256, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
            fence_tmem(before=True)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive_relaxed()
        fence_tmem()
        tmem = tmem_base[0]
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if warp == 0:
            if lane == 0:
                expert = ids[j]
                for n in range(14):
                    row, chunk = expert * 768 + rank * 128, 2 * n
                    offset = Int64(expert) * 86016 + rank * 14336 + n * 1024
                    self.issue(sm, maps, s13, 0, row, chunk, offset, n, full, empty, 2)
                n = Int32(14)
                for tile in range(t2lo, t2hi):
                    offset = Int64(expert) * 43008 + tile * 1536
                    row = expert * 3584 + tile * 128
                    self.issue(sm, maps, s2, 1, row, 0, offset, n, full, empty, 2)
                    n += 1
                    offset += 1024
                    self.issue(sm, maps, s2, 2, row, 2, offset, n, full, empty, 1)
                    n += 1
        elif warp == 1:
            adesc = smem_desc(sm.iterator, True)
            sfa = smem_desc(sm.iterator + self.off_sfa, False)
            xdesc = smem_desc(sm.iterator + self.off_x, True)
            xsf = smem_desc(sm.iterator + self.off_xsf, False)
            hdesc = smem_desc(sm.iterator + self.off_h, True)
            hsf = smem_desc(sm.iterator + self.off_hsf, False)
            wait_tmem(xbar)
            for n in range(14):
                slot = n % 6
                wait_tmem(full.iterator + slot, (n // 6) % 2)
                for half in cutlass.range_constexpr(2):
                    kc = 2 * n + half
                    empty_address = acc_address = Uint32(0)
                    if cutlass.const_expr(half == 1):
                        empty_address = shared_address(empty.iterator + slot)
                        if n == 13:
                            acc_address = shared_address(accb.iterator)
                    a = (adesc + slot * 2048 + half * 1024, xdesc + kc * 8)
                    sf = (tmem + 64 + 8 * slot + 4 * half, sfa + slot * 64 + half * 32)
                    sfx = (tmem + 128 + 4 * kc, xsf + kc * 8, 1, Int32(kc != 0))
                    chunk_mma(tmem, *a, *sf, *sfx, empty_address, acc_address)
                cute.arch.sync_warp()
            wait(hbar)
            if lane < 3:
                word = (hsc[2 * lane] & 0xFFFF) | (hsc[2 * lane + 1] << 16)
                dst = sm.iterator + self.off_hsf + lane * 128
                store_shared_words(dst, (word,) * 4)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            n = Int32(14)
            for tile in range(t2lo, t2hi):
                a = 2 + tile - t2lo
                for stage in cutlass.range_constexpr(2):
                    slot = n % 6
                    wait_tmem(full.iterator + slot, (n // 6) % 2)
                    for half in cutlass.range_constexpr(2 if stage == 0 else 1):
                        kh: cutlass.Constexpr = 2 * stage + half
                        empty_address = acc_address = Uint32(0)
                        if cutlass.const_expr(half == (1 if stage == 0 else 0)):
                            empty_address = shared_address(empty.iterator + slot)
                        if cutlass.const_expr(kh == 2):
                            acc_address = shared_address(accb.iterator + a)
                        ops: tuple = (tmem + 8 * a, adesc + slot * 2048 + half * 1024)
                        ops += (hdesc + kh * 64, tmem + 64 + 8 * slot + 4 * half)
                        ops += (sfa + slot * 64 + half * 32, tmem + 240 + 4 * kh)
                        ops += (hsf + kh * 8, Int32(tile == t2lo), int(kh != 0))
                        chunk_mma(*ops, empty_address, acc_address)
                    cute.arch.sync_warp()
                    n += 1
        else:
            xtid = tid - 64
            packed = cute.make_rmem_tensor((3, 8), Uint32)
            for i in cutlass.range_constexpr(3):
                if 32 * (warp - 2) + 192 * i < 448:
                    words = load_words(
                        x.iterator + 8 * (xtid + 192 * i), count=4, mutable=True
                    )
                    for k in cutlass.range_constexpr(4):
                        packed[i, k] = words[k]
                    high = load_words(
                        x.iterator + 8 * (xtid + 192 * i) + 4, count=4, mutable=True
                    )
                    for k in cutlass.range_constexpr(4):
                        packed[i, k + 4] = high[k]
            for i in cutlass.range_constexpr(3):
                f = xtid + 192 * i
                if 32 * (warp - 2) + 192 * i < 448:
                    sb, words = quantize_mx8(packed, i)
                    kc, chunk = f // 16, (f % 16) // 2
                    offset = self.off_x + kc * 128 + (chunk ^ kc % 8) * 16 + f % 2 * 8
                    store_shared_words(sm.iterator + offset, words)
                    kb = f // 4
                    if f % 4 == 0:
                        sm[self.off_xsf + (kb // 4) * 128 + kb % 4] = Uint8(sb)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            if lane == 0:
                cute.arch.mbarrier_arrive(xbar)
            if warp >= 4:
                ew = warp % 4
                address = tmem + (Uint32(32 * ew) << 16)
                up = (lane & 8) == 0
                local = 2 * (lane % 8) + lane // 16
                cute.arch.cluster_wait()
                wait_tmem(accb.iterator)
                value = load_tmem(address)
                other = cute.arch.shuffle_sync_bfly(value, 8)
                hidden = situ(other, value, *situ_args) if up else Float32(0)
                amax = abs(hidden)
                for off in cutlass.range_constexpr(5):
                    amax = max(amax, cute.arch.shuffle_sync_bfly(amax, 1 << off))
                maxima = view(sm.iterator, self.off_amax, Float32, 4)
                if lane == 0:
                    maxima[ew] = amax
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                sb = hidden_exponent(max(amax, maxima[ew ^ 1]))
                if up:
                    byte = fp8_bits(hidden * mx_rescale(sb))
                    sm[self.off_stage + ew * 16 + local] = byte
                cute.arch.sync_warp()
                if lane == 0:
                    src = sm.iterator + self.off_stage + ew * 16
                    words = load_words(src, count=4, shared=True)
                    kc = 4 * rank + ew
                    offset = self.off_h + (kc // 8) * 1024 + (kc % 8) * 16
                    sw = Uint32(hidden_exponent(max(maxima[0], maxima[1])))
                    sw |= Uint32(hidden_exponent(max(maxima[2], maxima[3]))) << 8
                    for peer in range(6):
                        dst = sm.iterator + cute.assume(offset, divby=16)
                        store_async_dsmem(dst, words, hbar, peer)
                        if ew == 0:
                            store_async_dsmem(hsc.iterator + rank, sw, hbar, peer)
                for tile in range(t2lo, t2hi):
                    a = 2 + tile - t2lo
                    wait_tmem(accb.iterator + a)
                    value = load_tmem(address + 8 * a)
                    other = cute.arch.shuffle_sync_down(value, 8)
                    if up:
                        column = tile * 128 + 32 * ew + 4 * (lane % 8) + lane // 8
                        dst = output.iterator + j * 3584 + column
                        store_bf16_pair(dst, value, other)
        release_tmem(tmem, 256, warp, 1)
