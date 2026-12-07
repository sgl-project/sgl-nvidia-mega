// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SM103 pure-BF16 low-M LM head (1-8 rows) with optional epilogue-rstd fused RMSNorm,
// headroom-preserving tail-split SM load balancing, and early PDL release for the
// dependent Markov chain kernel.
//
// Exploits ((rstd_r * x_r) * norm_w) @ W^T == rstd_r * ((x_r * norm_w) @ W^T):
// B-loader warps stream x_in * norm_w in BF16 while accumulating FP32 sum-of-squares,
// and the epilogue scales FP32 accumulators by rstd[r] before BF16 rounding.

#include <cuda/std/cstdint>
#include <cuda_bf16.h>

using cuda::std::int32_t;
using cuda::std::int64_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::uint8_t;

#ifndef LH_K
#define LH_K 5120
#endif
#ifndef LH_A_WARPS
#define LH_A_WARPS 2
#endif
#ifndef LH_B_WARPS
#define LH_B_WARPS 2
#endif
#ifndef LH_FUSE_NORM
#define LH_FUSE_NORM 1
#endif
#ifndef LH_FULL_TILES
#define LH_FULL_TILES 456
#endif
#ifndef LH_TAIL_TILES
#define LH_TAIL_TILES 49
#endif
#ifndef LH_TAIL_SPLITS
#define LH_TAIL_SPLITS 2
#endif
#ifndef LH_MIN_CTA
#define LH_MIN_CTA 4
#endif
#ifndef LH_PDL_LEAD
#define LH_PDL_LEAD 2
#endif

namespace {

constexpr int32_t kK = LH_K;
constexpr int32_t kOutTile = 32;
constexpr int32_t kMTiles = kOutTile / 16;
constexpr int32_t kTokTile = 8;
constexpr int32_t kKTile = 256;
constexpr int32_t kKTiles = kK / kKTile;
constexpr int32_t kStages = 2;
constexpr int32_t kAWarps = LH_A_WARPS;
constexpr int32_t kBWarps = LH_B_WARPS;
constexpr int32_t kCWarps = 4;
constexpr int32_t kAThreads = kAWarps * 32;
constexpr int32_t kBThreads = kBWarps * 32;
constexpr int32_t kLoadThreads = (kAWarps + kBWarps) * 32;
constexpr int32_t kBlockThreads = (kAWarps + kBWarps + kCWarps) * 32;
constexpr int32_t kKPhases = kKTile / (kCWarps * 16);

constexpr int32_t kStageAElems = kOutTile * kKTile;
constexpr int32_t kStageBElems = kTokTile * kKTile;
constexpr int32_t kMailboxStride = (kOutTile * kTokTile / 32) * 34;

constexpr int32_t kFullTiles = LH_FULL_TILES;
constexpr int32_t kTailTiles = LH_TAIL_TILES;
constexpr int32_t kTailSplits = LH_TAIL_SPLITS;
constexpr int32_t kPdlLead = LH_PDL_LEAD;
constexpr int32_t kSplitSlotFloats = kOutTile * kTokTile + kTokTile;

__device__ __forceinline__ uint32_t smem_u32(void const* const p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint32_t const bar, uint32_t const cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(cnt) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t const bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t const bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t const bar, uint32_t const phase) {
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_wait_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_wait_%=;\n"
        "}\n" :: "r"(bar), "r"(phase) : "memory");
}

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async_cg_16_evict(
    uint32_t const dst, uint64_t const src_addr, uint64_t const policy) {
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(src_addr), "l"(policy) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(uint32_t const dst, void const* const src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t const addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16(
    float (&d)[4], uint32_t const (&a)[4], uint32_t const b0, uint32_t const b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float2 unpack_bf16x2(uint32_t const u) {
    __nv_bfloat162 h;
    *reinterpret_cast<uint32_t*>(&h) = u;
    return __bfloat1622float2(h);
}

__device__ __forceinline__ uint32_t hmul_bf16x2(uint32_t const a, uint32_t const b) {
    __nv_bfloat162 ha;
    __nv_bfloat162 hb;
    *reinterpret_cast<uint32_t*>(&ha) = a;
    *reinterpret_cast<uint32_t*>(&hb) = b;
    __nv_bfloat162 const hc = __hmul2(ha, hb);
    uint32_t r;
    asm("mov.b32 %0, %1;" : "=r"(r) : "r"(*reinterpret_cast<uint32_t const*>(&hc)));
    return r;
}

__device__ __forceinline__ int32_t partial_offset(int32_t const feat, int32_t const tok) {
    return (feat & 3) * 8 + (feat >> 2) * 34 + tok;
}

template <bool kWithPolicy, int32_t kStage>
__device__ __forceinline__ void issue_weight_tile(
    uint32_t const base_sA,
    __nv_bfloat16 const* const w_tile_base,
    int32_t const tid,
    int32_t const k_tile,
    uint64_t const policy) {
    constexpr int32_t kCopies = (kOutTile * kKTile) / (8 * kAThreads);
    constexpr uint32_t kStageByteOff = static_cast<uint32_t>(kStage * kStageAElems * 2);
#pragma unroll
    for (int32_t ci = 0; ci < kCopies; ++ci) {
        int32_t const linear = tid * 8 + ci * (kAThreads * 8);
        int32_t const row = linear / kKTile;
        int32_t const col = linear % kKTile;
        uint32_t const dst =
            base_sA + kStageByteOff
            + static_cast<uint32_t>((row * kKTile + (col ^ ((row & 7) * 8))) * 2);
        __nv_bfloat16 const* const src =
            w_tile_base + k_tile * kKTile + static_cast<int64_t>(row) * kK + col;
        if constexpr (kWithPolicy) {
            cp_async_cg_16_evict(dst, reinterpret_cast<uint64_t>(src), policy);
        } else {
            cp_async_cg_16(dst, src);
        }
    }
}

struct alignas(128) SmemLayout {
    union {
        __nv_bfloat16 sA[kStages * kStageAElems];
        float partials[kCWarps * kMailboxStride];
    };
    __nv_bfloat16 sB[kStages * kStageBElems];
    uint64_t bar_full[kStages];
    uint64_t bar_empty[kStages];
    uint64_t bar_rstd;
    float rstd_or_ss[kTokTile];
};

}  // namespace

extern "C" __global__ __launch_bounds__(kBlockThreads, LH_MIN_CTA) void dsv41_lm_head_bf16(
    __nv_bfloat16 const* __restrict__ const x_in,
    __nv_bfloat16 const* __restrict__ const w_in,
    __nv_bfloat16 const* __restrict__ const norm_w,
    __nv_bfloat16* __restrict__ const out,
    float* __restrict__ const scratch,
    uint32_t* __restrict__ const counters,
    int32_t const M,
    int32_t const N,
    float const eps) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    SmemLayout* const sm = reinterpret_cast<SmemLayout*>(smem_raw);
    uint32_t const base_sA = smem_u32(sm->sA);
    uint32_t const base_sB = smem_u32(sm->sB);

    int32_t const tid = static_cast<int32_t>(threadIdx.x);
    int32_t const wid = tid >> 5;
    int32_t const lane = tid & 31;
    int32_t const cta = static_cast<int32_t>(blockIdx.x);

    bool is_tail = false;
    int32_t tile_idx = cta;
    int32_t tail_idx = 0;
    int32_t split_id = 0;
    int32_t kt_begin = 0;
    int32_t kt_count = kKTiles;

    if constexpr (kTailSplits > 1 && kTailTiles > 0) {
        if (cta >= kFullTiles) {
            is_tail = true;
            int32_t const rem_cta = cta - kFullTiles;
            split_id = rem_cta / kTailTiles;
            tail_idx = rem_cta % kTailTiles;
            tile_idx = kFullTiles + tail_idx;
            constexpr int32_t kBaseChunk = kKTiles / kTailSplits;
            constexpr int32_t kExtra = kKTiles % kTailSplits;
            kt_begin = split_id * kBaseChunk + (split_id < kExtra ? split_id : kExtra);
            kt_count = kBaseChunk + (split_id < kExtra ? 1 : 0);
        }
    }

    int32_t const row0 = tile_idx * kOutTile;
    __nv_bfloat16 const* const w_tile_base = w_in + static_cast<int64_t>(row0) * kK;

    if (wid < kAWarps) {
        issue_weight_tile<false, 0>(base_sA, w_tile_base, tid, kt_begin, 0ull);
    }
    if (wid == kAWarps + kBWarps) {
        if (lane < kStages) {
            mbar_init(smem_u32(&sm->bar_full[lane]), static_cast<uint32_t>(kLoadThreads));
            mbar_init(smem_u32(&sm->bar_empty[lane]), static_cast<uint32_t>(kCWarps));
        }
        if (lane == 0) {
            mbar_init(smem_u32(&sm->bar_rstd), static_cast<uint32_t>(kBWarps));
        }
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncthreads();

    if (wid < kAWarps) {
        uint64_t const policy = evict_first_policy();
        uint32_t empty_phase = 1u;
        cp_async_mbar_arrive(smem_u32(&sm->bar_full[0]));
#pragma unroll 1
        for (int32_t i = 1; i < kt_count; ++i) {
            int32_t const st = i & 1;
            mbar_wait(smem_u32(&sm->bar_empty[st]), empty_phase);
            // Compile-time stage offset prevents ptxas 13.0 from folding a uniform
            // stage base into LDGSTS [R+UR0], desc[UR1] (illegal encoding).
            if (st == 0) {
                issue_weight_tile<true, 0>(base_sA, w_tile_base, tid, kt_begin + i, policy);
            } else {
                issue_weight_tile<true, 1>(base_sA, w_tile_base, tid, kt_begin + i, policy);
            }
            cp_async_mbar_arrive(smem_u32(&sm->bar_full[st]));
            if (st == kStages - 1) {
                empty_phase ^= 1u;
            }
        }
        return;
    }

    if (wid < kAWarps + kBWarps) {
        int32_t const bw = wid - kAWarps;
        int32_t const local_tid = tid - kAThreads;
        uint32_t empty_phase = 1u;
        int32_t const pdl_iter = kt_count > kPdlLead ? kt_count - 1 - kPdlLead : kt_count - 1;

#if LH_FUSE_NORM
        int32_t const col = lane * 8;
        constexpr int32_t kRowsPerWarp = (kTokTile + kBWarps - 1) / kBWarps;
        uint4 const wv0 = __ldg(reinterpret_cast<uint4 const*>(norm_w + kt_begin * kKTile + col));
        pdl_wait();

        float ss[kRowsPerWarp];
#pragma unroll
        for (int32_t i = 0; i < kRowsPerWarp; ++i) {
            ss[i] = 0.f;
        }
#pragma unroll 1
        for (int32_t iter = 0; iter < kt_count; ++iter) {
            int32_t const kt = kt_begin + iter;
            int32_t const st = iter % kStages;
            int32_t const k_off = kt * kKTile + col;
            uint4 const wv =
                (iter == 0) ? wv0 : __ldg(reinterpret_cast<uint4 const*>(norm_w + k_off));
            uint4 xv[kRowsPerWarp];
#pragma unroll
            for (int32_t i = 0; i < kRowsPerWarp; ++i) {
                int32_t const r = bw + i * kBWarps;
                if (r < M) {
                    xv[i] = __ldg(reinterpret_cast<uint4 const*>(
                        x_in + static_cast<int64_t>(r) * kK + k_off));
                }
            }
            mbar_wait(smem_u32(&sm->bar_empty[st]), empty_phase);
#pragma unroll
            for (int32_t i = 0; i < kRowsPerWarp; ++i) {
                int32_t const r = bw + i * kBWarps;
                if (r < M) {
                    float2 const x0 = unpack_bf16x2(xv[i].x);
                    float2 const x1 = unpack_bf16x2(xv[i].y);
                    float2 const x2 = unpack_bf16x2(xv[i].z);
                    float2 const x3 = unpack_bf16x2(xv[i].w);
                    ss[i] += x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y + x2.x * x2.x
                           + x2.y * x2.y + x3.x * x3.x + x3.y * x3.y;
                    uint4 const ov = make_uint4(
                        hmul_bf16x2(xv[i].x, wv.x),
                        hmul_bf16x2(xv[i].y, wv.y),
                        hmul_bf16x2(xv[i].z, wv.z),
                        hmul_bf16x2(xv[i].w, wv.w));
                    int32_t const dst_elem = st * kStageBElems + r * kKTile + (col ^ ((r & 7) * 8));
                    *reinterpret_cast<uint4*>(sm->sB + dst_elem) = ov;
                }
            }
            mbar_arrive(smem_u32(&sm->bar_full[st]));
            if (iter == pdl_iter && bw == 0 && lane == 0) {
                pdl_trigger();
            }
            if (st == kStages - 1) {
                empty_phase ^= 1u;
            }
        }

#pragma unroll
        for (int32_t i = 0; i < kRowsPerWarp; ++i) {
            int32_t const r = bw + i * kBWarps;
            if (r < M) {
                float s = ss[i];
#pragma unroll
                for (int32_t off = 16; off > 0; off >>= 1) {
                    s += __shfl_xor_sync(0xffffffffu, s, off);
                }
                if (lane == 0) {
                    sm->rstd_or_ss[r] =
                        is_tail ? s : rsqrtf(s * (1.0f / static_cast<float>(kK)) + eps);
                }
            }
        }
        if (lane == 0) {
            mbar_arrive(smem_u32(&sm->bar_rstd));
        }
#else
        pdl_wait();
        constexpr int32_t kBCopies = (kTokTile * kKTile) / (8 * kBThreads);
#pragma unroll 1
        for (int32_t iter = 0; iter < kt_count; ++iter) {
            int32_t const kt = kt_begin + iter;
            int32_t const st = iter % kStages;
            mbar_wait(smem_u32(&sm->bar_empty[st]), empty_phase);
            uint32_t const st_base = base_sB + static_cast<uint32_t>(st * kStageBElems * 2);
#pragma unroll
            for (int32_t ci = 0; ci < kBCopies; ++ci) {
                int32_t const linear = local_tid * 8 + ci * (kBThreads * 8);
                int32_t const row = linear / kKTile;
                int32_t const col = linear % kKTile;
                if (row < M) {
                    uint32_t const dst = st_base
                        + static_cast<uint32_t>((row * kKTile + (col ^ ((row & 7) * 8))) * 2);
                    cp_async_cg_16(dst, x_in + static_cast<int64_t>(row) * kK + kt * kKTile + col);
                }
            }
            cp_async_mbar_arrive(smem_u32(&sm->bar_full[st]));
            if (iter == pdl_iter && bw == 0 && lane == 0) {
                pdl_trigger();
            }
            if (st == kStages - 1) {
                empty_phase ^= 1u;
            }
        }
#endif
        return;
    }

    int32_t const cw = wid - (kAWarps + kBWarps);
    float acc[kMTiles][4];
#pragma unroll
    for (int32_t mt = 0; mt < kMTiles; ++mt) {
        acc[mt][0] = 0.f;
        acc[mt][1] = 0.f;
        acc[mt][2] = 0.f;
        acc[mt][3] = 0.f;
    }

    uint32_t a_off[kMTiles][kKPhases];
    uint32_t b_off[kKPhases / 2];
#pragma unroll
    for (int32_t mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int32_t ph = 0; ph < kKPhases; ++ph) {
            int32_t const linear = (lane & 15) + (lane >> 4) * 128 + ph * 256;
            int32_t const row = (linear & 15) + mt * 16;
            int32_t const col = (linear >> 4) + cw * (kKTile / kCWarps);
            a_off[mt][ph] = static_cast<uint32_t>((row * kKTile + (col ^ ((row & 7) * 8))) * 2);
        }
    }
#pragma unroll
    for (int32_t pair = 0; pair < kKPhases / 2; ++pair) {
        int32_t const b_atom = (lane & 7) + (lane >> 3) * (kTokTile * 8);
        int32_t const linear = b_atom + pair * 2 * kTokTile * 16;
        int32_t const row = linear & 7;
        int32_t const col = (linear >> 3) + cw * (kKTile / kCWarps);
        b_off[pair] = static_cast<uint32_t>((row * kKTile + (col ^ ((row & 7) * 8))) * 2);
    }

    auto compute_iter = [&](int32_t const iter) {
        int32_t const st = iter % kStages;
        uint32_t const full_phase = static_cast<uint32_t>((iter / kStages) & 1);
        mbar_wait(smem_u32(&sm->bar_full[st]), full_phase);
        uint32_t const a_base = base_sA + static_cast<uint32_t>(st * kStageAElems * 2);
        uint32_t const b_base = base_sB + static_cast<uint32_t>(st * kStageBElems * 2);

        uint32_t a_reg[kMTiles][kKPhases][4];
        uint32_t b_reg[kKPhases / 2][4];
#pragma unroll
        for (int32_t mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
            for (int32_t ph = 0; ph < kKPhases; ++ph) {
                ldmatrix_x4(a_reg[mt][ph], a_base + a_off[mt][ph]);
            }
        }
#pragma unroll
        for (int32_t pair = 0; pair < kKPhases / 2; ++pair) {
            ldmatrix_x4(b_reg[pair], b_base + b_off[pair]);
        }
#pragma unroll
        for (int32_t ph = 0; ph < kKPhases; ++ph) {
            uint32_t const b0 = b_reg[ph >> 1][(ph & 1) * 2];
            uint32_t const b1 = b_reg[ph >> 1][(ph & 1) * 2 + 1];
#pragma unroll
            for (int32_t mt = 0; mt < kMTiles; ++mt) {
                mma_m16n8k16(acc[mt], a_reg[mt][ph], b0, b1);
            }
        }
        if (lane == 0) {
            mbar_arrive(smem_u32(&sm->bar_empty[st]));
        }
    };

    if (!is_tail) {
#pragma unroll
        for (int32_t iter = 0; iter < kKTiles; ++iter) {
            compute_iter(iter);
        }
    } else {
#pragma unroll 1
        for (int32_t iter = 0; iter < kt_count; ++iter) {
            compute_iter(iter);
        }
    }

    asm volatile("bar.sync 1, %0;" :: "n"(kCWarps * 32) : "memory");

    int32_t const g = lane >> 2;
    int32_t const t2 = (lane & 3) * 2;
    float* const my_part = sm->partials + cw * kMailboxStride;
#pragma unroll
    for (int32_t mt = 0; mt < kMTiles; ++mt) {
        int32_t const f0 = mt * 16 + g;
        int32_t const f1 = f0 + 8;
        my_part[partial_offset(f0, t2)] = acc[mt][0];
        my_part[partial_offset(f0, t2 + 1)] = acc[mt][1];
        my_part[partial_offset(f1, t2)] = acc[mt][2];
        my_part[partial_offset(f1, t2 + 1)] = acc[mt][3];
    }

#if LH_FUSE_NORM
    if (cw == 0 && lane == 0) {
        mbar_wait(smem_u32(&sm->bar_rstd), 0);
    }
#endif
    asm volatile("bar.sync 1, %0;" :: "n"(kCWarps * 32) : "memory");

    if (cw == 0) {
        constexpr int32_t kValsPerLane = (kOutTile * kTokTile) / 32;
        float fin[kValsPerLane];
#pragma unroll
        for (int32_t v = 0; v < kValsPerLane; ++v) {
            int32_t const linear = v * 32 + lane;
            int32_t const feat = linear % kOutTile;
            int32_t const tok = linear / kOutTile;
            float s = 0.f;
#pragma unroll
            for (int32_t peer = 0; peer < kCWarps; ++peer) {
                s += sm->partials[peer * kMailboxStride + partial_offset(feat, tok)];
            }
            fin[v] = s;
        }

        if constexpr (kTailSplits > 1 && kTailTiles > 0) {
            if (is_tail) {
                float* const base_tile =
                    scratch + static_cast<int64_t>(tail_idx) * kTailSplits * kSplitSlotFloats;
                float* const my_slot = base_tile + split_id * kSplitSlotFloats;
#pragma unroll
                for (int32_t v = 0; v < kValsPerLane; ++v) {
                    int32_t const linear = v * 32 + lane;
                    my_slot[linear] = fin[v];
                }
#if LH_FUSE_NORM
                if (lane < M) {
                    my_slot[kOutTile * kTokTile + lane] = sm->rstd_or_ss[lane];
                }
#endif
                __threadfence();
                __syncwarp();
                uint32_t prev = 0u;
                if (lane == 0) {
                    prev = atomicAdd(&counters[tail_idx], 1u);
                }
                prev = __shfl_sync(0xffffffffu, prev, 0);
                if (prev == static_cast<uint32_t>(kTailSplits - 1)) {
                    if (lane == 0) {
                        counters[tail_idx] = 0u;
                    }
#if LH_FUSE_NORM
                    if (lane < M) {
                        float tot_ss = 0.f;
#pragma unroll
                        for (int32_t sp = 0; sp < kTailSplits; ++sp) {
                            tot_ss += base_tile[sp * kSplitSlotFloats + kOutTile * kTokTile + lane];
                        }
                        sm->rstd_or_ss[lane] =
                            rsqrtf(tot_ss * (1.0f / static_cast<float>(kK)) + eps);
                    }
                    __syncwarp();
#endif
#pragma unroll
                    for (int32_t v = 0; v < kValsPerLane; ++v) {
                        int32_t const linear = v * 32 + lane;
                        int32_t const feat = linear % kOutTile;
                        int32_t const tok = linear / kOutTile;
                        if (tok < M) {
                            float tot = 0.f;
#pragma unroll
                            for (int32_t sp = 0; sp < kTailSplits; ++sp) {
                                tot += base_tile[sp * kSplitSlotFloats + linear];
                            }
#if LH_FUSE_NORM
                            tot *= sm->rstd_or_ss[tok];
#endif
                            out[static_cast<int64_t>(tok) * N + row0 + feat] =
                                __float2bfloat16_rn(tot);
                        }
                    }
                }
                return;
            }
        }

#pragma unroll
        for (int32_t v = 0; v < kValsPerLane; ++v) {
            int32_t const linear = v * 32 + lane;
            int32_t const feat = linear % kOutTile;
            int32_t const tok = linear / kOutTile;
            if (tok < M) {
                float val = fin[v];
#if LH_FUSE_NORM
                val *= sm->rstd_or_ss[tok];
#endif
                out[static_cast<int64_t>(tok) * N + row0 + feat] = __float2bfloat16_rn(val);
            }
        }
    }
}
