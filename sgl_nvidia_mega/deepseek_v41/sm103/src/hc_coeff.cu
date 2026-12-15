// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// The K-split body is adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM),
// deep_gemm/include/deep_gemm/impls/sm100_tf32_hc_prenorm_gemm.cuh
// (sm100_tf32_hc_prenorm_gemm_impl) as SGLang's 2026-10-30 nightly ships it; modified by
// NVIDIA (plain stores of the partials, decoupled A/B TMA stages, 8-row fast path,
// vectorized TMEM epilogue, the finish ticket and the Sinkhorn tail). Its license:
//
//   MIT License
//
//   Copyright (c) 2025 DeepSeek
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// The mHC coefficients (pre, post, comb) of up to 64 rows in one launch, bit for bit
// what DeepGEMM's TF32 prenorm (kNumSplits K slices) followed by SGLang's Triton
// reduce + Sinkhorn kernel (_hc_mix_reduce_sinkhorn_kernel) compute.
#include <cstdint>

#include <cutlass/arch/barrier.h>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>

#if !defined(HC_EPS) || !defined(HC_HC) || !defined(HC_K) || !defined(HC_SPLITS) || !defined(HC_STAGES) || \
    !defined(HC_ITERS) || !defined(HC_MAX_ROWS)
#error "define HC_EPS (a float literal), HC_HC, HC_K, HC_SPLITS, HC_STAGES, HC_ITERS and HC_MAX_ROWS"
#endif

namespace sgl_nvidia_mega {

using namespace deep_gemm;

template <uint32_t kSwizzleMode, uint32_t kSwizzleBase = 16u>
CUTLASS_DEVICE uint32_t swizzled_smem_offset(uint32_t const& offset, uint32_t const& lane_idx) {
    uint32_t const bank_group_idx = offset + lane_idx * (kSwizzleMode / kSwizzleBase);
    constexpr uint32_t kNumBankGroups = 128u / kSwizzleBase;
    constexpr bool kHasShortcut = (kSwizzleMode / kSwizzleBase) == kNumBankGroups;
    uint32_t const row = kHasShortcut ? (offset / kNumBankGroups + lane_idx) : (bank_group_idx / kNumBankGroups);
    uint32_t col = kHasShortcut ? offset : (bank_group_idx % kNumBankGroups);
    col ^= row % (kSwizzleMode / kSwizzleBase);
    return row * 128u + col * kSwizzleBase;
}

CUTLASS_DEVICE void tmem_st16_x4(uint32_t const taddr, uint32_t const (&u)[8]) {
    uint32_t constexpr kZero = 0u;
    asm volatile(
        "tcgen05.st.sync.aligned.16x256b.x4.b32 [%0], "
        "{%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};"
        :
        : "r"(taddr),
          "r"(u[0]), "r"(u[1]), "r"(kZero), "r"(kZero),
          "r"(u[2]), "r"(u[3]), "r"(kZero), "r"(kZero),
          "r"(u[4]), "r"(u[5]), "r"(kZero), "r"(kZero),
          "r"(u[6]), "r"(u[7]), "r"(kZero), "r"(kZero));
}

CUTLASS_DEVICE void st_global_cg_f32(float* ptr, float const v) {
    asm volatile("st.global.cg.f32 [%0], %1;" : : "l"(ptr), "f"(v) : "memory");
}

CUTLASS_DEVICE void st_global_cg_v4_f32(float4* ptr, float4 const v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

CUTLASS_DEVICE void tmem_ld16(uint32_t const taddr, uint32_t (&v)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, [%16];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
          "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
        : "r"(taddr));
}

CUTLASS_DEVICE void tmem_ld8(uint32_t const taddr, uint32_t (&v)[8]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
        : "r"(taddr));
}

CUTLASS_DEVICE uint32_t atomic_add_acq_rel_gpu(uint32_t* ptr, uint32_t const val) {
    uint32_t old = 0u;
    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

// The Triton kernel's operations, as its PTX spells them: add / sub / mul without a
// rounding mode, so ptxas contracts them as it does Triton's.
CUTLASS_DEVICE float div_full(float const a, float const b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
CUTLASS_DEVICE float sqrt_approx_ftz(float const a) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
CUTLASS_DEVICE float ex2_approx(float const a) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}
CUTLASS_DEVICE float fma_rn(float const a, float const b, float const c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
CUTLASS_DEVICE float add_f32(float const a, float const b) {
    float r;
    asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
CUTLASS_DEVICE float sub_f32(float const a, float const b) {
    float r;
    asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
CUTLASS_DEVICE float mul_f32(float const a, float const b) {
    float r;
    asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
CUTLASS_DEVICE float max_f32(float const a, float const b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
CUTLASS_DEVICE float bfly(float const v, int32_t const mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

// One row's coefficients by one warp, bit-identical to the Triton kernel:
// lanes 0..15 hold comb (j = lane >> 2, k = lane & 3), lanes 16..19 hold pre,
// lanes 20..23 hold post, and lane 24 holds part_sq.
template <uint32_t MIX, uint32_t HC, uint32_t kNumSplits, uint32_t kIters>
CUTLASS_DEVICE void sinkhorn_row(uint32_t const row, uint32_t const shape_m, uint32_t const lane,
                                 float const* part_mix, float const* part_sq,
                                 float const* scale, float const* base,
                                 float* pre_out, float* post_out, float* comb_out,
                                 float const inv_k, float const rms_eps) {
    constexpr uint32_t kCombOff = 2u * HC;
    uint32_t const mix_col = (lane < 16u) ? (kCombOff + lane) : (lane - 16u);
    float const s0 = __ldg(scale + 0);
    float const s1 = __ldg(scale + 1);
    float const s2 = __ldg(scale + 2);
    float const s_lane = (lane < 16u) ? s2 : (lane < 20u ? s0 : s1);
    float const b_lane = (lane < 24u) ? __ldg(base + mix_col) : 0.0f;

    float v_part[kNumSplits];
    if (lane < 24u) {
        #pragma unroll
        for (uint32_t s = 0u; s < kNumSplits; ++s) {
            v_part[s] = __ldcg(part_mix + (s * shape_m + row) * MIX + mix_col);
        }
    } else if (lane == 24u) {
        #pragma unroll
        for (uint32_t s = 0u; s < kNumSplits; ++s) {
            v_part[s] = __ldcg(part_sq + s * shape_m + row);
        }
    }

    float acc = 0.0f;
    if (lane <= 24u) {
        #pragma unroll
        for (uint32_t s = 0u; s < kNumSplits; ++s) {
            acc = add_f32(acc, v_part[s]);
        }
    }
    float const sq = __shfl_sync(0xffffffffu, acc, 24);
    float const rsqrt = div_full(1.0f, sqrt_approx_ftz(fma_rn(inv_k, sq, rms_eps)));
    constexpr float kNegLog2e = -1.44269502162933349609375f;  // 0xBFB8AA3B
    constexpr float kLog2e = 1.44269502162933349609375f;      // 0x3FB8AA3B

    // Compute comb (lanes 0..15), pre (16..19), and post (20..23) using Triton's exact expressions.
    float const a_comb = acc;
    float c = fma_rn(mul_f32(a_comb, rsqrt), s2, b_lane);
    float m = max_f32(c, bfly(c, 2));
    m = max_f32(m, bfly(m, 1));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));
    float t = add_f32(c, bfly(c, 2));
    t = add_f32(t, bfly(t, 1));
    c = add_f32(div_full(c, t), HC_EPS);
    t = add_f32(c, bfly(c, 8));
    t = add_f32(t, bfly(t, 4));
    c = div_full(c, add_f32(t, HC_EPS));
    #pragma unroll
    for (uint32_t it = 1u; it < kIters; ++it) {
        t = add_f32(c, bfly(c, 2));
        t = add_f32(t, bfly(t, 1));
        c = div_full(c, add_f32(t, HC_EPS));
        t = add_f32(c, bfly(c, 8));
        t = add_f32(t, bfly(t, 4));
        c = div_full(c, add_f32(t, HC_EPS));
    }
    if (lane < 16u) {
        comb_out[row * HC * HC + lane] = c;
    } else if (lane < 24u) {
        float const x = fma_rn(mul_f32(acc, rsqrt), (lane < 20u) ? s0 : s1, b_lane);
        float const p = div_full(1.0f, add_f32(ex2_approx(mul_f32(x, kNegLog2e)), 1.0f));
        if (lane < 20u) {
            pre_out[row * HC + (lane - 16u)] = add_f32(p, HC_EPS);
        } else {
            post_out[row * HC + (lane - 20u)] = add_f32(p, p);
        }
    }
}

template <uint32_t SHAPE_N, uint32_t SHAPE_K,
          uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t kNumSplits, uint32_t kNumBStages,
          uint32_t HC, uint32_t kIters, uint32_t kMaxRows>
CUTLASS_DEVICE void
hc_coeff(uint32_t const shape_m,
         cute::TmaDescriptor const& tensor_map_a,
         cute::TmaDescriptor const& tensor_map_b,
         float* part_mix, float* part_sq,
         float const* scale, float const* base,
         float* pre_out, float* post_out, float* comb_out,
         uint32_t* ticket, float const inv_k, float const rms_eps) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000))
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    constexpr bool kSingleRowTile = (kMaxRows <= 8u);
    constexpr uint32_t kBoxMA = kSingleRowTile ? 8u : BLOCK_M;
    constexpr uint32_t kNumAStages = kSingleRowTile ? 16u : 8u;
    constexpr uint32_t kNumCastStages = 3u;
    constexpr uint32_t kCastWarps = kSingleRowTile ? 1u : 4u;
    constexpr uint32_t kSwizzleAMode = cute::min(BLOCK_K * static_cast<uint32_t>(sizeof(nv_bfloat16)), 128u);
    constexpr uint32_t kSwizzleBMode = cute::min(BLOCK_K * static_cast<uint32_t>(sizeof(float)), 128u);
    constexpr auto kMajorA = cute::UMMA::Major::K;
    constexpr auto kMajorB = cute::UMMA::Major::K;
    static_assert(BLOCK_M == 64u, "one 64-row tile");
    static_assert(BLOCK_N == 32u && BLOCK_K == 64u, "fixed UMMA geometry");
    static_assert(SHAPE_N == (2u + HC) * HC, "the mix width");

    uint32_t const warp_idx = cutlass::canonical_warp_idx_sync();
    uint32_t const lane_idx = ptx::get_lane_idx();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = kBoxMA * BLOCK_K * static_cast<uint32_t>(sizeof(nv_bfloat16));
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K * static_cast<uint32_t>(sizeof(float));
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<BLOCK_K * kNumCastStages + BLOCK_N>();
    static_assert(kNumTmemCols <= 256u, "3 cast stages + accumulator fit within 256 TMEM cols");

    if (warp_idx == 2u and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_a);
    }

    auto smem_a = utils::PatternVisitor([&](uint32_t const& i) {
        return reinterpret_cast<nv_bfloat16*>(smem_buffer + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([&](uint32_t const& i) {
        return reinterpret_cast<float*>(smem_buffer + kNumAStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    uint32_t const bar_off = kNumAStages * SMEM_A_SIZE_PER_STAGE + kNumBStages * SMEM_B_SIZE_PER_STAGE;
    auto* barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + bar_off);
    auto* full_a_barriers = barrier_start_ptr;
    auto* empty_a_barriers = full_a_barriers + kNumAStages;
    auto* full_b_barriers = empty_a_barriers + kNumAStages;
    auto* empty_b_barriers = full_b_barriers + kNumBStages;
    auto* full_cast_barriers = empty_b_barriers + kNumBStages;
    auto* empty_cast_barriers = full_cast_barriers + kNumCastStages;
    auto* tmem_full_barrier = empty_cast_barriers + kNumCastStages;
    auto* tmem_ptr_in_smem = reinterpret_cast<uint32_t*>(tmem_full_barrier + 1u);
    auto* last_flag = tmem_ptr_in_smem + 1u;

    if (warp_idx == 1u) {
        for (uint32_t i = lane_idx; i < kNumAStages; i += 32u) {
            full_a_barriers[i].init(1u);
            empty_a_barriers[i].init(kCastWarps);
        }
        if (lane_idx < kNumCastStages) {
            full_cast_barriers[lane_idx].init(kCastWarps);
            empty_cast_barriers[lane_idx].init(1u);
        } else if (lane_idx == kNumCastStages) {
            tmem_full_barrier->init(1u);
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2u) {
        for (uint32_t i = lane_idx; i < kNumBStages; i += 32u) {
            full_b_barriers[i].init(1u);
            empty_b_barriers[i].init(1u);
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 0u) {
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, tmem_ptr_in_smem);
    } else if (warp_idx == 4u and lane_idx == 0u and blockIdx.x == 0u) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(scale));
        asm volatile("prefetch.global.L2 [%0];" : : "l"(base));
    }
    __syncthreads();
    uint32_t const tmem_base = *tmem_ptr_in_smem;

    constexpr uint32_t kNumKBlocks = math::constexpr_ceil_div(SHAPE_K, BLOCK_K);
    constexpr uint32_t kNumKBlocksPerSplit = kNumKBlocks / kNumSplits;
    constexpr uint32_t kRemainKBlocks = kNumKBlocks % kNumSplits;
    uint32_t const k_split_idx = __shfl_sync(0xffffffffu, blockIdx.x, 0);
    uint32_t const k_offset = (k_split_idx * kNumKBlocksPerSplit + cute::min(k_split_idx, kRemainKBlocks)) * BLOCK_K;
    uint32_t const m_offset = shape_m * k_split_idx;
    uint32_t const num_total_stages = kNumKBlocksPerSplit + (k_split_idx < kRemainKBlocks ? 1u : 0u);

    cudaGridDependencySynchronize();

    auto const store_epilogue = [&](uint32_t const ep_warp_idx) {
        tmem_full_barrier->wait(0u);
        ptx::tcgen05_after_thread_sync();
        uint32_t const m_idx = ep_warp_idx * (BLOCK_M / 4u) + lane_idx;
        if constexpr (SHAPE_N == 24u) {
            uint32_t lo16[16];
            uint32_t hi8[8];
            uint32_t const acc_base = tmem_base + BLOCK_K * kNumCastStages;
            tmem_ld16(acc_base, lo16);
            tmem_ld8(acc_base + 16u, hi8);
            cutlass::arch::fence_view_async_tmem_load();
            if (lane_idx < 16u and m_idx < shape_m) {
                auto* dst = reinterpret_cast<float4*>(part_mix + (m_offset + m_idx) * SHAPE_N);
                st_global_cg_v4_f32(dst + 0, make_float4(__uint_as_float(lo16[0]), __uint_as_float(lo16[1]),
                                                         __uint_as_float(lo16[2]), __uint_as_float(lo16[3])));
                st_global_cg_v4_f32(dst + 1, make_float4(__uint_as_float(lo16[4]), __uint_as_float(lo16[5]),
                                                         __uint_as_float(lo16[6]), __uint_as_float(lo16[7])));
                st_global_cg_v4_f32(dst + 2, make_float4(__uint_as_float(lo16[8]), __uint_as_float(lo16[9]),
                                                         __uint_as_float(lo16[10]), __uint_as_float(lo16[11])));
                st_global_cg_v4_f32(dst + 3, make_float4(__uint_as_float(lo16[12]), __uint_as_float(lo16[13]),
                                                         __uint_as_float(lo16[14]), __uint_as_float(lo16[15])));
                st_global_cg_v4_f32(dst + 4, make_float4(__uint_as_float(hi8[0]), __uint_as_float(hi8[1]),
                                                         __uint_as_float(hi8[2]), __uint_as_float(hi8[3])));
                st_global_cg_v4_f32(dst + 5, make_float4(__uint_as_float(hi8[4]), __uint_as_float(hi8[5]),
                                                         __uint_as_float(hi8[6]), __uint_as_float(hi8[7])));
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < BLOCK_N / 4u; ++i) {
                uint32_t values[4];
                cute::SM100_TMEM_LOAD_32dp32b4x::copy(
                    tmem_base + BLOCK_K * kNumCastStages + i * 4u, values[0], values[1], values[2], values[3]);
                cutlass::arch::fence_view_async_tmem_load();
                #pragma unroll
                for (uint32_t v = 0u; v < 4u; ++v) {
                    if (lane_idx < 16u and m_idx < shape_m and i * 4u + v < SHAPE_N) {
                        part_mix[(m_offset + m_idx) * SHAPE_N + i * 4u + v] = __uint_as_float(values[v]);
                    }
                }
                __syncwarp();
            }
        }
    };

    if (warp_idx == 2u) {
        if (cute::elect_one_sync()) {
            constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
            #pragma unroll 1
            for (uint32_t s = 0u; s < num_total_stages; ++s) {
                uint32_t const stage_idx = s % kNumBStages;
                if (s >= kNumBStages) {
                    empty_b_barriers[stage_idx].wait(((s / kNumBStages) & 1u) ^ 1u);
                }
                uint32_t const k_idx = k_offset + s * BLOCK_K;
                tma::copy<BLOCK_K, BLOCK_N, kSwizzleBMode, float, false, kEvictFirst>(
                    &tensor_map_b, &full_b_barriers[stage_idx], smem_b[stage_idx], k_idx, 0u);
                full_b_barriers[stage_idx].arrive_and_expect_tx(SMEM_B_SIZE_PER_STAGE);
            }
        }
        if constexpr (!kSingleRowTile) {
            __syncwarp();
            store_epilogue(2u);
            cutlass::arch::NamedBarrier::sync(128u, 0u);
        }
    } else if (warp_idx == 3u) {
        if (cute::elect_one_sync()) {
            #pragma unroll 1
            for (uint32_t s = 0u; s < num_total_stages; ++s) {
                uint32_t const stage_idx = s % kNumAStages;
                if (s >= kNumAStages) {
                    empty_a_barriers[stage_idx].wait(((s / kNumAStages) & 1u) ^ 1u);
                }
                uint32_t const k_idx = k_offset + s * BLOCK_K;
                tma::copy<BLOCK_K, kBoxMA, kSwizzleAMode>(
                    &tensor_map_a, &full_a_barriers[stage_idx], smem_a[stage_idx], k_idx, 0u);
                full_a_barriers[stage_idx].arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE);
            }
        }
        if constexpr (!kSingleRowTile) {
            __syncwarp();
            store_epilogue(3u);
            cutlass::arch::NamedBarrier::sync(128u, 0u);
        }
    } else if (warp_idx == 1u) {
        constexpr uint32_t UMMA_M = BLOCK_M;
        constexpr uint32_t UMMA_N = BLOCK_N;
        constexpr uint32_t UMMA_K = 32u / static_cast<uint32_t>(sizeof(float));
        constexpr uint32_t BLOCK_SWIZZLED_BK = kSwizzleBMode / static_cast<uint32_t>(sizeof(float));
        using umma_t = cute::SM100_MMA_TF32_TS<cutlass::tfloat32_t, cutlass::tfloat32_t, float,
                                               BLOCK_M, BLOCK_N, kMajorA, kMajorB>;
        auto const instr_desc = cute::UMMA::make_instr_desc<cutlass::tfloat32_t, cutlass::tfloat32_t, float,
                                                            UMMA_M, UMMA_N, kMajorA, kMajorB>();
        auto const runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
        auto b_desc = mma::sm100::make_umma_desc<kMajorB, BLOCK_N, BLOCK_SWIZZLED_BK, kSwizzleBMode>(smem_b[0], 0, 0);
        uint32_t const b_desc_0_lo = b_desc.lo;
        constexpr uint32_t kStageDescStride = SMEM_B_SIZE_PER_STAGE / 16u;
        uint32_t b_stage_idx = 0u;
        uint32_t b_phase = 0u;
        uint32_t cast_stage_idx = 0u;
        uint32_t cast_phase = 0u;
        #pragma unroll 1
        for (uint32_t s = 0u; s < num_total_stages; ++s) {
            full_cast_barriers[cast_stage_idx].wait(cast_phase);
            full_b_barriers[b_stage_idx].wait(b_phase);
            ptx::tcgen05_after_thread_sync();
            uint32_t const b_desc_base_lo = b_desc_0_lo + b_stage_idx * kStageDescStride;
            uint32_t const tmem_a_base = tmem_base + BLOCK_K * cast_stage_idx;
            uint32_t const tmem_d_base = tmem_base + BLOCK_K * kNumCastStages;
            #pragma unroll
            for (uint32_t k = 0u; k < BLOCK_K / UMMA_K; ++k) {
                uint32_t const atom_idx = (k * UMMA_K) / BLOCK_SWIZZLED_BK;
                uint32_t const in_atom_idx = (k * UMMA_K) % BLOCK_SWIZZLED_BK;
                uint32_t const offset = atom_idx * BLOCK_N * BLOCK_SWIZZLED_BK;
                b_desc.lo = mma::sm100::advance_umma_desc_lo<kMajorB, BLOCK_N, kSwizzleBMode, float>(
                    b_desc_base_lo, offset, in_atom_idx);
                umma_t::fma(tmem_a_base + k * UMMA_K, b_desc, tmem_d_base, s > 0u or k > 0u, runtime_instr_desc);
            }
            cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&empty_cast_barriers[cast_stage_idx]));
            cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&empty_b_barriers[b_stage_idx]));
            if (++b_stage_idx == kNumBStages) {
                b_stage_idx = 0u;
                b_phase ^= 1u;
            }
            if (++cast_stage_idx == kNumCastStages) {
                cast_stage_idx = 0u;
                cast_phase ^= 1u;
            }
        }
        cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(tmem_full_barrier));
        if constexpr (!kSingleRowTile) {
            store_epilogue(1u);
            cutlass::arch::NamedBarrier::sync(128u, 0u);
        }
    } else if constexpr (kSingleRowTile) {
        if (warp_idx == 0u) {
            constexpr uint32_t kNumBankGroupBytes = 16u;
            constexpr uint32_t kNumElemsPerBankGroup = kNumBankGroupBytes / static_cast<uint32_t>(sizeof(nv_bfloat16));
            constexpr uint32_t kNumLoads = BLOCK_K / kNumElemsPerBankGroup;
            float2 sum0 = make_float2(0.0f, 0.0f);
            uint32_t a_stage_idx = 0u;
            uint32_t a_phase = 0u;
            uint32_t cast_stage_idx = 0u;
            uint32_t cast_phase = 0u;
            uint32_t const smem_lane_off0 = swizzled_smem_offset<kSwizzleAMode>(lane_idx >> 3u, lane_idx & 7u);
            uint32_t const smem_lane_off4 = swizzled_smem_offset<kSwizzleAMode>(4u + (lane_idx >> 3u), lane_idx & 7u);
            #pragma unroll 1
            for (uint32_t s = 0u; s < num_total_stages; ++s) {
                full_a_barriers[a_stage_idx].wait(a_phase);
                auto* smem_base_ptr = reinterpret_cast<uint8_t*>(smem_a[a_stage_idx]);
                uint32_t u32_vals[kNumLoads];
                ptx::SM90_U32x4_LDSM_N::copy(u32_vals[0], u32_vals[1], u32_vals[2], u32_vals[3],
                                             smem_base_ptr + smem_lane_off0);
                ptx::SM90_U32x4_LDSM_N::copy(u32_vals[4], u32_vals[5], u32_vals[6], u32_vals[7],
                                             smem_base_ptr + smem_lane_off4);
                if (cute::elect_one_sync()) {
                    empty_a_barriers[a_stage_idx].arrive();
                }
                if (s >= kNumCastStages) {
                    empty_cast_barriers[cast_stage_idx].wait(cast_phase ^ 1u);
                }
                uint32_t const tmem_cast_base = tmem_base + cast_stage_idx * BLOCK_K;
                uint32_t u0[8];
                uint32_t u1[8];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    float2 const f2 = make_float2(__uint_as_float(u32_vals[i] << 16u),
                                                  __uint_as_float(u32_vals[i] & 0xffff0000u));
                    sum0 = __ffma2_rn(f2, f2, sum0);
                    u0[2u * i + 0u] = __float_as_uint(f2.x);
                    u0[2u * i + 1u] = __float_as_uint(f2.y);
                }
                tmem_st16_x4(tmem_cast_base, u0);
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    float2 const f2 = make_float2(__uint_as_float(u32_vals[4u + i] << 16u),
                                                  __uint_as_float(u32_vals[4u + i] & 0xffff0000u));
                    sum0 = __ffma2_rn(f2, f2, sum0);
                    u1[2u * i + 0u] = __float_as_uint(f2.x);
                    u1[2u * i + 1u] = __float_as_uint(f2.y);
                }
                tmem_st16_x4(tmem_cast_base + 32u, u1);
                cutlass::arch::fence_view_async_tmem_store();
                ptx::tcgen05_before_thread_sync();
                if (cute::elect_one_sync()) {
                    full_cast_barriers[cast_stage_idx].arrive();
                }
                if (++a_stage_idx == kNumAStages) {
                    a_stage_idx = 0u;
                    a_phase ^= 1u;
                }
                if (++cast_stage_idx == kNumCastStages) {
                    cast_stage_idx = 0u;
                    cast_phase ^= 1u;
                }
            }
            float const reduced_sum = math::warp_reduce_sum<4>(sum0.x + sum0.y);
            uint32_t const m_idx = lane_idx >> 2u;
            if ((lane_idx & 3u) == 0u and m_idx < shape_m) {
                st_global_cg_f32(part_sq + m_offset + m_idx, reduced_sum);
            }
            store_epilogue(0u);
            cute::TMEM::Allocator1Sm().free(tmem_base, kNumTmemCols);
            __syncwarp();
            if (lane_idx == 0u) {
                *last_flag = atomic_add_acq_rel_gpu(ticket, 1u) == (kNumSplits - 1u) ? 1u : 0u;
            }
        }
    } else {
        if (warp_idx == 0u) {
            store_epilogue(0u);
            cutlass::arch::NamedBarrier::sync(128u, 0u);
            cute::TMEM::Allocator1Sm().free(tmem_base, kNumTmemCols);
        } else {
            constexpr uint32_t BLOCK_M_PER_WARP = BLOCK_M / 4u;
            uint32_t const sub_warp_idx = warp_idx - 4u;
            float2 sum[2] = {make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f)};
            uint32_t a_stage_idx = 0u;
            uint32_t a_phase = 0u;
            uint32_t cast_stage_idx = 0u;
            uint32_t cast_phase = 0u;
            #pragma unroll 1
            for (uint32_t s = 0u; s < num_total_stages; ++s) {
                full_a_barriers[a_stage_idx].wait(a_phase);
                constexpr uint32_t kNumBankGroupBytes = 16u;
                constexpr uint32_t kNumElemsPerBankGroup =
                    kNumBankGroupBytes / static_cast<uint32_t>(sizeof(nv_bfloat16));
                constexpr uint32_t kNumLoads = BLOCK_K / kNumElemsPerBankGroup;
                auto* smem_base_ptr = reinterpret_cast<uint8_t*>(smem_a[a_stage_idx]) +
                                      sub_warp_idx * BLOCK_M_PER_WARP * kSwizzleAMode;
                uint32_t uint32_values[2][kNumLoads];
                #pragma unroll
                for (uint32_t i = 0u; i < kNumLoads; i += 2u) {
                    auto* smem_ptr =
                        smem_base_ptr + swizzled_smem_offset<kSwizzleAMode>(i + lane_idx / 16u, lane_idx % 16u);
                    ptx::SM90_U32x4_LDSM_N::copy(uint32_values[0][i + 0u], uint32_values[1][i + 0u],
                                                 uint32_values[0][i + 1u], uint32_values[1][i + 1u],
                                                 smem_ptr);
                }
                if (cute::elect_one_sync()) {
                    empty_a_barriers[a_stage_idx].arrive();
                }
                if (s >= kNumCastStages) {
                    empty_cast_barriers[cast_stage_idx].wait(cast_phase ^ 1u);
                }
                float2 fp32x2_values[2][kNumLoads];
                auto* upper_view = reinterpret_cast<uint32_t*>(&fp32x2_values[0]);
                auto* lower_view = reinterpret_cast<uint32_t*>(&fp32x2_values[1]);
                #pragma unroll
                for (uint32_t i = 0u; i < kNumLoads; ++i) {
                    #pragma unroll
                    for (uint32_t u = 0u; u < 2u; ++u) {
                        fp32x2_values[u][i] = make_float2(__uint_as_float(uint32_values[u][i] << 16u),
                                                          __uint_as_float(uint32_values[u][i] & 0xffff0000u));
                        sum[u] = __ffma2_rn(fp32x2_values[u][i], fp32x2_values[u][i], sum[u]);
                    }
                    uint32_t const idx_0 = i * 2u;
                    uint32_t const idx_1 = i * 2u + 1u;
                    cute::SM100_TMEM_STORE_16dp256b1x::copy(
                        upper_view[idx_0], upper_view[idx_1],
                        lower_view[idx_0], lower_view[idx_1],
                        tmem_base + cast_stage_idx * BLOCK_K + i * 8u);
                }
                cutlass::arch::fence_view_async_tmem_store();
                ptx::tcgen05_before_thread_sync();
                if (cute::elect_one_sync()) {
                    full_cast_barriers[cast_stage_idx].arrive();
                }
                if (++a_stage_idx == kNumAStages) {
                    a_stage_idx = 0u;
                    a_phase ^= 1u;
                }
                if (++cast_stage_idx == kNumCastStages) {
                    cast_stage_idx = 0u;
                    cast_phase ^= 1u;
                }
            }
            #pragma unroll
            for (uint32_t u = 0u; u < 2u; ++u) {
                float const reduced_sum = math::warp_reduce_sum<4>(sum[u].x + sum[u].y);
                uint32_t const m_idx = sub_warp_idx * BLOCK_M_PER_WARP + lane_idx / 4u + u * 8u;
                if (lane_idx % 4u == 0u and m_idx < shape_m) {
                    st_global_cg_f32(part_sq + m_offset + m_idx, reduced_sum);
                }
            }
        }
    }

    // The last slice to finish runs the reduce + Sinkhorn over all of them.
    if constexpr (!kSingleRowTile) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            *last_flag = atomic_add_acq_rel_gpu(ticket, 1u) == (kNumSplits - 1u) ? 1u : 0u;
        }
    }
    __syncthreads();
    if (*last_flag == 0u) {
        return;
    }
    if (threadIdx.x == 0u) {
        *ticket = 0u;
    }
    for (uint32_t row = warp_idx; row < shape_m; row += 8u) {
        sinkhorn_row<SHAPE_N, HC, kNumSplits, kIters>(row, shape_m, lane_idx, part_mix, part_sq, scale, base,
                                                      pre_out, post_out, comb_out, inv_k, rms_eps);
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

}  // namespace sgl_nvidia_mega

extern "C" __global__ void __launch_bounds__(256, 1)
dsv41_hc_coeff(uint32_t const shape_m,
               __grid_constant__ cute::TmaDescriptor const tensor_map_a,
               __grid_constant__ cute::TmaDescriptor const tensor_map_b,
               float* part_mix, float* part_sq,
               float const* scale, float const* base,
               float* pre_out, float* post_out, float* comb_out,
               uint32_t* ticket, float const inv_k, float const rms_eps) {
    sgl_nvidia_mega::hc_coeff<(2u + HC_HC) * HC_HC, HC_K, 64u, 32u, 64u, HC_SPLITS, HC_STAGES, HC_HC, HC_ITERS,
                              HC_MAX_ROWS>(
        shape_m, tensor_map_a, tensor_map_b, part_mix, part_sq, scale, base,
        pre_out, post_out, comb_out, ticket, inv_k, rms_eps);
}
