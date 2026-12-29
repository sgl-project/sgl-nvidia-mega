// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Fused Intra-Tray NVLink 1-Shot Rotating-Sentinel AllReduce + Single-Pass mHC Boundary
// AND Fused AR + RMSNorm(4096) for GB300 SM103.
//
// Targets GLM-5.3-Flash NVFP4 low-concurrency (TP2 & TP4, M = 1..32):
//   H = 4096, hc_mult = 4 (K = 16384), MIX = 24, sinkhorn_iters = 20, BF16 IO.
//
// Key optimizations:
//   1. Zero standalone AR launch: eliminates 90x standalone custom AR launches/step.
//   2. Zero x_reduced HBM round-trip: partial reduction stays in registers and
//      feeds exact FP32 hc_post directly (rounded to BF16 first for bit-exact
//      parity with standalone custom BF16 all-reduce + single-pass mHC).
//   3. Latency hiding: NVLink 1-shot flight (~1.5-2.0 us) overlaps with
//      quiescent-slot re-arm, hc_fn prefetch, prev_post/prev_comb loads, and
//      4-stream R_in[0..3] loads.
//   4. 100% CUDA-graph safe across dynamic M bucket switches: monotonic per-row
//      step counter `row_steps[t]` read by all kSplitsK CTAs of row t and
//      advanced once by the winning CTA after the acq_rel ticket barrier.

#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

namespace oneshot_ar_mhc {

constexpr int kHidden = 4096;
constexpr int kHcMult = 4;
constexpr int kDimK = kHidden * kHcMult;  // 16384
constexpr int kMix = 24;
constexpr int kChannels = 25;
constexpr int kPartStride = 32;
constexpr int kRowVecs = kHidden / 8;     // 512 uint4s per row
constexpr uint32_t kSentU16 = 0x8000u;    // -0.0bf16 sentinel
constexpr uint32_t kSentU32 = 0x80008000u;
constexpr uint32_t kPollTimerStride = 16;

// ============================================================================
// PTX primitives
// ============================================================================

__device__ __forceinline__ float div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sqrt_approx_ftz(float a) {
    float r;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float ex2_approx(float a) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

__device__ __forceinline__ float add_f32(float a, float b) {
    float r;
    asm("add.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float sub_f32(float a, float b) {
    float r;
    asm("sub.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float mul_f32(float a, float b) {
    float r;
    asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float max_f32(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ float bfly(float v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}

__device__ __forceinline__ float ld_global_cg_f1(const float* ptr) {
    float v;
    asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_cg_u4(const void* ptr) {
    uint4 v;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_cg_f4(const float4* ptr) {
    float4 v;
    asm("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
    float4 v;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(old)
                 : "l"(addr), "r"(val)
                 : "memory");
    return old;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* addr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ unsigned long long global_timer_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)::"memory");
    return t;
}


struct PollDeadline {
    unsigned long long start = 0;
    uint32_t iters = 0;
    __device__ __forceinline__ bool expired(unsigned long long limit_ns) {
        if ((++iters & (kPollTimerStride - 1)) != 0) return false;
        const unsigned long long now = global_timer_ns();
        if (start == 0) {
            start = now;
            return false;
        }
        return (now - start) > limit_ns;
    }
};

// Rotating-sentinel P2P helpers (system scope)
__device__ __forceinline__ uint32_t canon_bf16x2(uint32_t x) {
    uint32_t lo = x & 0x0000FFFFu;
    uint32_t hi = x & 0xFFFF0000u;
    lo = (lo == 0x00008000u) ? 0u : lo;
    hi = (hi == 0x80000000u) ? 0u : hi;
    return lo | hi;
}

__device__ __forceinline__ uint4 canon_u4(uint4 v) {
    return make_uint4(
        canon_bf16x2(v.x), canon_bf16x2(v.y), canon_bf16x2(v.z), canon_bf16x2(v.w));
}

__device__ __forceinline__ bool has_sentinel_u32(uint32_t x) {
    return ((x & 0x0000FFFFu) == kSentU16) || ((x >> 16) == kSentU16);
}

__device__ __forceinline__ bool has_sentinel_u4(uint4 v) {
    return has_sentinel_u32(v.x) || has_sentinel_u32(v.y) ||
           has_sentinel_u32(v.z) || has_sentinel_u32(v.w);
}

__device__ __forceinline__ void st_sys_u4(uint4* addr, uint4 val) {
    asm volatile("st.relaxed.sys.global.v4.b32 [%4], {%0, %1, %2, %3};"
                 :
                 : "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w), "l"(addr)
                 : "memory");
}

__device__ __forceinline__ uint4 ld_sys_u4(const uint4* addr) {
    uint4 val;
    asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(addr)
                 : "memory");
    return val;
}

// Parallel lane poll (-DARMHC_PARALLEL_POLL): "check every pending lane, then reload every lane still holding
// the sentinel", instead of reloading each lane right after its own check. Same loads, same final (first
// non-sentinel) values, same rank-order sum afterwards: bit-identical outputs. On the 2-tray W8 96-CTA exchange
// the store -> seen one-way latency drops from 2.95 to 1.74 us.
template <int kN>
__device__ __forceinline__ void parallel_poll_wait(uint4 (&rq)[kN], const uint4* base, int64_t lane_stride_u4,
                                            uint32_t need, unsigned long long deadline_ns) {
    PollDeadline dl;
    while (true) {
        #pragma unroll
        for (int r = 0; r < kN; ++r) {
            if (((need >> r) & 1u) && !has_sentinel_u4(rq[r])) need &= ~(1u << r);
        }
        if (need == 0u) break;
        if (dl.expired(deadline_ns)) __trap();
        #pragma unroll
        for (int r = 0; r < kN; ++r) {
            if ((need >> r) & 1u) rq[r] = ld_sys_u4(base + static_cast<int64_t>(r) * lane_stride_u4);
        }
    }
}

__device__ __forceinline__ void multimem_st_sys_u4(uint4* mc_addr, uint4 val) {
    asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(mc_addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w)
                 : "memory");
}

__device__ __forceinline__ void acc_u4_fp32(float acc[8], uint4 v) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        acc[2 * i + 0] += f.x;
        acc[2 * i + 1] += f.y;
    }
}

__device__ __forceinline__ uint4 pack_fp32_to_u4(const float acc[8]) {
    uint4 out;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        o2[i] = __float22bfloat162_rn(make_float2(acc[2 * i + 0], acc[2 * i + 1]));
    }
    return out;
}

// ============================================================================
// Exact Sinkhorn-20 (16-lane half-warp)
// ============================================================================

template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_16lane_core(
    int l16,
    const float* __restrict__ mix_row,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    int global_row,
    bool valid,
    float* __restrict__ next_post_out,
    float* __restrict__ next_comb_out,
    float rms_eps,
    float hc_eps,
    float hc_post_mult) {
    const int k = l16 & 3;
    const int j = l16 >> 2;

    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];

    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    constexpr float kLog2e    =  1.44269502162933349609375f;

    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    const float s0 = __ldg(hc_scale + 0);
    const float s1 = __ldg(hc_scale + 1);
    const float s2 = __ldg(hc_scale + 2);

    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, __ldg(hc_base + k));
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);

    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, __ldg(hc_base + 4 + k));
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post = mul_f32(post, hc_post_mult);

    float c = fma_rn(mul_f32(a_comb, rsqrt_s), s2, __ldg(hc_base + 8 + j * 4 + k));

    float m = max_f32(c, bfly(c, 2));
    m = max_f32(m, bfly(m, 1));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));

    float t = add_f32(c, bfly(c, 2));
    t = add_f32(t, bfly(t, 1));
    c = add_f32(div_full(c, t), hc_eps);

    t = add_f32(c, bfly(c, 8));
    t = add_f32(t, bfly(t, 4));
    c = div_full(c, add_f32(t, hc_eps));

    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        t = add_f32(c, bfly(c, 2));
        t = add_f32(t, bfly(t, 1));
        c = div_full(c, add_f32(t, hc_eps));

        t = add_f32(c, bfly(c, 8));
        t = add_f32(t, bfly(t, 4));
        c = div_full(c, add_f32(t, hc_eps));
    }

    if (valid) {
        if (l16 < 4) {
            next_post_out[static_cast<int64_t>(global_row) * 4 + k] = post;
        }
        next_comb_out[static_cast<int64_t>(global_row) * 16 + j * 4 + k] = c;
    }
    return pre;
}

// ============================================================================
// KERNEL 1: Fused 1-Shot Rotating-Sentinel AR + Single-Pass mHC Boundary
// ============================================================================

struct OneshotArMhcParams {
    const __nv_bfloat16* x_local;      // [M, 4096] local partial (kDeferredMode == 0)
    const __nv_bfloat16* moe_routed;   // [num_permuted, 4096] BF16 (kDeferredMode == 1)
    const void* moe_weights;           // [M, top_k] BF16 or FP32
    const int32_t* moe_perm_idx;       // [M, top_k] int32 (<0 skipped)
    float* moe_fp32;                   // [M, 4096] FP32 atomic buffer (kDeferredMode == 2, zeroed in-place!)
    const __nv_bfloat16* moe_shared;   // [M, 4096] BF16 or nullptr
    int moe_top_k;
    int moe_weights_fp32;
    int moe_weights_row_stride;
    int moe_perm_row_stride;
    const __nv_bfloat16* residual;     // [M, 4, 4096]
    const float* prev_post;            // [M, 4]
    const float* prev_comb;            // [M, 4, 4]
    const float* hc_fn;                // [24, 16384]
    const float* hc_scale;             // [3]
    const float* hc_base;              // [24]
    const __nv_bfloat16* norm_weight;  // [4096]
    __nv_bfloat16* residual_out;       // [M, 4, 4096]
    __nv_bfloat16* x_normed;           // [M, 4096]
    float* next_post;                  // [M, 4]
    float* next_comb;                  // [M, 4, 4]
    float* part_ws;                    // [M * S_K * 32]
    uint32_t* tickets;                 // [M]
    // Symmetric IPC rotating-sentinel ring buffers:
    //   TP2: [4, MAX_M, 512] uint4 -> slot_stride_u4 = MAX_M * 512, lane_stride_u4 = 0
    //   TP4: [4, 3, MAX_M, 512] uint4 -> lane_stride_u4 = MAX_M * 512, slot_stride_u4 = 3 * MAX_M * 512
    uint4* my_buf;
    uint4* peer_buf[3];                // cyclic send order: peer_buf[d-1] = (rank + d) % W
    uint32_t* row_steps;               // [MAX_M] monotonic per-row step counter
    int64_t slot_stride_u4;
    int64_t lane_stride_u4;
    int M;
    unsigned long long deadline_ns;
    float rms_eps;
    float hc_eps;
    float norm_eps;
    float hc_post_mult;
    // Deferred Sinkhorn (cluster kernels only; KERNEL 1 requires both 0):
    //   comb_in_raw:  prev_comb holds the 16 pre-softmax comb logits written by a producer with
    //                 comb_out_raw; this kernel runs softmax + Sinkhorn on them (in every CTA,
    //                 overlapped with the AR) before hc_post.
    //   comb_out_raw: write the 16 comb logits to next_comb instead of the Sinkhorn result
    //                 (the consumer finishes it; finalize_raw_comb() for any other reader).
    int comb_in_raw;
    int comb_out_raw;
    // TP8 cluster ring (kWorldSize == 8 only): MNNVL fabric ring [4][8][MAX_M][512] uint4, lane = sender rank.
    uint4* mc_buf;                     // NVSwitch multicast mapping of the ring (nullptr: 7 unicast stores)
    uint4* peer8[8];                   // unicast mapping of every rank's ring (peer8[rank] == my_buf)
    int rank;
};

template <int kWorldSize, int kSplitsK, int kSinkhornIters = 20, bool kUsePDL = true, int kDeferredMode = 0>
__global__ __launch_bounds__(128) void oneshot_ar_mhc_kernel(
    const __grid_constant__ OneshotArMhcParams p) {
    static_assert(kWorldSize == 2 || kWorldSize == 4);
    static_assert(kHidden % kSplitsK == 0 && (kHidden / kSplitsK) % 128 == 0);
    constexpr int kHSlice = kHidden / kSplitsK;     // 128, 256, 512, or 1024
    constexpr int kArThr = kHSlice / 8;             // 16, 32, 64, or 128 uint4 threads
    constexpr int kDotIters = kHSlice / 128;        // 1, 2, 4, or 8

    const int tid = threadIdx.x;   // 0..127
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;     // 0..31
    const int s = blockIdx.x;      // 0..kSplitsK-1
    const int t = blockIdx.y;      // 0..M-1
    const int h_base = s * kHSlice;

    __shared__ __align__(128) __nv_bfloat16 smem_r[4][kHSlice];
    __shared__ float smem_sq[4];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ int is_last_cta;

    // 4 warps -> 6 channels/warp
    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        fn[c] = p.hc_fn + static_cast<int64_t>(warp + c * 4) * kDimK;
    }

    // Prefetch st=0, it=0 hc_fn weights BEFORE PDL wait!
    float4 w_cur[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        w_cur[c] = ld_global_nc_f4(fn[c] + h_base + lane * 4);
    }

    if constexpr (kUsePDL) {
        pdl_wait();
    }

    // Monotonic per-row step counter (acquire-read after PDL wait, release-updated by winning CTA)
    const uint32_t step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;

    // Phase 0 + 1a: Fused 1-Shot Sentinel AR + exact hc_post (overlapped with R_in loads)
    float sq_local = 0.0f;
    if (tid < kArThr) {
        const int h_off = h_base + tid * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

        // 1. Load local partial (or fold deferred MoE finalize / FP32 zero + shared add!) and IMMEDIATELY fire NVLink P2P writes to peers
        uint4 local_u4;
        if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(
                p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else if constexpr (kDeferredMode == 1) {
            float local_acc[8];
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = f.x;
                    local_acc[2 * i + 1] = f.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
            }
            const int row_w = t * p.moe_weights_row_stride;
            const int row_p = t * p.moe_perm_row_stride;
            const int h_vec = h_off >> 3;
            if (p.moe_top_k == 8) {
                int pidx[8];
                float ew[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                    ew[e] = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                }
                uint4 r_u4[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] >= 0) {
                        const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                        r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    }
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] < 0) continue;
                    const float w = ew[e];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, w, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, w, local_acc[2 * i + 1]);
                    }
                }
            } else {
                for (int e = 0; e < p.moe_top_k; ++e) {
                    const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                    if (perm_idx < 0) continue;
                    const float w = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                    const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                    const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, w, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, w, local_acc[2 * i + 1]);
                    }
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else {
            local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
        const uint4 send_u4 = canon_u4(local_u4);

        if constexpr (kWorldSize == 2) {
            st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
        } else {
            // Cyclic zero-incast: peer (r+1) lane 0, (r+2) lane 1, (r+3) lane 2
            const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
        }

        // 2. OVERLAPPED WITH NVLINK FLIGHT (~1.5-2.0 us):
        //    (a) Re-arm quiescent slot (step + 2) & 3
        const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
        if constexpr (kWorldSize == 2) {
            st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
        } else {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
        }

        //    (b) Load prev_post, prev_comb, and 4-stream R_in[0..3] while packets fly!
        float post[4], comb[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
        #pragma unroll
        for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);

        const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
        uint4 rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
        }

        //    (c) Unpack local partial into FP32 accumulators
        float acc_x[8];
        const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(lb2[i]);
            acc_x[2 * i + 0] = f.x;
            acc_x[2 * i + 1] = f.y;
        }

        // 3. Lock-free poll on my_buf[slot] (fail-stop on %globaltimer deadline)
        if constexpr (kWorldSize == 2) {
            const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            uint4 r0 = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(r0)) {
                if (dl.expired(p.deadline_ns)) __trap();
                r0 = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, r0);
        } else {
            const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) {
                const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
                uint4 rp = ld_sys_u4(poll_ptr);
                PollDeadline dl;
                while (has_sentinel_u4(rp)) {
                    if (dl.expired(p.deadline_ns)) __trap();
                    rp = ld_sys_u4(poll_ptr);
                }
                acc_u4_fp32(acc_x, rp);
            }
        }

        // Round reduced x to BF16 to match standalone BF16 all-reduce bit-for-bit.
        const uint4 xv = pack_fp32_to_u4(acc_x);
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
        const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
        const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
        const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

        // 4. Exact FP32 hc_post + R_new global & SMEM store + sum_sq
        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xx = __bfloat1622float2(xp[k]);
                const float2 r0 = __bfloat1622float2(rp0[k]);
                const float2 r1 = __bfloat1622float2(rp1[k]);
                const float2 r2 = __bfloat1622float2(rp2[k]);
                const float2 r3 = __bfloat1622float2(rp3[k]);

                float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                op[k] = __floats2bfloat162_rn(ax, ay);
                const float2 rf = __bfloat1622float2(op[k]);
                sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
            }
            *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[c][tid * 8]) = out_u;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
    }
    if (lane == 0) smem_sq[warp] = sq_local;
    __syncthreads();

    // Phase 1b: Software-pipelined exact FP32 hc_fn dot (6 channels/warp!)
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int kTotalSteps = 4 * kDotIters;
    #pragma unroll
    for (int step_it = 0; step_it < kTotalSteps; ++step_it) {
        const int st = step_it / kDotIters;
        const int it = step_it - st * kDotIters;
        const int h_loc = it * 128 + lane * 4;
        const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][h_loc]);

        float4 w_nxt[6];
        if (step_it + 1 < kTotalSteps) {
            const int n_st = (step_it + 1) / kDotIters;
            const int n_it = (step_it + 1) - n_st * kDotIters;
            const int n_off = n_st * kHidden + h_base + n_it * 128 + lane * 4;
            #pragma unroll
            for (int c = 0; c < 6; ++c) w_nxt[c] = ld_global_nc_f4(fn[c] + n_off);
        }

        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
        const float2 f0 = __bfloat1622float2(rp[0]);
        const float2 f1 = __bfloat1622float2(rp[1]);
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            acc[c] = __fmaf_rn(w_cur[c].x, f0.x,
                     __fmaf_rn(w_cur[c].y, f0.y,
                     __fmaf_rn(w_cur[c].z, f1.x,
                     __fmaf_rn(w_cur[c].w, f1.y, acc[c]))));
        }

        if (step_it + 1 < kTotalSteps) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) w_cur[c] = w_nxt[c];
        }
    }

    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
        }
    }

    float* my_part = p.part_ws + (static_cast<int64_t>(t) * kSplitsK + s) * kPartStride;
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) my_part[warp + c * 4] = acc[c];
        if (warp == 0) {
            my_part[24] = __fadd_rn(__fadd_rn(smem_sq[0], smem_sq[1]), __fadd_rn(smem_sq[2], smem_sq[3]));
        }
    }

    __syncthreads();
    if (tid == 0) {
        is_last_cta = (atomic_add_acq_rel_gpu(p.tickets + t, 1u) == static_cast<uint32_t>(kSplitsK - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_cta) {
        return;
    }

    // Phase 2: 128 threads -> 4 uint4/thread (all 512 uint4s = 4096 BF16)
    const __nv_bfloat16* r_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
    uint4 r0[4], r1[4], r2[4], r3[4], nw[4];

    if (warp != 0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            r0[j] = ld_global_cg_u4(r_row + 0 * kHidden + vid * 8);
            r1[j] = ld_global_cg_u4(r_row + 1 * kHidden + vid * 8);
            r2[j] = ld_global_cg_u4(r_row + 2 * kHidden + vid * 8);
            r3[j] = ld_global_cg_u4(r_row + 3 * kHidden + vid * 8);
            nw[j] = *reinterpret_cast<const uint4*>(p.norm_weight + vid * 8);
        }
    } else {
        const int ch = (lane < kChannels) ? lane : 0;
        const float* base_p = p.part_ws + static_cast<int64_t>(t) * kSplitsK * kPartStride + ch;
        float sum_v = 0.0f;
        if constexpr (kSplitsK <= 16) {
            float v[kSplitsK];
            #pragma unroll
            for (int sp = 0; sp < kSplitsK; ++sp) v[sp] = ld_global_cg_f1(base_p + sp * kPartStride);
            #pragma unroll
            for (int sp = 0; sp < kSplitsK; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        } else {
            #pragma unroll
            for (int sp0 = 0; sp0 < kSplitsK; sp0 += 16) {
                float v[16];
                #pragma unroll
                for (int u = 0; u < 16; ++u) v[u] = ld_global_cg_f1(base_p + (sp0 + u) * kPartStride);
                #pragma unroll
                for (int u = 0; u < 16; ++u) sum_v = __fadd_rn(sum_v, v[u]);
            }
        }
        smem_mix[lane] = sum_v;
        __syncwarp();

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            r0[j] = ld_global_cg_u4(r_row + 0 * kHidden + vid * 8);
            r1[j] = ld_global_cg_u4(r_row + 1 * kHidden + vid * 8);
            r2[j] = ld_global_cg_u4(r_row + 2 * kHidden + vid * 8);
            r3[j] = ld_global_cg_u4(r_row + 3 * kHidden + vid * 8);
            nw[j] = *reinterpret_cast<const uint4*>(p.norm_weight + vid * 8);
        }

        const float pre = sinkhorn_16lane_core<kSinkhornIters>(
            lane & 15, smem_mix, p.hc_scale, p.hc_base,
            t, (lane < 16), p.next_post, p.next_comb,
            p.rms_eps, p.hc_eps, p.hc_post_mult);
        if (lane < 4) smem_pre[lane] = pre;
    }
    __syncthreads();

    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
        const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(b0[k]);
            const float2 f1 = __bfloat1622float2(b1[k]);
            const float2 f2 = __bfloat1622float2(b2[k]);
            const float2 f3 = __bfloat1622float2(b3[k]);

            float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
            float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
            const float2 cr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
            val[j][2 * k]     = cr.x;
            val[j][2 * k + 1] = cr.y;
            sum_sq = __fmaf_rn(cr.x, cr.x, sum_sq);
            sum_sq = __fmaf_rn(cr.y, cr.y, sum_sq);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
    }
    if (lane == 0) smem_sq[warp] = sum_sq;
    __syncthreads();

    float total = __fadd_rn(__fadd_rn(smem_sq[0], smem_sq[1]), __fadd_rn(smem_sq[2], smem_sq[3]));
    float mean, inv_rms;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
    asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

    __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int vid = tid + j * 128;
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(
                __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
        }
        *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
    }

    __syncthreads();
    if (tid == 0) {
        st_release_gpu_u32(p.tickets + t, 0u);
        st_release_gpu_u32(p.row_steps + t, step + 1u);
    }
    if constexpr (kUsePDL) {
        pdl_trigger();
    }
}

// ============================================================================
// KERNEL 2: Fused 1-Shot Rotating-Sentinel AR + (Optional Residual) + RMSNorm(4096)
// For Row-Parallel eh_proj -> draft input_layernorm AND draft o_proj/mlp hops!
// Grid = (M,), 256 threads = 8 warps, 2 uint4s (16 BF16) per thread = 4096.
// ============================================================================

struct ArRmsNormParams {
    const __nv_bfloat16* x_local;      // [M, 4096]
    const __nv_bfloat16* residual_in;  // [M, 4096] or nullptr
    const __nv_bfloat16* norm_weight;  // [4096]
    __nv_bfloat16* x_normed;           // [M, 4096]
    __nv_bfloat16* residual_out;       // [M, 4096] or nullptr (when residual_in != nullptr)
    uint4* my_buf;
    uint4* peer_buf[3];
    uint32_t* row_steps;               // [MAX_M]
    int64_t slot_stride_u4;
    int64_t lane_stride_u4;
    unsigned long long deadline_ns;
    float norm_eps;
};

template <int kWorldSize, bool kHasResidual, bool kUsePDL = true>
__global__ __launch_bounds__(256) void oneshot_ar_rmsnorm_kernel(
    const __grid_constant__ ArRmsNormParams p) {
    static_assert(kWorldSize == 2 || kWorldSize == 4);
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;     // 0..31
    const int t = blockIdx.x;      // 0..M-1

    __shared__ float smem_sq[8];

    // Prefetch norm_weight BEFORE PDL wait!
    uint4 nw0 = reinterpret_cast<const uint4*>(p.norm_weight)[tid];
    uint4 nw1 = reinterpret_cast<const uint4*>(p.norm_weight)[tid + 256];

    if constexpr (kUsePDL) {
        pdl_wait();
    }

    const uint32_t step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;

    const int64_t row_base = static_cast<int64_t>(t) * kRowVecs;
    const int64_t v0 = row_base + tid;
    const int64_t v1 = row_base + tid + 256;

    // 1. Load local partial and IMMEDIATELY fire NVLink P2P writes
    const uint4 loc0 = reinterpret_cast<const uint4*>(p.x_local)[v0];
    const uint4 loc1 = reinterpret_cast<const uint4*>(p.x_local)[v1];
    const uint4 s0 = canon_u4(loc0);
    const uint4 s1 = canon_u4(loc1);

    if constexpr (kWorldSize == 2) {
        const int64_t s_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        st_sys_u4(p.peer_buf[0] + s_off + v0, s0);
        st_sys_u4(p.peer_buf[0] + s_off + v1, s1);
    } else {
        const int64_t s_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        st_sys_u4(p.peer_buf[0] + s_off + 0 * p.lane_stride_u4 + v0, s0);
        st_sys_u4(p.peer_buf[0] + s_off + 0 * p.lane_stride_u4 + v1, s1);
        st_sys_u4(p.peer_buf[1] + s_off + 1 * p.lane_stride_u4 + v0, s0);
        st_sys_u4(p.peer_buf[1] + s_off + 1 * p.lane_stride_u4 + v1, s1);
        st_sys_u4(p.peer_buf[2] + s_off + 2 * p.lane_stride_u4 + v0, s0);
        st_sys_u4(p.peer_buf[2] + s_off + 2 * p.lane_stride_u4 + v1, s1);
    }

    // 2. OVERLAPPED WITH NVLINK FLIGHT: re-arm quiescent slot + load residual
    const uint4 sent = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
    if constexpr (kWorldSize == 2) {
        const int64_t c_off = static_cast<int64_t>(clear_slot) * p.slot_stride_u4;
        st_sys_u4(p.my_buf + c_off + v0, sent);
        st_sys_u4(p.my_buf + c_off + v1, sent);
    } else {
        const int64_t c_off = static_cast<int64_t>(clear_slot) * p.slot_stride_u4;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            st_sys_u4(p.my_buf + c_off + l * p.lane_stride_u4 + v0, sent);
            st_sys_u4(p.my_buf + c_off + l * p.lane_stride_u4 + v1, sent);
        }
    }

    uint4 res0, res1;
    if constexpr (kHasResidual) {
        res0 = reinterpret_cast<const uint4*>(p.residual_in)[v0];
        res1 = reinterpret_cast<const uint4*>(p.residual_in)[v1];
    }

    float a0[8], a1[8];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&loc0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&loc1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b0[i]);
        float2 f1 = __bfloat1622float2(b1[i]);
        a0[2 * i] = f0.x; a0[2 * i + 1] = f0.y;
        a1[2 * i] = f1.x; a1[2 * i + 1] = f1.y;
    }

    // 3. Poll peers and reduce (fail-stop on %globaltimer deadline)
    if constexpr (kWorldSize == 2) {
        const int64_t r_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        const uint4* ptr0 = p.my_buf + r_off + v0;
        uint4 p0 = ld_sys_u4(ptr0);
        PollDeadline dl0;
        while (has_sentinel_u4(p0)) {
            if (dl0.expired(p.deadline_ns)) __trap();
            p0 = ld_sys_u4(ptr0);
        }
        acc_u4_fp32(a0, p0);

        const uint4* ptr1 = p.my_buf + r_off + v1;
        uint4 p1 = ld_sys_u4(ptr1);
        PollDeadline dl1;
        while (has_sentinel_u4(p1)) {
            if (dl1.expired(p.deadline_ns)) __trap();
            p1 = ld_sys_u4(ptr1);
        }
        acc_u4_fp32(a1, p1);
    } else {
        const int64_t r_off = static_cast<int64_t>(slot) * p.slot_stride_u4;
        #pragma unroll
        for (int l = 0; l < 3; ++l) {
            const uint4* ptr0 = p.my_buf + r_off + l * p.lane_stride_u4 + v0;
            uint4 p0 = ld_sys_u4(ptr0);
            PollDeadline dl0;
            while (has_sentinel_u4(p0)) {
                if (dl0.expired(p.deadline_ns)) __trap();
                p0 = ld_sys_u4(ptr0);
            }
            acc_u4_fp32(a0, p0);

            const uint4* ptr1 = p.my_buf + r_off + l * p.lane_stride_u4 + v1;
            uint4 p1 = ld_sys_u4(ptr1);
            PollDeadline dl1;
            while (has_sentinel_u4(p1)) {
                if (dl1.expired(p.deadline_ns)) __trap();
                p1 = ld_sys_u4(ptr1);
            }
            acc_u4_fp32(a1, p1);
        }
    }

    // Round AR result to BF16 (matches standalone custom BF16 all-reduce semantics)
    uint4 red0 = pack_fp32_to_u4(a0);
    uint4 red1 = pack_fp32_to_u4(a1);

    if constexpr (kHasResidual) {
        // Add residual in FP32, round to BF16, write residual_out
        const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&red0);
        const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&red1);
        const __nv_bfloat162* r0p = reinterpret_cast<const __nv_bfloat162*>(&res0);
        const __nv_bfloat162* r1p = reinterpret_cast<const __nv_bfloat162*>(&res1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 fx0 = __bfloat1622float2(x0p[i]);
            float2 fr0 = __bfloat1622float2(r0p[i]);
            a0[2 * i] = fx0.x + fr0.x; a0[2 * i + 1] = fx0.y + fr0.y;
            float2 fx1 = __bfloat1622float2(x1p[i]);
            float2 fr1 = __bfloat1622float2(r1p[i]);
            a1[2 * i] = fx1.x + fr1.x; a1[2 * i + 1] = fx1.y + fr1.y;
        }
        red0 = pack_fp32_to_u4(a0);
        red1 = pack_fp32_to_u4(a1);
        reinterpret_cast<uint4*>(p.residual_out)[v0] = red0;
        reinterpret_cast<uint4*>(p.residual_out)[v1] = red1;
    }

    // RMSNorm(4096)
    float sq = 0.0f;
    const __nv_bfloat162* c0 = reinterpret_cast<const __nv_bfloat162*>(&red0);
    const __nv_bfloat162* c1 = reinterpret_cast<const __nv_bfloat162*>(&red1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(c0[i]);
        float2 f1 = __bfloat1622float2(c1[i]);
        a0[2 * i] = f0.x; a0[2 * i + 1] = f0.y;
        a1[2 * i] = f1.x; a1[2 * i + 1] = f1.y;
        sq = __fmaf_rn(f0.x, f0.x, __fmaf_rn(f0.y, f0.y, sq));
        sq = __fmaf_rn(f1.x, f1.x, __fmaf_rn(f1.y, f1.y, sq));
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, off));
    if (lane == 0) smem_sq[warp] = sq;
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total = __fadd_rn(total, smem_sq[w]);
    float mean, inv_rms;
    asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
    asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

    const __nv_bfloat162* w0 = reinterpret_cast<const __nv_bfloat162*>(&nw0);
    const __nv_bfloat162* w1 = reinterpret_cast<const __nv_bfloat162*>(&nw1);
    uint4 out0, out1;
    __nv_bfloat162* o0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* o1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(w0[i]);
        float2 fw1 = __bfloat1622float2(w1[i]);
        o0[i] = __floats2bfloat162_rn(a0[2 * i] * inv_rms * fw0.x, a0[2 * i + 1] * inv_rms * fw0.y);
        o1[i] = __floats2bfloat162_rn(a1[2 * i] * inv_rms * fw1.x, a1[2 * i + 1] * inv_rms * fw1.y);
    }
    reinterpret_cast<uint4*>(p.x_normed)[v0] = out0;
    reinterpret_cast<uint4*>(p.x_normed)[v1] = out1;

    __syncthreads();
    if (tid == 0) {
        st_release_gpu_u32(p.row_steps + t, step + 1u);
    }
    if constexpr (kUsePDL) {
        pdl_trigger();
    }
}

// ============================================================================
// Launch helpers (with optional PDL via cudaLaunchKernelEx)
// ============================================================================

template <int kWorldSize, int kSplitsK, bool kUsePDL, int kDeferredMode = 0>
inline cudaError_t launch_oneshot_ar_mhc_impl(const OneshotArMhcParams& p, cudaStream_t stream) {
    dim3 grid(kSplitsK, p.M, 1);
    dim3 block(128, 1, 1);
    if constexpr (kUsePDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, oneshot_ar_mhc_kernel<kWorldSize, kSplitsK, 20, true, kDeferredMode>, p);
    } else {
        oneshot_ar_mhc_kernel<kWorldSize, kSplitsK, 20, false, kDeferredMode><<<grid, block, 0, stream>>>(p);
        return cudaGetLastError();
    }
}

inline cudaError_t launch_oneshot_ar_mhc(
    const OneshotArMhcParams& p, int world_size, int splits_k, bool use_pdl, cudaStream_t stream, int deferred_mode = 0) {
#define DISPATCH_ONESHOT_MHC(W, SK) \
    if (world_size == W && splits_k == SK) { \
        if (deferred_mode == 2) \
            return use_pdl ? launch_oneshot_ar_mhc_impl<W, SK, true, 2>(p, stream) : launch_oneshot_ar_mhc_impl<W, SK, false, 2>(p, stream); \
        else if (deferred_mode == 1) \
            return use_pdl ? launch_oneshot_ar_mhc_impl<W, SK, true, 1>(p, stream) : launch_oneshot_ar_mhc_impl<W, SK, false, 1>(p, stream); \
        else \
            return use_pdl ? launch_oneshot_ar_mhc_impl<W, SK, true, 0>(p, stream) : launch_oneshot_ar_mhc_impl<W, SK, false, 0>(p, stream); \
    }
    DISPATCH_ONESHOT_MHC(2, 4)
    DISPATCH_ONESHOT_MHC(2, 8)
    DISPATCH_ONESHOT_MHC(2, 16)
    DISPATCH_ONESHOT_MHC(2, 32)
    DISPATCH_ONESHOT_MHC(4, 4)
    DISPATCH_ONESHOT_MHC(4, 8)
    DISPATCH_ONESHOT_MHC(4, 16)
    DISPATCH_ONESHOT_MHC(4, 32)
#undef DISPATCH_ONESHOT_MHC
    return cudaErrorInvalidValue;
}

template <int kWorldSize, bool kHasResidual, bool kUsePDL>
inline cudaError_t launch_ar_norm_impl(const ArRmsNormParams& p, int M, cudaStream_t stream) {
    dim3 grid(M, 1, 1);
    dim3 block(256, 1, 1);
    if constexpr (kUsePDL) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, oneshot_ar_rmsnorm_kernel<kWorldSize, kHasResidual, true>, p);
    } else {
        oneshot_ar_rmsnorm_kernel<kWorldSize, kHasResidual, false><<<grid, block, 0, stream>>>(p);
        return cudaGetLastError();
    }
}

inline cudaError_t launch_ar_rmsnorm(
    const ArRmsNormParams& p, int M, int world_size, bool has_residual, bool use_pdl, cudaStream_t stream) {
#define DISPATCH_ARN(W, RES) \
    if (world_size == W && has_residual == RES) \
        return use_pdl ? launch_ar_norm_impl<W, RES, true>(p, M, stream) : launch_ar_norm_impl<W, RES, false>(p, M, stream);
    DISPATCH_ARN(2, false)
    DISPATCH_ARN(2, true)
    DISPATCH_ARN(4, false)
    DISPATCH_ARN(4, true)
#undef DISPATCH_ARN
    return cudaErrorInvalidValue;
}


// ============================================================================
// KERNEL 3: cluster variant of KERNEL 1.
//
// Same math, same AR wire protocol (rotating -0.0 sentinel ring, same slots, same
// per-row step counter) and BIT-IDENTICAL outputs to KERNEL 1 at kSplitsK = 32
// (i.e. M <= 8 with the default split pick): every FP32 partial, every BF16
// rounding point and every summation order of KERNEL 1 is replicated.
//
// What changes is only *where* the work runs and how CTAs synchronize:
//   * one 16-CTA thread-block cluster per row; each CTA covers two of KERNEL 1's
//     128-element slices (256 threads: warps 0-3 = slice 0, warps 4-7 = slice 1,
//     each warp group replaying KERNEL 1's per-warp channel/lane mapping);
//   * ALL hc_fn weights for the CTA (6 ch x 4 streams x float4 per thread) are
//     loaded BEFORE griddepcontrol.wait (KERNEL 1 prefetched only 1 of 4 steps,
//     leaving 3 dependent L2/HBM round trips on the critical path);
//   * the split-K partials and R_new slices stay in shared memory; the global
//     part_ws write + acq_rel ticket atomic + last-CTA L2 re-reads of part_ws and
//     residual_out are replaced by one cluster barrier and DSMEM loads by CTA 0;
//   * optional (kEarlyTrigger): griddepcontrol.launch_dependents right after the
//     PDL wait, so the next kernel's launch/prologue overlaps this kernel (the
//     dependent still waits for this grid's completion + memory flush).
// ============================================================================

constexpr int kClCtas = 16;               // CTAs per row = cluster size (non-portable)
constexpr int kClSub = 2;                 // KERNEL-1 (kSplitsK = 32) slices per CTA
constexpr int kClSlice = kClSub * 128;    // 256 hidden elements per CTA
constexpr int kClThreads = 256;

__device__ __forceinline__ uint32_t smem_addr_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint32_t mapa_shared_cluster(uint32_t addr, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}

__device__ __forceinline__ float ld_dsmem_f32(uint32_t addr) {
    float v;
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_dsmem_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ void cluster_arrive_release() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait_acquire() {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}


// ---- DSMEM push primitives (st.async into a peer CTA's shared memory, completing on its mbarrier).
__device__ __forceinline__ void mbar_init_cta(uint32_t addr, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count) : "memory");
}
__device__ __forceinline__ void fence_mbar_init_cluster() {
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t addr, uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(tx) : "memory");
}
__device__ __forceinline__ bool mbar_try_wait_cluster(uint32_t addr, uint32_t parity) {
    uint32_t ok;
    asm volatile(
        "{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}"
        : "=r"(ok) : "r"(addr), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void st_async_u4(uint32_t dst, uint4 v, uint32_t mbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
                 ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async_f32(uint32_t dst, float v, uint32_t mbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
                 ::"r"(dst), "r"(__float_as_uint(v)), "r"(mbar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

// ---- Deferred-Sinkhorn split of sinkhorn_16lane_core (same instruction sequence, two halves).
// Head: rsqrt, pre, post and the comb logit c of lane (j = l16 >> 2, k = l16 & 3).
__device__ __forceinline__ float mhc_head_16lane(
    int l16, const float* __restrict__ mix_row, const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base, float rms_eps, float hc_eps, float hc_post_mult,
    float& post_out, float& c_out) {
    const int k = l16 & 3;
    const int j = l16 >> 2;
    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];
    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    const float s0 = __ldg(hc_scale + 0);
    const float s1 = __ldg(hc_scale + 1);
    const float s2 = __ldg(hc_scale + 2);
    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, __ldg(hc_base + k));
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);
    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, __ldg(hc_base + 4 + k));
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post_out = mul_f32(post, hc_post_mult);
    c_out = fma_rn(mul_f32(a_comb, rsqrt_s), s2, __ldg(hc_base + 8 + j * 4 + k));
    return pre;
}

// Parallel tail (HOIST): mhc_head_16lane with hc_scale[0..2], hc_base[k], hc_base[4 + k], hc_base[8 + 4j + k] already in
// registers (same instruction sequence and values).
__device__ __forceinline__ float mhc_head_16lane_h(
    int l16, const float* __restrict__ mix_row, float s0, float s1, float s2, float bk, float b4k, float bjk,
    float rms_eps, float hc_eps, float hc_post_mult, float& post_out, float& c_out) {
    const int k = l16 & 3;
    const int j = l16 >> 2;
    const float sq     = mix_row[24];
    const float a_pre  = mix_row[k];
    const float a_post = mix_row[4 + k];
    const float a_comb = mix_row[8 + j * 4 + k];
    constexpr float kInvK = 1.0f / static_cast<float>(kDimK);
    constexpr float kNegLog2e = -1.44269502162933349609375f;
    const float rsqrt_s = div_full(1.0f, sqrt_approx_ftz(fma_rn(kInvK, sq, rms_eps)));
    float x_pre = fma_rn(mul_f32(a_pre, rsqrt_s), s0, bk);
    const float pre = add_f32(div_full(1.0f, add_f32(ex2_approx(mul_f32(x_pre, kNegLog2e)), 1.0f)), hc_eps);
    float x_post = fma_rn(mul_f32(a_post, rsqrt_s), s1, b4k);
    float post = div_full(1.0f, add_f32(ex2_approx(mul_f32(x_post, kNegLog2e)), 1.0f));
    post_out = mul_f32(post, hc_post_mult);
    c_out = fma_rn(mul_f32(a_comb, rsqrt_s), s2, bjk);
    return pre;
}

// Parallel tail (SPLITR): one output stream c of R_new for 8 elements (warp 0's expression, stream by stream).
__device__ __forceinline__ uint4 armhc_rnew_stream(uint4 xv, const uint4 rv[4], float post_c, float c0, float c1,
                                                   float c2, float c3) {
    const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
    const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
    const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
    const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);
    uint4 out_u;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 xx = __bfloat1622float2(xp[k]);
        const float2 r0 = __bfloat1622float2(rp0[k]);
        const float2 r1 = __bfloat1622float2(rp1[k]);
        const float2 r2 = __bfloat1622float2(rp2[k]);
        const float2 r3 = __bfloat1622float2(rp3[k]);
        float ax = __fmaf_rn(post_c, xx.x, __fmul_rn(c0, r0.x));
        float ay = __fmaf_rn(post_c, xx.y, __fmul_rn(c0, r0.y));
        ax = __fmaf_rn(c1, r1.x, ax);
        ay = __fmaf_rn(c1, r1.y, ay);
        ax = __fmaf_rn(c2, r2.x, ax);
        ay = __fmaf_rn(c2, r2.y, ay);
        ax = __fmaf_rn(c3, r3.x, ax);
        ay = __fmaf_rn(c3, r3.y, ay);
        op[k] = __floats2bfloat162_rn(ax, ay);
    }
    return out_u;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(addr), "r"(val) : "memory");
}

// Tail: row softmax + Sinkhorn on the 16-lane layout (all 32 lanes must call it: full-mask shuffles,
// lanes 16-31 mirror 0-15).
template <int kSinkhornIters>
__device__ __forceinline__ float sinkhorn_tail_16lane(float c, float hc_eps) {
    constexpr float kLog2e = 1.44269502162933349609375f;
    float m = max_f32(c, bfly(c, 2));
    m = max_f32(m, bfly(m, 1));
    c = ex2_approx(mul_f32(sub_f32(c, m), kLog2e));
    float t = add_f32(c, bfly(c, 2));
    t = add_f32(t, bfly(t, 1));
    c = add_f32(div_full(c, t), hc_eps);
    t = add_f32(c, bfly(c, 8));
    t = add_f32(t, bfly(t, 4));
    c = div_full(c, add_f32(t, hc_eps));
    #pragma unroll 1
    for (int it = 1; it < kSinkhornIters; ++it) {
        t = add_f32(c, bfly(c, 2));
        t = add_f32(t, bfly(t, 1));
        c = div_full(c, add_f32(t, hc_eps));
        t = add_f32(c, bfly(c, 8));
        t = add_f32(t, bfly(t, 4));
        c = div_full(c, add_f32(t, hc_eps));
    }
    return c;
}

// finalize_raw_comb: raw [M,16] logits -> Sinkhorn comb [M,16] (grid M, 32 threads).
__global__ void finalize_raw_comb_kernel(const float* __restrict__ raw, float* __restrict__ out, float hc_eps) {
    const int t = blockIdx.x;
    const int l16 = threadIdx.x & 15;
    float c = raw[static_cast<int64_t>(t) * 16 + l16];
    c = sinkhorn_tail_16lane<20>(c, hc_eps);
    if (threadIdx.x < 16) out[static_cast<int64_t>(t) * 16 + l16] = c;
}

// kTail: 0 = cluster barrier #1, then CTA 0 pulls the partials + R_new over DSMEM;
//        1 = PUSH tail (bit-identical to 0): every CTA st.async-pushes its R_new slice (warp 0, as soon as it is
//            computed) and its dot/sq partials into CTA 0's shared memory on one mbarrier; CTA 0 waits on
//            that mbarrier instead of cluster barrier #1 and reads everything locally. Same values, same
//            summation order, same thread mapping on CTA 0's tail.
// kXFirst (with kTail 1): warp 0 issues its local-partial loads before the row_steps acquire load (one L2
//        round trip off the AR send path; same values).
// kParallelTail (with kTail 1 + kXFirst): shortens the chain after the exchange; bit-identical to the plain
//        PUSH + XFIRST kernel. Four parts:
//   HOIST:  CTA 0 warp 0 loads hc_scale / hc_base for the mHC head before griddepcontrol.wait;
//   ESTEP:  CTA 0 writes row_steps[t] = step + 1 (relaxed) right after its mbarrier wait instead of a
//           st.release after the x_normed stores (the next reader is the next boundary, which only reads it
//           after the grid-completion flush of this one; every CTA of the row read it before its pushes);
//   SPLITR: R_new's 4 output streams on 4 warps (0, 2, 3, 5) instead of warp 0 alone; every warp replays
//           the per-lane sum-of-squares FMA chain from smem_r afterwards (same order, same values);
//   T256:   the CTA-0 combine + RMSNorm on 256 threads (thread t + 128 takes vids j = 2, 3 of thread t and
//           hands its bf16 values to thread t, which continues the same sequential FMA chain).
template <int kWorldSize, int kSinkhornIters, int kDeferredMode, bool kEarlyTrigger, int kTail = 0,
          bool kXFirst = false, bool kParallelTail = false>
__global__ __launch_bounds__(kClThreads, 1) void oneshot_ar_mhc_cluster_kernel(
    const __grid_constant__ OneshotArMhcParams p) {
    static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8);
    static_assert(kTail == 0 || kTail == 1);
    static_assert(!kXFirst || kTail == 1, "XFIRST needs the PUSH tail");
    static_assert(!kParallelTail || kXFirst, "the parallel tail needs the PUSH + XFIRST kernel");
    constexpr bool kHoist = kParallelTail;
    constexpr bool kEStep = kParallelTail;
    constexpr bool kSplitR = kParallelTail;
    constexpr bool kT256 = kParallelTail;
    const int tid = threadIdx.x;   // 0..255
    const int warp = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int cr = blockIdx.x;     // == %cluster_ctarank (cluster spans x)
    const int t = blockIdx.y;      // row
    const int sub = warp >> 2;     // KERNEL-1 slice within this CTA (dot phase)
    const int wq = warp & 3;       // KERNEL-1 warp index (dot phase)
    const int h_base_w = (cr * kClSub + sub) * 128;

    __shared__ __align__(128) __nv_bfloat16 smem_r[4][kClSlice];
    __shared__ float smem_part[kClSub][32];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ float smem_nsq[4];
    __shared__ float smem_comb[16];
    // PUSH tail buffers on CTA 0: R_new of all 16 CTAs [owner][stream][lane] + partials [cr][sub][ch].
    constexpr int kRecvR = (kTail == 1) ? kClCtas * 4 * 32 : 1;
    constexpr int kRecvP = (kTail == 1) ? kClCtas * kClSub * 32 : 1;
    __shared__ __align__(16) uint4 smem_recv_r[kRecvR];
    __shared__ __align__(16) float smem_recv_p[kRecvP];
    __shared__ __align__(8) unsigned long long smem_mbar[1];
    __shared__ __align__(16) uint4 smem_xv[kSplitR ? 32 : 1];     // SPLITR: x (bf16) per lane
    __shared__ __align__(16) uint4 smem_hi[kT256 ? 128 * 2 : 1];  // T256: high-half combine values
    // CTA 0 expects 16 x (R_new 2048 B + 50 partials x 4 B).
    constexpr uint32_t kTxPart = static_cast<uint32_t>(kClCtas * (kClSub * kChannels) * 4);
    constexpr uint32_t kTx0 = static_cast<uint32_t>(kClCtas * 4 * 32 * 16) + kTxPart;
    const uint32_t mbar0 = smem_addr_u32(&smem_mbar[0]);
    if constexpr (kTail == 1) {
        if (tid == 0 && cr == 0) {
            mbar_init_cta(mbar0, 1);
            fence_mbar_init_cluster();
            mbar_arrive_expect_tx(mbar0, kTx0);
        }
        __syncwarp();
        // Phase A: the mbarrier init/expect is visible cluster-wide before any peer pushes (waited after PDL).
        cluster_arrive_release();
    }

    // ---- Prologue (before PDL wait): ALL static weights this CTA needs.
    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) fn[c] = p.hc_fn + static_cast<int64_t>(wq + c * 4) * kDimK;
    float4 w[4][6];
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
    }
    uint4 nw[4];
    if constexpr (kT256) {
        // thread tl + 128 * h holds vids tl + 128 * (2h + {0, 1})
        if (cr == 0) {
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj)
                nw[jj] = reinterpret_cast<const uint4*>(p.norm_weight)[(tid & 127) + ((tid >> 7) * 2 + jj) * 128];
        }
    } else if (cr == 0 && tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) nw[j] = reinterpret_cast<const uint4*>(p.norm_weight)[tid + j * 128];
    }
    // HOIST: static mHC head parameters of lane (j = l16 >> 2, k = l16 & 3), loaded before the PDL wait.
    float hz_s0 = 0.f, hz_s1 = 0.f, hz_s2 = 0.f, hz_bk = 0.f, hz_b4k = 0.f, hz_bjk = 0.f;
    if constexpr (kHoist) {
        if (cr == 0 && warp == 0) {
            const int l16 = lane & 15;
            hz_s0 = __ldg(p.hc_scale + 0);
            hz_s1 = __ldg(p.hc_scale + 1);
            hz_s2 = __ldg(p.hc_scale + 2);
            hz_bk = __ldg(p.hc_base + (l16 & 3));
            hz_b4k = __ldg(p.hc_base + 4 + (l16 & 3));
            hz_bjk = __ldg(p.hc_base + 8 + (l16 >> 2) * 4 + (l16 & 3));
        }
    }

    pdl_wait();
    if constexpr (kEarlyTrigger) pdl_trigger();
    // ESTEP: CTA 0 warp 7 reads row t's step itself (no writer of row_steps[t] runs before its own store).
    uint32_t step_w7 = 0u;
    if constexpr (kEStep) {
        if (cr == 0 && tid == 224) step_w7 = ld_acquire_gpu_u32(p.row_steps + t);
    }
    if constexpr (kTail == 1) cluster_wait_acquire();
    // Push targets: CTA 0's buffers.
    const uint32_t recv_r0 = (kTail == 1) ? mapa_shared_cluster(smem_addr_u32(&smem_recv_r[0]), 0u) : 0u;
    const uint32_t recv_p0 = (kTail == 1) ? mapa_shared_cluster(smem_addr_u32(&smem_recv_p[0]), 0u) : 0u;
    const uint32_t mbar0_c0 = (kTail == 1) ? mapa_shared_cluster(mbar0, 0u) : 0u;

    // kXFirst: warp 0 loads row_steps after its local partial. Other threads do not use step on the kTail 1 path.
    uint32_t step = kXFirst ? 0u : ld_acquire_gpu_u32(p.row_steps + t);
    uint32_t slot = step & 3u;
    uint32_t clear_slot = (step + 2u) & 3u;

    // Deferred Sinkhorn of the previous boundary (warp 1, overlapped with warp 0's AR).
    if (p.comb_in_raw && warp == 1) {
        const float craw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
        const float cfin = sinkhorn_tail_16lane<kSinkhornIters>(craw, p.hc_eps);
        if (lane < 16) smem_comb[lane] = cfin;
        asm volatile("bar.arrive 1, 64;" ::: "memory");
    }

    // ---- Phase 0 + 1a (warp 0: lanes 0-15 = slice 0, 16-31 = slice 1; KERNEL 1's tid < 16 work).
    if (warp == 0) {
        float sq_local = 0.0f;
        const int h_off = cr * kClSlice + lane * 8;
        const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

        uint4 local_u4;
        if constexpr (kDeferredMode == 2) {
            float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
            float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
            float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            fp32_ptr[0] = z4;
            fp32_ptr[1] = z4;
            float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 sf = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else if constexpr (kDeferredMode == 1) {
            float local_acc[8];
            if (kWorldSize != 8 && p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = f.x;
                    local_acc[2 * i + 1] = f.y;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
            }
            const int row_w = t * p.moe_weights_row_stride;
            const int row_p = t * p.moe_perm_row_stride;
            const int h_vec = h_off >> 3;
            if (p.moe_top_k == 8) {
                int pidx[8];
                float ew[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                    ew[e] = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                }
                uint4 r_u4[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] >= 0) {
                        const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                        r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    }
                }
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (pidx[e] < 0) continue;
                    const float wt = ew[e];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            } else {
                for (int e = 0; e < p.moe_top_k; ++e) {
                    const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                    if (perm_idx < 0) continue;
                    const float wt = p.moe_weights_fp32
                        ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                        : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                    const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                    const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(r2[i]);
                        local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                        local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                    }
                }
            }
            if constexpr (kWorldSize == 8) {
                // Stock TP8 (compute_deferred_moe_u4) order: routed experts first, then + shared.
                if (p.moe_shared != nullptr) {
                    const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(s2[i]);
                        local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], f.x);
                        local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], f.y);
                    }
                }
            }
            local_u4 = pack_fp32_to_u4(local_acc);
        } else {
            local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
        }
        if constexpr (kXFirst) {
            step = ld_acquire_gpu_u32(p.row_steps + t);
            slot = step & 3u;
            clear_slot = (step + 2u) & 3u;
        }
        const uint4 send_u4 = canon_u4(local_u4);

        if constexpr (kWorldSize == 8) {
            // TP8 (2 trays, MNNVL fabric ring [4 slots][8 lanes][max_m][512]): lane = sender rank, as the
            // stock oneshot_mnnvl_tp8 ring. One NVSwitch multicast store (or 7 unicast stores).
            const int64_t my_lane_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off +
                                        static_cast<int64_t>(p.rank) * p.lane_stride_u4;
            if (p.mc_buf != nullptr) {
                multimem_st_sys_u4(p.mc_buf + my_lane_off, send_u4);
            } else {
                #pragma unroll
                for (int d = 1; d < 8; ++d) st_sys_u4(p.peer8[(p.rank + d) & 7] + my_lane_off, send_u4);
            }
        } else if constexpr (kWorldSize == 2) {
            st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
        } else {
            const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
            st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
        }

        const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
        if constexpr (kWorldSize == 8) {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (p.mc_buf == nullptr && r == p.rank) continue;
                st_sys_u4(p.my_buf + clr_base + static_cast<int64_t>(r) * p.lane_stride_u4, sent_u4);
            }
        } else if constexpr (kWorldSize == 2) {
            st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
        } else {
            const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
            st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
            st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
        }

        float post[4], comb[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
        if (!p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
        }

        const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
        uint4 rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);

        float acc_x[8];
        if constexpr (kWorldSize == 8) {
            // Stock TP8 order: FP32 sum from 0 in absolute rank order 0..7 (own partial at p.rank):
            // bit-identical across ranks and to oneshot_tp8_ar_mhc_kernel's AR.
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc_x[i] = 0.0f;
            const int64_t slot_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
#ifdef ARMHC_PARALLEL_POLL
            // Parallel poll: issue the 7 lane loads at once, then re-poll only the lanes still holding the
            // sentinel, instead of one dependent L2 round trip per lane. Same values, same rank-order sum.
            uint4 rq[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (r != p.rank) rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
                else rq[r] = local_u4;
            }
            parallel_poll_wait<8>(rq, p.my_buf + slot_off, p.lane_stride_u4, 0xffu & ~(1u << p.rank), p.deadline_ns);
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc_u4_fp32(acc_x, rq[r]);
#else
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 rp;
                if (r == p.rank) {
                    rp = local_u4;
                } else {
                    const uint4* poll_ptr = p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4;
                    rp = ld_sys_u4(poll_ptr);
                    PollDeadline dl;
                    while (has_sentinel_u4(rp)) {
                        if (dl.expired(p.deadline_ns)) __trap();
                        rp = ld_sys_u4(poll_ptr);
                    }
                }
                acc_u4_fp32(acc_x, rp);
            }
#endif
        } else {
        const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(lb2[i]);
            acc_x[2 * i + 0] = f.x;
            acc_x[2 * i + 1] = f.y;
        }
        }

        if constexpr (kWorldSize == 8) {
        } else if constexpr (kWorldSize == 2) {
            const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
            uint4 r0 = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(r0)) {
                if (dl.expired(p.deadline_ns)) __trap();
                r0 = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, r0);
        } else {
            const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
#ifdef ARMHC_PARALLEL_POLL
            // Parallel poll (see the kWorldSize == 8 branch): same values, same lane-order sum.
            uint4 rq[3];
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) rq[lane_id] = ld_sys_u4(p.my_buf + recv_base + lane_id * p.lane_stride_u4);
            parallel_poll_wait<3>(rq, p.my_buf + recv_base, p.lane_stride_u4, 0x7u, p.deadline_ns);
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) acc_u4_fp32(acc_x, rq[lane_id]);
#else
            #pragma unroll
            for (int lane_id = 0; lane_id < 3; ++lane_id) {
                const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
                uint4 rp = ld_sys_u4(poll_ptr);
                PollDeadline dl;
                while (has_sentinel_u4(rp)) {
                    if (dl.expired(p.deadline_ns)) __trap();
                    rp = ld_sys_u4(poll_ptr);
                }
                acc_u4_fp32(acc_x, rp);
            }
#endif
        }
        if (p.comb_in_raw) {
            asm volatile("bar.sync 1, 64;" ::: "memory");
            #pragma unroll
            for (int i = 0; i < 16; ++i) comb[i] = smem_comb[i];
        }

        const uint4 xv = pack_fp32_to_u4(acc_x);
        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        if constexpr (kSplitR) {
            // SPLITR: hand x to the stream-1..3 warps (2, 3, 5), then stream 0 here. The sum of squares follows
            // after the block barrier (from smem_r).
            smem_xv[lane] = xv;
            asm volatile("bar.arrive 2, 128;" ::: "memory");
            const uint4 out_u = armhc_rnew_stream(xv, rv, post[0], comb[0], comb[4], comb[8], comb[12]);
            *reinterpret_cast<uint4*>(r_out_row + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[0][lane * 8]) = out_u;
            st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + 0) * 32 + lane) * 16), out_u, mbar0_c0);
        } else {
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
        const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
        const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
        const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xx = __bfloat1622float2(xp[k]);
                const float2 r0 = __bfloat1622float2(rp0[k]);
                const float2 r1 = __bfloat1622float2(rp1[k]);
                const float2 r2 = __bfloat1622float2(rp2[k]);
                const float2 r3 = __bfloat1622float2(rp3[k]);

                float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
                float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
                ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
                ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
                ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
                ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
                ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
                ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

                op[k] = __floats2bfloat162_rn(ax, ay);
                const float2 rf = __bfloat1622float2(op[k]);
                sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
                sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
            }
            *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
            *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
            if constexpr (kTail == 1) {
                st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + c) * 32 + lane) * 16), out_u, mbar0_c0);
            }
        }

        // KERNEL 1 reduced 32 lanes of which 16..31 held +0.0 (xor 16 is an exact no-op for
        // sums of squares), then xor 8,4,2,1: the same tree within each 16-lane half.
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
        }
        // KERNEL 1: (sq_w0 + 0) + (0 + 0) == sq_w0.
        if ((lane & 15) == 0) smem_part[lane >> 4][24] = sq_local;
        if constexpr (kTail == 1) {
            if ((lane & 15) == 0) {
                st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + (lane >> 4)) * 32 + 24) * 4), sq_local,
                             mbar0_c0);
            }
        }
        }  // !kSplitR (R_new streams + sum of squares)
    } else if (kSplitR && (warp == 2 || warp == 3 || warp == 5)) {
        // SPLITR stream warps: stream c = 1 (warp 2), 2 (warp 3), 3 (warp 5) of the 8 elements of each lane.
        const int c = (warp == 2) ? 1 : (warp == 3) ? 2 : 3;
        const int h_off = cr * kClSlice + lane * 8;
        const float post_c = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + c);
        float cm[4];
        if (!p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) cm[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i * 4 + c);
        }
        const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
        uint4 rv[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);
        asm volatile("bar.sync 2, 128;" ::: "memory");
        if (p.comb_in_raw) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) cm[i] = smem_comb[i * 4 + c];
        }
        const uint4 xv = smem_xv[lane];
        const uint4 out_u = armhc_rnew_stream(xv, rv, post_c, cm[0], cm[1], cm[2], cm[3]);
        __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
        *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
        *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
        st_async_u4(recv_r0 + static_cast<uint32_t>(((cr * 4 + c) * 32 + lane) * 16), out_u, mbar0_c0);
    }
    __syncthreads();
    // SPLITR: replay warp 0's per-lane sum-of-squares chain (stream-major, element pairs, as the warp-0 loop
    // above) from smem_r; pushed after the dot partials.
    float sqz = 0.0f;
    if constexpr (kSplitR) {
        // computed by every warp (warp-uniform straight-line code, so the compiler can interleave it with the dot);
        // only warp 0's value is pushed.
        {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 u = *reinterpret_cast<const uint4*>(&smem_r[c][lane * 8]);
                const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 rf = __bfloat1622float2(op[k]);
                    sqz = __fmaf_rn(rf.x, rf.x, sqz);
                    sqz = __fmaf_rn(rf.y, rf.y, sqz);
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) sqz = __fadd_rn(sqz, __shfl_xor_sync(0xffffffffu, sqz, off));
        }
    }

    // ---- Phase 1b: hc_fn dot, weights already in registers (KERNEL 1, kDotIters = 1).
    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[st][sub * 128 + lane * 4]);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
        const float2 f0 = __bfloat1622float2(rp[0]);
        const float2 f1 = __bfloat1622float2(rp[1]);
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            acc[c] = __fmaf_rn(w[st][c].x, f0.x,
                     __fmaf_rn(w[st][c].y, f0.y,
                     __fmaf_rn(w[st][c].z, f1.x,
                     __fmaf_rn(w[st][c].w, f1.y, acc[c]))));
        }
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
        }
    }
    if constexpr (kTail == 1) {
        // Lane c < 6 pushes channel wq + 4c of slice (cr, sub) to CTA 0 (all lanes hold the butterfly total).
        float pv = acc[0];
        #pragma unroll
        for (int c = 1; c < 6; ++c) pv = (lane == c) ? acc[c] : pv;
        if (lane < 6) {
            st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + sub) * 32 + wq + lane * 4) * 4), pv,
                         mbar0_c0);
        }
        if constexpr (kSplitR) {
            if (warp == 0 && (lane & 15) == 0) {
                st_async_f32(recv_p0 + static_cast<uint32_t>(((cr * kClSub + (lane >> 4)) * 32 + 24) * 4), sqz,
                             mbar0_c0);
            }
        }
    }
    if constexpr (kTail == 1) {
        if (cr != 0) {
            // Phase B: stay resident until CTA 0 has received every push.
            cluster_arrive_release();
            cluster_wait_acquire();
            return;
        }
        {
            PollDeadline dl;
            while (!mbar_try_wait_cluster(mbar0, 0u)) {
                if (dl.expired(p.deadline_ns)) __trap();
            }
        }
        cluster_arrive_relaxed();  // phase B: peers may exit (CTA 0 waits for it at its end)
        if constexpr (kEStep) {
            // ESTEP: mbar0 complete => every CTA of the row read row_steps[t] before its pushes.
            if (tid == 224) st_relaxed_gpu_u32(p.row_steps + t, step_w7 + 1u);
        }
    } else {
    if (lane == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) smem_part[sub][wq + c * 4] = acc[c];
    }

    // ---- Cluster barrier #1: partials + R_new slices of all 16 CTAs visible cluster-wide.
    cluster_arrive_release();
    cluster_wait_acquire();
    if (cr != 0) {
        // Keep this CTA's shared memory alive until CTA 0 has read it (barrier #2).
        cluster_arrive_release();
        cluster_wait_acquire();
        return;
    }
    }

    // ---- Phase 2 (CTA 0 only): KERNEL 1's last-CTA tail, fed from DSMEM (kTail 1: from local pushes).
    const uint32_t part_addr = smem_addr_u32(&smem_part[0][0]);
    const uint32_t r_addr = smem_addr_u32(&smem_r[0][0]);
    uint4 r0[4], r1[4], r2[4], r3[4];
    if (warp == 0) {
        const int ch = (lane < kChannels) ? lane : 0;
        float v[32];
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) {
            if constexpr (kTail == 1) {
                v[sp] = smem_recv_p[sp * 32 + ch];
            } else {
                v[sp] = ld_dsmem_f32(mapa_shared_cluster(
                    part_addr + static_cast<uint32_t>(((sp & 1) * 32 + ch) * 4), static_cast<uint32_t>(sp >> 1)));
            }
        }
        float sum_v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        smem_mix[lane] = sum_v;
        __syncwarp();
    }
    if constexpr (kT256) {
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int vid = (tid & 127) + ((tid >> 7) * 2 + jj) * 128;
            const int rb = (vid >> 5) * 4 * 32 + (vid & 31);
            r0[jj] = smem_recv_r[rb + 0 * 32];
            r1[jj] = smem_recv_r[rb + 1 * 32];
            r2[jj] = smem_recv_r[rb + 2 * 32];
            r3[jj] = smem_recv_r[rb + 3 * 32];
        }
    } else if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const uint32_t owner = static_cast<uint32_t>(vid >> 5);          // (vid * 8) / 256
            const uint32_t loc_b = static_cast<uint32_t>((vid & 31) * 16);    // byte offset in a stream row
            if constexpr (kTail == 1) {
                const int rb = static_cast<int>(owner) * 4 * 32 + (vid & 31);
                r0[j] = smem_recv_r[rb + 0 * 32];
                r1[j] = smem_recv_r[rb + 1 * 32];
                r2[j] = smem_recv_r[rb + 2 * 32];
                r3[j] = smem_recv_r[rb + 3 * 32];
            } else {
                const uint32_t base = mapa_shared_cluster(r_addr, owner);
                r0[j] = ld_dsmem_u4(base + 0 * kClSlice * 2 + loc_b);
                r1[j] = ld_dsmem_u4(base + 1 * kClSlice * 2 + loc_b);
                r2[j] = ld_dsmem_u4(base + 2 * kClSlice * 2 + loc_b);
                r3[j] = ld_dsmem_u4(base + 3 * kClSlice * 2 + loc_b);
            }
        }
    }
    if (warp == 0) {
        float pre;
        if (p.comb_out_raw) {
            float post_v, c_v;
            if constexpr (kHoist) {
                pre = mhc_head_16lane_h(lane & 15, smem_mix, hz_s0, hz_s1, hz_s2, hz_bk, hz_b4k, hz_bjk, p.rms_eps,
                                        p.hc_eps, p.hc_post_mult, post_v, c_v);
            } else {
                pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps, p.hc_eps,
                                      p.hc_post_mult, post_v, c_v);
            }
            if (lane < 16) {
                if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post_v;
                p.next_comb[static_cast<int64_t>(t) * 16 + lane] = c_v;
            }
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base, t, (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
        if (lane < 4) smem_pre[lane] = pre;
    }
    __syncthreads();

    if constexpr (kT256) {
        // T256: thread tl (< 128) holds vids j = 0, 1 of the 128-thread tail's thread tl, thread tl + 128 its j = 2, 3.
        const float q0 = smem_pre[0], q1 = smem_pre[1], q2 = smem_pre[2], q3 = smem_pre[3];
        const int tl = tid & 127;
        const bool hi = tid >= 128;
        float vh[2][8];
        uint4 hb[2];
        float ssq = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[jj]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[jj]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[jj]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[jj]);
            __nv_bfloat162* hp = reinterpret_cast<__nv_bfloat162*>(&hb[jj]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(q3, f3.x, __fmaf_rn(q2, f2.x, __fmaf_rn(q1, f1.x, __fmul_rn(q0, f0.x))));
                float cy = __fmaf_rn(q3, f3.y, __fmaf_rn(q2, f2.y, __fmaf_rn(q1, f1.y, __fmul_rn(q0, f0.y))));
                const __nv_bfloat162 cb = __floats2bfloat162_rn(cx, cy);
                hp[k] = cb;
                const float2 crr = __bfloat1622float2(cb);
                vh[jj][2 * k]     = crr.x;
                vh[jj][2 * k + 1] = crr.y;
                ssq = __fmaf_rn(crr.x, crr.x, ssq);
                ssq = __fmaf_rn(crr.y, crr.y, ssq);
            }
        }
        if (hi) {
            smem_hi[tl * 2 + 0] = hb[0];
            smem_hi[tl * 2 + 1] = hb[1];
            asm volatile("bar.arrive 3, 256;" ::: "memory");
        } else {
            asm volatile("bar.sync 3, 256;" ::: "memory");
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const uint4 u = smem_hi[tl * 2 + jj];
                const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 crr = __bfloat1622float2(hp[k]);
                    ssq = __fmaf_rn(crr.x, crr.x, ssq);
                    ssq = __fmaf_rn(crr.y, crr.y, ssq);
                }
            }
        }
        if (!hi) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ssq = __fadd_rn(ssq, __shfl_xor_sync(0xffffffffu, ssq, off));
            if (lane == 0) smem_nsq[warp] = ssq;
        }
        __syncthreads();
        {
            float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
            float mean, inv_rms;
            asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
            asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
            asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));
            __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
            #pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int vid = tl + ((tid >> 7) * 2 + jj) * 128;
                const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[jj]);
                uint4 out_u;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 wf = __bfloat1622float2(wp[k]);
                    op[k] = __floats2bfloat162_rn(
                        __fmul_rn(__fmul_rn(vh[jj][2 * k],     inv_rms), wf.x),
                        __fmul_rn(__fmul_rn(vh[jj][2 * k + 1], inv_rms), wf.y));
                }
                *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
            }
        }
    } else {
    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
                float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
                const float2 crr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
                val[j][2 * k]     = crr.x;
                val[j][2 * k + 1] = crr.y;
                sum_sq = __fmaf_rn(crr.x, crr.x, sum_sq);
                sum_sq = __fmaf_rn(crr.y, crr.y, sum_sq);
            }
        }
    }
    // All DSMEM values are consumed: release the other 15 CTAs (kTail 1 released them after its mbarrier).
    if constexpr (kTail == 0) cluster_arrive_release();

    if (tid < 128) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
        }
        if (lane == 0) smem_nsq[warp] = sum_sq;
    }
    __syncthreads();

    if (tid < 128) {
        float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
        float mean, inv_rms;
        asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
        asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

        __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(
                    __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                    __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
            }
            *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
        }
    }

    }
    if constexpr (!kEStep) {
        __syncthreads();
        if (tid == 0) {
            // Every CTA of this row read row_steps[t] before cluster barrier #1.
            st_release_gpu_u32(p.row_steps + t, step + 1u);
        }
    }
    if constexpr (!kEarlyTrigger) pdl_trigger();
    cluster_wait_acquire();
}

template <int kWorldSize, int kDeferredMode, bool kEarlyTrigger, int kTail = 0, bool kXFirst = false,
          bool kParallelTail = false>
inline cudaError_t set_cluster_attr() {
    return cudaFuncSetAttribute(
        oneshot_ar_mhc_cluster_kernel<kWorldSize, 20, kDeferredMode, kEarlyTrigger, kTail, kXFirst, kParallelTail>,
        cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

template <int kWorldSize, int kDeferredMode, bool kEarlyTrigger, int kTail = 0, bool kXFirst = false,
          bool kParallelTail = false>
inline cudaError_t launch_cluster_impl(const OneshotArMhcParams& p, cudaStream_t stream) {
    auto kern = oneshot_ar_mhc_cluster_kernel<kWorldSize, 20, kDeferredMode, kEarlyTrigger, kTail, kXFirst,
                                              kParallelTail>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, p.M, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = kClCtas;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kern, p);
}


// Cluster flags (set_ar_mhc_cluster_mode / the SGLANG_NVIDIA_MEGA_ARMHC_* env): bit1 early PDL trigger,
// bit2 PUSH tail (kTail 1), bit9 XFIRST (with bit1 + bit2), bit10 parallel tail (with bit1 + bit2 + bit9;
// world size 4 and 8). Every variant is bit-identical to KERNEL 1 at splits_k 32.
constexpr int kClFlagEarlyPdl = 2;
constexpr int kClFlagPushTail = 4;
constexpr int kClFlagXFirst = 512;
constexpr int kClFlagParallelTail = 1024;

// The parallel tail is built for world size 4 and 8 only.
template <int W, int D>
inline cudaError_t launch_cluster_parallel_tail(const OneshotArMhcParams& p, cudaStream_t stream) {
    if constexpr (W == 2) {
        return cudaErrorInvalidValue;
    } else {
        return launch_cluster_impl<W, D, true, 1, true, true>(p, stream);
    }
}

inline cudaError_t launch_oneshot_ar_mhc_cluster(
    const OneshotArMhcParams& p, int world_size, int flags, cudaStream_t stream, int deferred_mode) {
    const bool early = (flags & kClFlagEarlyPdl) != 0;
    const bool push = (flags & kClFlagPushTail) != 0;
    const bool xfirst = early && push && (flags & kClFlagXFirst) != 0;
    const bool par_tail = xfirst && (flags & kClFlagParallelTail) != 0;
#define CL_DISPATCH_F(W, D)                                                              \
    if (par_tail) return launch_cluster_parallel_tail<W, D>(p, stream);                  \
    if (xfirst) return launch_cluster_impl<W, D, true, 1, true>(p, stream);              \
    if (push) {                                                                          \
        return early ? launch_cluster_impl<W, D, true, 1>(p, stream)                     \
                     : launch_cluster_impl<W, D, false, 1>(p, stream);                   \
    }                                                                                    \
    return early ? launch_cluster_impl<W, D, true>(p, stream)                            \
                 : launch_cluster_impl<W, D, false>(p, stream);
#define CL_DISPATCH_W(W)                                                                 \
    if (world_size == W) {                                                               \
        if (deferred_mode == 2) { CL_DISPATCH_F(W, 2) }                                  \
        else if (deferred_mode == 1) { CL_DISPATCH_F(W, 1) }                             \
        else { CL_DISPATCH_F(W, 0) }                                                     \
    }
    CL_DISPATCH_W(2)
    CL_DISPATCH_W(4)
#undef CL_DISPATCH_W
#undef CL_DISPATCH_F
    if (world_size == 8) {  // TP8: early PDL required
#define CL8_D(D)                                                                 \
        if (!early) return cudaErrorInvalidValue;                                \
        if (par_tail) return launch_cluster_parallel_tail<8, D>(p, stream);      \
        if (xfirst) return launch_cluster_impl<8, D, true, 1, true>(p, stream);  \
        if (push) return launch_cluster_impl<8, D, true, 1>(p, stream);          \
        return launch_cluster_impl<8, D, true>(p, stream);
        if (deferred_mode == 2) { CL8_D(2) }
        else if (deferred_mode == 1) { CL8_D(1) }
        else { CL8_D(0) }
#undef CL8_D
    }
    return cudaErrorInvalidValue;
}

// Sets the non-portable cluster-size attribute on every instantiation (call OUTSIDE graph
// capture) and returns the max active 16-CTA clusters (0 => the cluster path is unusable).
template <int W, int D>
inline cudaError_t set_cluster_attr_wd() {
    cudaError_t e;
    if ((e = set_cluster_attr<W, D, false>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, true>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, false, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<W, D, true, 1>()) != cudaSuccess) return e;
    if constexpr (W != 2) {
        if ((e = set_cluster_attr<W, D, true, 1, true, true>()) != cudaSuccess) return e;
    }
    return set_cluster_attr<W, D, true, 1, true>();
}

template <int D>
inline cudaError_t set_cluster_attr_w8() {
    cudaError_t e;
    if ((e = set_cluster_attr<8, D, true>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<8, D, true, 1>()) != cudaSuccess) return e;
    if ((e = set_cluster_attr<8, D, true, 1, true, true>()) != cudaSuccess) return e;
    return set_cluster_attr<8, D, true, 1, true>();
}

inline int prepare_cluster_path(int world_size) {
    if (world_size == 8) {  // TP8: the early-PDL variants only
        cudaError_t e8 = set_cluster_attr_w8<0>();
        if (e8 == cudaSuccess) e8 = set_cluster_attr_w8<1>();
        if (e8 == cudaSuccess) e8 = set_cluster_attr_w8<2>();
        if (e8 != cudaSuccess) { cudaGetLastError(); return 0; }
        auto kern8 = oneshot_ar_mhc_cluster_kernel<8, 20, 2, true, 1, true>;
        cudaLaunchConfig_t cfg8{};
        cfg8.gridDim = dim3(kClCtas, 8, 1);
        cfg8.blockDim = dim3(kClThreads, 1, 1);
        cudaLaunchAttribute attr8[1];
        attr8[0].id = cudaLaunchAttributeClusterDimension;
        attr8[0].val.clusterDim.x = kClCtas;
        attr8[0].val.clusterDim.y = 1;
        attr8[0].val.clusterDim.z = 1;
        cfg8.attrs = attr8;
        cfg8.numAttrs = 1;
        int n8 = 0;
        if (cudaOccupancyMaxActiveClusters(&n8, kern8, &cfg8) != cudaSuccess) { cudaGetLastError(); return 0; }
        return n8;
    }
    cudaError_t e = (world_size == 2)
        ? ((set_cluster_attr_wd<2, 0>() == cudaSuccess && set_cluster_attr_wd<2, 1>() == cudaSuccess)
               ? set_cluster_attr_wd<2, 2>() : cudaErrorInvalidValue)
        : ((set_cluster_attr_wd<4, 0>() == cudaSuccess && set_cluster_attr_wd<4, 1>() == cudaSuccess)
               ? set_cluster_attr_wd<4, 2>() : cudaErrorInvalidValue);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    auto kern = (world_size == 2) ? oneshot_ar_mhc_cluster_kernel<2, 20, 2, false>
                                  : oneshot_ar_mhc_cluster_kernel<4, 20, 2, false>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, 8, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = kClCtas;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int n = 0;
    if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

// ============================================================================
// KERNEL 3R: multi-row cluster AR+mHC, RPC = 2..4 rows per 16-CTA cluster.
//
// For 7 < M <= RPC x (co-resident clusters): M = 12/18 (TP4 MTP-5 B=2/3 verify), 10/15 (MTP-4).
// Bit-identical to KERNEL 3 (RPC = 1) launched on the same rows: every per-row FP32 op, BF16 rounding
// point and summation order is KERNEL 3's; only where the rows run changes:
//   * warp r (r < RPC) runs row (tb + r)'s KERNEL-3 warp-0 phase (local partial, push, poll, hc_post,
//     R_new, sum of squares) - the same code, one warp per row, all rows' AR in flight together;
//   * the deferred Sinkhorn of row r's previous comb runs on warp 4 + r (named barrier 2 + r), not warp 1;
//   * the hc_fn dot loops over the RPC rows with the same registers of hc_fn (loaded once per CTA);
//   * CTA r of the cluster runs row (tb + r)'s KERNEL-3 CTA-0 tail (DSMEM split-K sum, Sinkhorn, pre,
//     RMSNorm, row_steps release). The early PDL trigger and XFIRST are runtime flags here.
// ============================================================================
template <int kWorldSize, int kDeferredMode>
__device__ __forceinline__ void cluster_ar_row(
    const OneshotArMhcParams& p, int t, int cr, int lane, uint32_t step, int fin_bar,
    __nv_bfloat16 (*smem_r)[kClSlice], float (*smem_part)[32], const float* smem_comb, bool xfirst = false) {
    float sq_local = 0.0f;
    const int h_off = cr * kClSlice + lane * 8;
    const int64_t vec_off = static_cast<int64_t>(t) * kRowVecs + (h_off >> 3);

    uint4 local_u4;
    if constexpr (kDeferredMode == 2) {
        float4* fp32_ptr = reinterpret_cast<float4*>(p.moe_fp32 + static_cast<int64_t>(t) * kHidden + h_off);
        float4 f0 = ld_global_cg_f4(fp32_ptr + 0);
        float4 f1 = ld_global_cg_f4(fp32_ptr + 1);
        const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        fp32_ptr[0] = z4;
        fp32_ptr[1] = z4;
        float local_acc[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        if (p.moe_shared != nullptr) {
            const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 sf = __bfloat1622float2(s2[i]);
                local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], sf.x);
                local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], sf.y);
            }
        }
        local_u4 = pack_fp32_to_u4(local_acc);
    } else if constexpr (kDeferredMode == 1) {
        float local_acc[8];
        if (kWorldSize != 8 && p.moe_shared != nullptr) {
            const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(s2[i]);
                local_acc[2 * i + 0] = f.x;
                local_acc[2 * i + 1] = f.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) local_acc[i] = 0.0f;
        }
        const int row_w = t * p.moe_weights_row_stride;
        const int row_p = t * p.moe_perm_row_stride;
        const int h_vec = h_off >> 3;
        if (p.moe_top_k == 8) {
            int pidx[8];
            float ew[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                pidx[e] = __ldg(p.moe_perm_idx + row_p + e);
                ew[e] = p.moe_weights_fp32
                    ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                    : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
            }
            uint4 r_u4[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (pidx[e] >= 0) {
                    const int64_t r_vec_off = static_cast<int64_t>(pidx[e]) * kRowVecs + h_vec;
                    r_u4[e] = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                }
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                if (pidx[e] < 0) continue;
                const float wt = ew[e];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4[e]);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(r2[i]);
                    local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                    local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                }
            }
        } else {
            for (int e = 0; e < p.moe_top_k; ++e) {
                const int perm_idx = __ldg(p.moe_perm_idx + row_p + e);
                if (perm_idx < 0) continue;
                const float wt = p.moe_weights_fp32
                    ? __ldg(reinterpret_cast<const float*>(p.moe_weights) + row_w + e)
                    : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p.moe_weights) + row_w + e));
                const int64_t r_vec_off = static_cast<int64_t>(perm_idx) * kRowVecs + h_vec;
                const uint4 r_u4 = reinterpret_cast<const uint4*>(p.moe_routed)[r_vec_off];
                const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(r2[i]);
                    local_acc[2 * i + 0] = __fmaf_rn(f.x, wt, local_acc[2 * i + 0]);
                    local_acc[2 * i + 1] = __fmaf_rn(f.y, wt, local_acc[2 * i + 1]);
                }
            }
        }
        if constexpr (kWorldSize == 8) {
            // As KERNEL 3 at TP8: stock TP8 order: routed experts first, then + shared.
            if (p.moe_shared != nullptr) {
                const uint4 sh_u4 = reinterpret_cast<const uint4*>(p.moe_shared)[vec_off];
                const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sh_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(s2[i]);
                    local_acc[2 * i + 0] = add_f32(local_acc[2 * i + 0], f.x);
                    local_acc[2 * i + 1] = add_f32(local_acc[2 * i + 1], f.y);
                }
            }
        }
        local_u4 = pack_fp32_to_u4(local_acc);
    } else {
        local_u4 = reinterpret_cast<const uint4*>(p.x_local)[vec_off];
    }
    // XFIRST (cl_flags bit9): the row_steps acquire load follows the local-partial loads (same values).
    if (xfirst) step = ld_acquire_gpu_u32(p.row_steps + t);
    const uint32_t slot = step & 3u;
    const uint32_t clear_slot = (step + 2u) & 3u;
    const uint4 send_u4 = canon_u4(local_u4);

    if constexpr (kWorldSize == 8) {
        // TP8 MNNVL ring (as KERNEL 3): lane = sender rank; one multicast store or 7 unicast stores.
        const int64_t my_lane_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off +
                                    static_cast<int64_t>(p.rank) * p.lane_stride_u4;
        if (p.mc_buf != nullptr) {
            multimem_st_sys_u4(p.mc_buf + my_lane_off, send_u4);
        } else {
            #pragma unroll
            for (int d = 1; d < 8; ++d) st_sys_u4(p.peer8[(p.rank + d) & 7] + my_lane_off, send_u4);
        }
    } else if constexpr (kWorldSize == 2) {
        st_sys_u4(p.peer_buf[0] + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off, send_u4);
    } else {
        const int64_t base_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.peer_buf[0] + base_off + 0 * p.lane_stride_u4, send_u4);
        st_sys_u4(p.peer_buf[1] + base_off + 1 * p.lane_stride_u4, send_u4);
        st_sys_u4(p.peer_buf[2] + base_off + 2 * p.lane_stride_u4, send_u4);
    }

    const uint4 sent_u4 = make_uint4(kSentU32, kSentU32, kSentU32, kSentU32);
    if constexpr (kWorldSize == 8) {
        const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (p.mc_buf == nullptr && r == p.rank) continue;
            st_sys_u4(p.my_buf + clr_base + static_cast<int64_t>(r) * p.lane_stride_u4, sent_u4);
        }
    } else if constexpr (kWorldSize == 2) {
        st_sys_u4(p.my_buf + static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off, sent_u4);
    } else {
        const int64_t clr_base = static_cast<int64_t>(clear_slot) * p.slot_stride_u4 + vec_off;
        st_sys_u4(p.my_buf + clr_base + 0 * p.lane_stride_u4, sent_u4);
        st_sys_u4(p.my_buf + clr_base + 1 * p.lane_stride_u4, sent_u4);
        st_sys_u4(p.my_buf + clr_base + 2 * p.lane_stride_u4, sent_u4);
    }

    float post[4], comb[16];
    #pragma unroll
    for (int i = 0; i < 4; ++i) post[i] = __ldg(p.prev_post + static_cast<int64_t>(t) * 4 + i);
    if (!p.comb_in_raw) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) comb[i] = __ldg(p.prev_comb + static_cast<int64_t>(t) * 16 + i);
    }

    const __nv_bfloat16* r_in_row = p.residual + static_cast<int64_t>(t) * kDimK;
    uint4 rv[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) rv[r] = *reinterpret_cast<const uint4*>(r_in_row + r * kHidden + h_off);

    float acc_x[8];
    if constexpr (kWorldSize == 8) {
        // As KERNEL 3 at TP8, with every lane load in flight: FP32 sum from 0 in absolute rank order 0..7 (own partial at
        // p.rank), bit-identical to the RPC=1 cluster kernel and to the stock TP8 AR; all 7 lane loads in flight.
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc_x[i] = 0.0f;
        const int64_t slot_off = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        uint4 rq[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r != p.rank) rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
            else rq[r] = local_u4;
        }
#ifdef ARMHC_PARALLEL_POLL
        parallel_poll_wait<8>(rq, p.my_buf + slot_off, p.lane_stride_u4, 0xffu & ~(1u << p.rank), p.deadline_ns);
#else
        {
            PollDeadline dl;
            bool pend = true;
            while (pend) {
                pend = false;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r != p.rank && has_sentinel_u4(rq[r])) {
                        rq[r] = ld_sys_u4(p.my_buf + slot_off + static_cast<int64_t>(r) * p.lane_stride_u4);
                        pend = true;
                    }
                }
                if (pend && dl.expired(p.deadline_ns)) __trap();
            }
        }
#endif
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_u4_fp32(acc_x, rq[r]);
    } else {
    const __nv_bfloat162* lb2 = reinterpret_cast<const __nv_bfloat162*>(&local_u4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(lb2[i]);
        acc_x[2 * i + 0] = f.x;
        acc_x[2 * i + 1] = f.y;
    }

    if constexpr (kWorldSize == 2) {
        const uint4* poll_ptr = p.my_buf + static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        uint4 r0 = ld_sys_u4(poll_ptr);
        PollDeadline dl;
        while (has_sentinel_u4(r0)) {
            if (dl.expired(p.deadline_ns)) __trap();
            r0 = ld_sys_u4(poll_ptr);
        }
        acc_u4_fp32(acc_x, r0);
    } else {
        const int64_t recv_base = static_cast<int64_t>(slot) * p.slot_stride_u4 + vec_off;
        #pragma unroll
        for (int lane_id = 0; lane_id < 3; ++lane_id) {
            const uint4* poll_ptr = p.my_buf + recv_base + lane_id * p.lane_stride_u4;
            uint4 rp = ld_sys_u4(poll_ptr);
            PollDeadline dl;
            while (has_sentinel_u4(rp)) {
                if (dl.expired(p.deadline_ns)) __trap();
                rp = ld_sys_u4(poll_ptr);
            }
            acc_u4_fp32(acc_x, rp);
        }
    }
    }  // kWorldSize != 8
    if (p.comb_in_raw) {
        asm volatile("bar.sync %0, 64;" :: "r"(fin_bar) : "memory");
        #pragma unroll
        for (int i = 0; i < 16; ++i) comb[i] = smem_comb[i];
    }

    const uint4 xv = pack_fp32_to_u4(acc_x);
    const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* rp0 = reinterpret_cast<const __nv_bfloat162*>(&rv[0]);
    const __nv_bfloat162* rp1 = reinterpret_cast<const __nv_bfloat162*>(&rv[1]);
    const __nv_bfloat162* rp2 = reinterpret_cast<const __nv_bfloat162*>(&rv[2]);
    const __nv_bfloat162* rp3 = reinterpret_cast<const __nv_bfloat162*>(&rv[3]);

    __nv_bfloat16* r_out_row = p.residual_out + static_cast<int64_t>(t) * kDimK;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        uint4 out_u;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xx = __bfloat1622float2(xp[k]);
            const float2 r0 = __bfloat1622float2(rp0[k]);
            const float2 r1 = __bfloat1622float2(rp1[k]);
            const float2 r2 = __bfloat1622float2(rp2[k]);
            const float2 r3 = __bfloat1622float2(rp3[k]);

            float ax = __fmaf_rn(post[c], xx.x, __fmul_rn(comb[0 * 4 + c], r0.x));
            float ay = __fmaf_rn(post[c], xx.y, __fmul_rn(comb[0 * 4 + c], r0.y));
            ax = __fmaf_rn(comb[1 * 4 + c], r1.x, ax);
            ay = __fmaf_rn(comb[1 * 4 + c], r1.y, ay);
            ax = __fmaf_rn(comb[2 * 4 + c], r2.x, ax);
            ay = __fmaf_rn(comb[2 * 4 + c], r2.y, ay);
            ax = __fmaf_rn(comb[3 * 4 + c], r3.x, ax);
            ay = __fmaf_rn(comb[3 * 4 + c], r3.y, ay);

            op[k] = __floats2bfloat162_rn(ax, ay);
            const float2 rf = __bfloat1622float2(op[k]);
            sq_local = __fmaf_rn(rf.x, rf.x, sq_local);
            sq_local = __fmaf_rn(rf.y, rf.y, sq_local);
        }
        *reinterpret_cast<uint4*>(r_out_row + c * kHidden + h_off) = out_u;
        *reinterpret_cast<uint4*>(&smem_r[c][lane * 8]) = out_u;
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        sq_local = __fadd_rn(sq_local, __shfl_xor_sync(0xffffffffu, sq_local, off));
    }
    if ((lane & 15) == 0) smem_part[lane >> 4][24] = sq_local;
}

template <int kWorldSize, int kSinkhornIters, int kDeferredMode, int kRpc>
__global__ __launch_bounds__(kClThreads, 1) void oneshot_ar_mhc_cluster_rpc_kernel(
    const __grid_constant__ OneshotArMhcParams p, int cl_flags) {
    static_assert(kWorldSize == 2 || kWorldSize == 4 || kWorldSize == 8);
    static_assert(kRpc >= 2 && kRpc <= 4, "AR warps 0..RPC-1, finalize warps 4..4+RPC-1");
    const bool early_trigger = (cl_flags & 2) != 0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cr = blockIdx.x;
    const int tb = blockIdx.y * kRpc;  // first row of this cluster
    const int sub = warp >> 2;
    const int wq = warp & 3;
    const int h_base_w = (cr * kClSub + sub) * 128;

    __shared__ __align__(128) __nv_bfloat16 smem_r[kRpc][4][kClSlice];
    __shared__ float smem_part[kRpc][kClSub][32];
    __shared__ float smem_mix[32];
    __shared__ float smem_pre[4];
    __shared__ float smem_nsq[4];
    __shared__ float smem_comb[kRpc][16];

    const float* fn[6];
    #pragma unroll
    for (int c = 0; c < 6; ++c) fn[c] = p.hc_fn + static_cast<int64_t>(wq + c * 4) * kDimK;
    float4 w[4][6];
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) w[st][c] = ld_global_nc_f4(fn[c] + st * kHidden + h_base_w + lane * 4);
    }
    const bool tail_cta = (cr < kRpc) && (tb + cr < p.M);
    uint4 nw[4];
    if (tail_cta && tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) nw[j] = reinterpret_cast<const uint4*>(p.norm_weight)[tid + j * 128];
    }

    pdl_wait();
    if (early_trigger) pdl_trigger();

    // Row of this warp's AR (warp r) / deferred finalize (warp 4 + r).
    const int r_w = (warp < kRpc) ? warp : ((warp >= 4 && warp < 4 + kRpc) ? warp - 4 : -1);
    const bool w_valid = r_w >= 0 && (tb + r_w) < p.M;
    if (w_valid && warp >= 4 && p.comb_in_raw) {
        const int t = tb + r_w;
        const float craw = p.prev_comb[static_cast<int64_t>(t) * 16 + (lane & 15)];
        const float cfin = sinkhorn_tail_16lane<kSinkhornIters>(craw, p.hc_eps);
        if (lane < 16) smem_comb[r_w][lane] = cfin;
        asm volatile("bar.arrive %0, 64;" :: "r"(2 + r_w) : "memory");
    }
    if (w_valid && warp < 4) {
        const int t = tb + r_w;
        const bool xfirst = (cl_flags & 512) != 0;
        const uint32_t step = xfirst ? 0u : ld_acquire_gpu_u32(p.row_steps + t);
        cluster_ar_row<kWorldSize, kDeferredMode>(p, t, cr, lane, step, 2 + r_w, smem_r[r_w], smem_part[r_w],
                                                  smem_comb[r_w], xfirst);
    }
    // The tail row's step, read before cluster barrier #1 like every other CTA's read.
    const uint32_t step_t = tail_cta ? ld_acquire_gpu_u32(p.row_steps + tb + cr) : 0u;
    __syncthreads();

    // ---- hc_fn dot per row (KERNEL 3 Phase 1b), same hc_fn registers for every row.
    #pragma unroll
    for (int rr = 0; rr < kRpc; ++rr) {
        if (tb + rr >= p.M) break;
        float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            const uint2 ru = *reinterpret_cast<const uint2*>(&smem_r[rr][st][sub * 128 + lane * 4]);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ru);
            const float2 f0 = __bfloat1622float2(rp[0]);
            const float2 f1 = __bfloat1622float2(rp[1]);
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                acc[c] = __fmaf_rn(w[st][c].x, f0.x,
                         __fmaf_rn(w[st][c].y, f0.y,
                         __fmaf_rn(w[st][c].z, f1.x,
                         __fmaf_rn(w[st][c].w, f1.y, acc[c]))));
            }
        }
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[c] = __fadd_rn(acc[c], __shfl_xor_sync(0xffffffffu, acc[c], off));
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) smem_part[rr][sub][wq + c * 4] = acc[c];
        }
    }

    // ---- Cluster barrier #1.
    cluster_arrive_release();
    cluster_wait_acquire();
    if (!tail_cta) {
        cluster_arrive_release();
        cluster_wait_acquire();
        return;
    }

    // ---- Tail of row t = tb + cr (KERNEL 3's CTA-0 tail, fed from row cr's DSMEM slices).
    const int t = tb + cr;
    const uint32_t part_addr = smem_addr_u32(&smem_part[cr][0][0]);
    const uint32_t r_addr = smem_addr_u32(&smem_r[cr][0][0]);
    uint4 r0[4], r1[4], r2[4], r3[4];
    if (warp == 0) {
        const int ch = (lane < kChannels) ? lane : 0;
        float v[32];
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) {
            v[sp] = ld_dsmem_f32(mapa_shared_cluster(
                part_addr + static_cast<uint32_t>(((sp & 1) * 32 + ch) * 4), static_cast<uint32_t>(sp >> 1)));
        }
        float sum_v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 32; ++sp) sum_v = __fadd_rn(sum_v, v[sp]);
        smem_mix[lane] = sum_v;
        __syncwarp();
    }
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const uint32_t owner = static_cast<uint32_t>(vid >> 5);
            const uint32_t loc_b = static_cast<uint32_t>((vid & 31) * 16);
            const uint32_t base = mapa_shared_cluster(r_addr, owner);
            r0[j] = ld_dsmem_u4(base + 0 * kClSlice * 2 + loc_b);
            r1[j] = ld_dsmem_u4(base + 1 * kClSlice * 2 + loc_b);
            r2[j] = ld_dsmem_u4(base + 2 * kClSlice * 2 + loc_b);
            r3[j] = ld_dsmem_u4(base + 3 * kClSlice * 2 + loc_b);
        }
    }
    if (warp == 0) {
        float pre;
        if (p.comb_out_raw) {
            float post_v, c_v;
            pre = mhc_head_16lane(lane & 15, smem_mix, p.hc_scale, p.hc_base, p.rms_eps, p.hc_eps,
                                  p.hc_post_mult, post_v, c_v);
            if (lane < 16) {
                if (lane < 4) p.next_post[static_cast<int64_t>(t) * 4 + lane] = post_v;
                p.next_comb[static_cast<int64_t>(t) * 16 + lane] = c_v;
            }
        } else {
            pre = sinkhorn_16lane_core<kSinkhornIters>(
                lane & 15, smem_mix, p.hc_scale, p.hc_base, t, (lane < 16), p.next_post, p.next_comb,
                p.rms_eps, p.hc_eps, p.hc_post_mult);
        }
        if (lane < 4) smem_pre[lane] = pre;
    }
    __syncthreads();

    const float p0 = smem_pre[0], p1 = smem_pre[1], p2 = smem_pre[2], p3 = smem_pre[3];
    float val[4][8];
    float sum_sq = 0.0f;
    if (tid < 128) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0[j]);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1[j]);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&r2[j]);
            const __nv_bfloat162* b3 = reinterpret_cast<const __nv_bfloat162*>(&r3[j]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(b0[k]);
                const float2 f1 = __bfloat1622float2(b1[k]);
                const float2 f2 = __bfloat1622float2(b2[k]);
                const float2 f3 = __bfloat1622float2(b3[k]);
                float cx = __fmaf_rn(p3, f3.x, __fmaf_rn(p2, f2.x, __fmaf_rn(p1, f1.x, __fmul_rn(p0, f0.x))));
                float cy = __fmaf_rn(p3, f3.y, __fmaf_rn(p2, f2.y, __fmaf_rn(p1, f1.y, __fmul_rn(p0, f0.y))));
                const float2 crr = __bfloat1622float2(__floats2bfloat162_rn(cx, cy));
                val[j][2 * k]     = crr.x;
                val[j][2 * k + 1] = crr.y;
                sum_sq = __fmaf_rn(crr.x, crr.x, sum_sq);
                sum_sq = __fmaf_rn(crr.y, crr.y, sum_sq);
            }
        }
    }
    cluster_arrive_release();

    if (tid < 128) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(0xffffffffu, sum_sq, off));
        }
        if (lane == 0) smem_nsq[warp] = sum_sq;
    }
    __syncthreads();

    if (tid < 128) {
        float total = __fadd_rn(__fadd_rn(smem_nsq[0], smem_nsq[1]), __fadd_rn(smem_nsq[2], smem_nsq[3]));
        float mean, inv_rms;
        asm("div.full.f32 %0, %1, %2;" : "=f"(mean) : "f"(total), "f"(4096.0f));
        asm("add.f32 %0, %1, %2;" : "=f"(mean) : "f"(mean), "f"(p.norm_eps));
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(inv_rms) : "f"(mean));

        __nv_bfloat16* y_row = p.x_normed + static_cast<int64_t>(t) * kHidden;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int vid = tid + j * 128;
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&nw[j]);
            uint4 out_u;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(
                    __fmul_rn(__fmul_rn(val[j][2 * k],     inv_rms), wf.x),
                    __fmul_rn(__fmul_rn(val[j][2 * k + 1], inv_rms), wf.y));
            }
            *reinterpret_cast<uint4*>(y_row + vid * 8) = out_u;
        }
    }

    __syncthreads();
    if (tid == 0) {
        // Every CTA's AR warp for row t read row_steps[t] before cluster barrier #1.
        st_release_gpu_u32(p.row_steps + t, step_t + 1u);
    }
    if (!early_trigger) pdl_trigger();
    cluster_wait_acquire();
}

template <int kWorldSize, int kDeferredMode, int kRpc>
inline cudaError_t launch_cluster_rpc_impl(const OneshotArMhcParams& p, int flags, cudaStream_t stream) {
    auto kern = oneshot_ar_mhc_cluster_rpc_kernel<kWorldSize, 20, kDeferredMode, kRpc>;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(kClCtas, (p.M + kRpc - 1) / kRpc, 1);
    cfg.blockDim = dim3(kClThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    attr[1].id = cudaLaunchAttributeClusterDimension;
    attr[1].val.clusterDim.x = kClCtas;
    attr[1].val.clusterDim.y = 1;
    attr[1].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kern, p, flags);
}

// flags: kClFlagEarlyPdl, kClFlagXFirst (see launch_oneshot_ar_mhc_cluster). rpc in 2..4.
inline cudaError_t launch_oneshot_ar_mhc_cluster_rpc(
    const OneshotArMhcParams& p, int world_size, int flags, int rpc, cudaStream_t stream, int deferred_mode) {
#define CLR_R(W, D)                                                                       \
    switch (rpc) {                                                                        \
        case 2: return launch_cluster_rpc_impl<W, D, 2>(p, flags, stream);                \
        case 3: return launch_cluster_rpc_impl<W, D, 3>(p, flags, stream);                \
        case 4: return launch_cluster_rpc_impl<W, D, 4>(p, flags, stream);                \
        default: return cudaErrorInvalidValue;                                            \
    }
#define CLR_W(W)                                                                          \
    if (world_size == W) {                                                                \
        if (deferred_mode == 2) { CLR_R(W, 2) }                                           \
        else if (deferred_mode == 1) { CLR_R(W, 1) }                                      \
        else { CLR_R(W, 0) }                                                              \
    }
    CLR_W(2)
    CLR_W(4)
    CLR_W(8)
#undef CLR_W
#undef CLR_R
    return cudaErrorInvalidValue;
}

template <int W, int D>
inline cudaError_t set_cluster_rpc_attr_wd() {
    cudaError_t e;
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<W, 20, D, 2>,
                                  cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
    if ((e = cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<W, 20, D, 3>,
                                  cudaFuncAttributeNonPortableClusterSizeAllowed, 1)) != cudaSuccess) return e;
    return cudaFuncSetAttribute(oneshot_ar_mhc_cluster_rpc_kernel<W, 20, D, 4>,
                                cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
}

// Sets the cluster attribute on every RPC instantiation (OUTSIDE graph capture); returns the max active
// 16-CTA clusters of the heaviest instantiation (RPC 4, mode 1), 0 => the RPC path is unusable.
inline int prepare_cluster_rpc_path(int world_size) {
    cudaError_t e = (world_size == 2)
        ? ((set_cluster_rpc_attr_wd<2, 0>() == cudaSuccess && set_cluster_rpc_attr_wd<2, 1>() == cudaSuccess)
               ? set_cluster_rpc_attr_wd<2, 2>() : cudaErrorInvalidValue)
        : (world_size == 8)
        ? ((set_cluster_rpc_attr_wd<8, 0>() == cudaSuccess && set_cluster_rpc_attr_wd<8, 1>() == cudaSuccess)
               ? set_cluster_rpc_attr_wd<8, 2>() : cudaErrorInvalidValue)
        : ((set_cluster_rpc_attr_wd<4, 0>() == cudaSuccess && set_cluster_rpc_attr_wd<4, 1>() == cudaSuccess)
               ? set_cluster_rpc_attr_wd<4, 2>() : cudaErrorInvalidValue);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    int best = 1 << 30;
    for (int which = 0; which < 3; ++which) {
        auto kern = (world_size == 2)
            ? (which == 0 ? oneshot_ar_mhc_cluster_rpc_kernel<2, 20, 1, 4>
                          : (which == 1 ? oneshot_ar_mhc_cluster_rpc_kernel<2, 20, 2, 4>
                                        : oneshot_ar_mhc_cluster_rpc_kernel<2, 20, 0, 4>))
            : (world_size == 8)
            ? (which == 0 ? oneshot_ar_mhc_cluster_rpc_kernel<8, 20, 1, 4>
                          : (which == 1 ? oneshot_ar_mhc_cluster_rpc_kernel<8, 20, 2, 4>
                                        : oneshot_ar_mhc_cluster_rpc_kernel<8, 20, 0, 4>))
            : (which == 0 ? oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 1, 4>
                          : (which == 1 ? oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 2, 4>
                                        : oneshot_ar_mhc_cluster_rpc_kernel<4, 20, 0, 4>));
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(kClCtas, 8, 1);
        cfg.blockDim = dim3(kClThreads, 1, 1);
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = kClCtas;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int n = 0;
        if (cudaOccupancyMaxActiveClusters(&n, kern, &cfg) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        best = n < best ? n : best;
    }
    return best;
}


}  // namespace oneshot_ar_mhc
