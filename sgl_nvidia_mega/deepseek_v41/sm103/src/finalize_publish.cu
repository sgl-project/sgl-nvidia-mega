// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SM100-family 128-bit MoE finalize-and-publish kernel for AllReduceMHC.
// Replaces the 64-bit SMEM-staged CuTeDSL _QuadFinalizePublishDeviceKernel with a
// zero-SMEM, barrier-free 128-bit (8 x BF16) path: each thread accumulates top_k
// permuted GEMM2 rows in FP32, rounds the routed sum to BF16 before adding the
// TP-partial shared expert output, clears negative zero (Lamport sentinel), and
// multicasts 16 bytes directly into the NVLS Lamport mailbox.
//
// Compile-time options: -DFP_HIDDEN=<H>, -DFP_TOP_K=<K>, -DFP_THREADS=<T>,
// -DFP_TRIGGER_AFTER_WAIT=<0|1>.

#if defined(__CUDACC_RTC__)
using int32_t = int;
using uint32_t = unsigned int;
using int64_t = long long;
using uint64_t = unsigned long long;
#else
#include <cstdint>
#endif

#ifndef FP_HIDDEN
#define FP_HIDDEN 5120
#endif
#ifndef FP_TOP_K
#define FP_TOP_K 6
#endif
#ifndef FP_THREADS
#define FP_THREADS 128
#endif
#ifndef FP_TRIGGER_AFTER_WAIT
#define FP_TRIGGER_AFTER_WAIT 0
#endif

namespace {

constexpr uint32_t kHidden = static_cast<uint32_t>(FP_HIDDEN);
constexpr uint32_t kTopK = static_cast<uint32_t>(FP_TOP_K);
constexpr uint32_t kThreads = static_cast<uint32_t>(FP_THREADS);
constexpr bool kTriggerAfterWait = (FP_TRIGGER_AFTER_WAIT != 0);

constexpr uint32_t kVecElems = 8u;
constexpr uint32_t kVecCount = kHidden / kVecElems;
constexpr uint32_t kRowWords = kHidden / 2u;
constexpr uint32_t kCtasPerToken = (kVecCount + kThreads - 1u) / kThreads;
constexpr uint32_t kInlineTopKLimit = 8u;

static_assert(kHidden > 0u && (kHidden % kVecElems) == 0u, "hidden must be a positive multiple of 8");
static_assert(kTopK > 0u, "top_k must be positive");
static_assert(kThreads > 0u && (kThreads % 32u) == 0u, "threads must be a warp multiple");

__device__ __forceinline__ float fma_rn_f32(float const a, float const b, float const c) {
  float d = 0.0f;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}

__device__ __forceinline__ float add_rn_f32(float const a, float const b) {
  float d = 0.0f;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_rn(float const lo, float const hi) {
  uint32_t out = 0u;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}

// Rewrites -0.0 BF16 lanes to +0.0 so payload words never collide with the Lamport sentinel.
__device__ __forceinline__ uint32_t sanitize_neg_zero(uint32_t const word) {
  uint32_t const x = word ^ 0x80008000u;
  uint32_t const y = x & 0x7FFF7FFFu;
  uint32_t const z = (y + 0x7FFF7FFFu) | x;
  return word & (z | 0x7FFF7FFFu);
}

__device__ __forceinline__ uint4 ld_global_v4_u32(void const *const ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint32_t ld_volatile_u32(uint32_t const *const ptr) {
  uint32_t v = 0u;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ void st_global_u32(uint32_t *const ptr, uint32_t const val) {
  asm volatile("st.global.u32 [%0], %1;" ::"l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ void stmc_v4_bf16x2(uint64_t const addr, uint4 const val) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};"
               ::"l"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ void accumulate_bf16x8(
    uint4 const yv,
    float const w,
    float &a0,
    float &a1,
    float &a2,
    float &a3,
    float &a4,
    float &a5,
    float &a6,
    float &a7) {
  a0 = fma_rn_f32(__uint_as_float((yv.x & 0xFFFFu) << 16u), w, a0);
  a1 = fma_rn_f32(__uint_as_float(yv.x & 0xFFFF0000u), w, a1);
  a2 = fma_rn_f32(__uint_as_float((yv.y & 0xFFFFu) << 16u), w, a2);
  a3 = fma_rn_f32(__uint_as_float(yv.y & 0xFFFF0000u), w, a3);
  a4 = fma_rn_f32(__uint_as_float((yv.z & 0xFFFFu) << 16u), w, a4);
  a5 = fma_rn_f32(__uint_as_float(yv.z & 0xFFFF0000u), w, a5);
  a6 = fma_rn_f32(__uint_as_float((yv.w & 0xFFFFu) << 16u), w, a6);
  a7 = fma_rn_f32(__uint_as_float(yv.w & 0xFFFF0000u), w, a7);
}

}  // namespace

// Launch bounds (kThreads, 1) prevent NVRTC from clamping registers to 32 so all
// top_k 16-byte GEMM2 loads issue in parallel without local-memory spills.
extern "C" __global__ __launch_bounds__(FP_THREADS, 1) void dsv41_finalize_publish_v4(
    uint32_t const *__restrict__ const gemm2_permuted,
    float const *__restrict__ const expert_weights,
    int32_t const *__restrict__ const permuted_indices,
    uint32_t const *__restrict__ const shared_output,
    uint32_t *const stage_state,
    uint64_t const multicast,
    int32_t const rank_i32,
    int32_t const tp_i32,
    int32_t const capacity_i32) {
  uint32_t const tid = threadIdx.x;
  uint32_t const token = blockIdx.x / kCtasPerToken;
  uint32_t const cta_in_tok = blockIdx.x % kCtasPerToken;
  uint32_t const vec0 = cta_in_tok * kThreads + tid;

  asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (kTriggerAfterWait) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  uint32_t const stage = ld_volatile_u32(stage_state);
  if (blockIdx.x == 0u && tid == 0u) {
    st_global_u32(stage_state + 1u, stage);
  }

  if (vec0 < kVecCount) {
    uint32_t const col0 = vec0 * kVecElems;
    uint32_t const col_w0 = vec0 * 4u;
    uint32_t const base_k = token * kTopK;

    uint4 const sh = ld_global_v4_u32(
        shared_output + static_cast<uint64_t>(token) * static_cast<uint64_t>(kRowWords) + col_w0);

    float a0 = 0.0f;
    float a1 = 0.0f;
    float a2 = 0.0f;
    float a3 = 0.0f;
    float a4 = 0.0f;
    float a5 = 0.0f;
    float a6 = 0.0f;
    float a7 = 0.0f;

    if constexpr (kTopK <= kInlineTopKLimit) {
      int32_t rows[kTopK];
      float ws[kTopK];
      uint4 ys[kTopK];

#pragma unroll
      for (uint32_t k = 0u; k < kTopK; ++k) {
        int32_t const r = __ldg(permuted_indices + base_k + k);
        float const w = __ldg(expert_weights + base_k + k);
        rows[k] = r;
        ws[k] = (r >= 0) ? w : 0.0f;
      }

#pragma unroll
      for (uint32_t k = 0u; k < kTopK; ++k) {
        int32_t const r = rows[k];
        ys[k] = (r >= 0) ? ld_global_v4_u32(
                               gemm2_permuted +
                               static_cast<uint64_t>(r) * static_cast<uint64_t>(kRowWords) + col_w0)
                         : make_uint4(0u, 0u, 0u, 0u);
      }

#pragma unroll
      for (uint32_t k = 0u; k < kTopK; ++k) {
        accumulate_bf16x8(ys[k], ws[k], a0, a1, a2, a3, a4, a5, a6, a7);
      }
    } else {
      for (uint32_t k = 0u; k < kTopK; ++k) {
        int32_t const r = __ldg(permuted_indices + base_k + k);
        if (r >= 0) {
          float const w = __ldg(expert_weights + base_k + k);
          uint4 const yv = ld_global_v4_u32(
              gemm2_permuted + static_cast<uint64_t>(r) * static_cast<uint64_t>(kRowWords) +
              col_w0);
          accumulate_bf16x8(yv, w, a0, a1, a2, a3, a4, a5, a6, a7);
        }
      }
    }

    // Round routed sum to BF16 before adding the shared expert output (SGLang finalize order).
    uint32_t const p0 = f32x2_to_bf16x2_rn(a0, a1);
    uint32_t const p1 = f32x2_to_bf16x2_rn(a2, a3);
    uint32_t const p2 = f32x2_to_bf16x2_rn(a4, a5);
    uint32_t const p3 = f32x2_to_bf16x2_rn(a6, a7);

    uint4 out;
    out.x = sanitize_neg_zero(f32x2_to_bf16x2_rn(
        add_rn_f32(
            __uint_as_float((p0 & 0xFFFFu) << 16u), __uint_as_float((sh.x & 0xFFFFu) << 16u)),
        add_rn_f32(__uint_as_float(p0 & 0xFFFF0000u), __uint_as_float(sh.x & 0xFFFF0000u))));
    out.y = sanitize_neg_zero(f32x2_to_bf16x2_rn(
        add_rn_f32(
            __uint_as_float((p1 & 0xFFFFu) << 16u), __uint_as_float((sh.y & 0xFFFFu) << 16u)),
        add_rn_f32(__uint_as_float(p1 & 0xFFFF0000u), __uint_as_float(sh.y & 0xFFFF0000u))));
    out.z = sanitize_neg_zero(f32x2_to_bf16x2_rn(
        add_rn_f32(
            __uint_as_float((p2 & 0xFFFFu) << 16u), __uint_as_float((sh.z & 0xFFFFu) << 16u)),
        add_rn_f32(__uint_as_float(p2 & 0xFFFF0000u), __uint_as_float(sh.z & 0xFFFF0000u))));
    out.w = sanitize_neg_zero(f32x2_to_bf16x2_rn(
        add_rn_f32(
            __uint_as_float((p3 & 0xFFFFu) << 16u), __uint_as_float((sh.w & 0xFFFFu) << 16u)),
        add_rn_f32(__uint_as_float(p3 & 0xFFFF0000u), __uint_as_float(sh.w & 0xFFFF0000u))));

    uint64_t const el0 =
        ((static_cast<uint64_t>(stage) * static_cast<uint64_t>(tp_i32) +
          static_cast<uint64_t>(rank_i32)) *
             static_cast<uint64_t>(capacity_i32) +
         static_cast<uint64_t>(token)) *
            static_cast<uint64_t>(kHidden) +
        static_cast<uint64_t>(col0);
    stmc_v4_bf16x2(multicast + el0 * 2ULL, out);
  }

  if constexpr (!kTriggerAfterWait) {
    __syncthreads();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}
