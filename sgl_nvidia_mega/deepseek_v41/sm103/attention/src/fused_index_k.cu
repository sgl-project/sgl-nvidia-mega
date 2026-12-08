// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Fused DeepSeek-V4.1 index-K projection + k_norm + RoPE + two-stage FP4 pack +
// 68-byte paged cache store in one zero-cluster SM103 kernel. Replaces
//   tiny_gemm_bf16(latent, wk)        ([M, 512] x [128, 512]^T -> [M, 128] bf16)
//   + index_k_norm_rope_pack_store    (RMSNorm + RoPE + 2-stage FP4 + 68B store)
// bit for bit.
//
// Grid (num_tokens, 1, 1), 1024 threads (32 warps): one CTA per token, 4 output
// channels of wk per warp using SM103 256-bit loads (one 32B load per lane per row).
// CTAs whose slot_id <= 0 (padding or incomplete c2 groups) exit immediately before
// loading wk or waiting on PDL. Active CTAs preload wk, k_norm.weight, and freqs_cis
// ahead of griddepcontrol.wait so memory fetches overlap with the preceding c1/c2
// decode kernel, then finish k_norm + RoPE + two-stage FP4 pack + 68B cache store
// inside warp 0 without any cluster sync.

#if !defined(FIK_PAGE_SIZE) || !defined(FIK_RATIO) || !defined(FIK_POS_I64)
#error "fused_index_k.cu: launcher passes FIK_PAGE_SIZE, FIK_RATIO, FIK_POS_I64"
#endif

#if defined(__CUDACC_RTC__)
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef signed int int32_t;
typedef unsigned long long uint64_t;
typedef signed long long int64_t;
#else
#include <cstdint>
#endif

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>

namespace {

constexpr uint32_t kWarps = 32u;
constexpr uint32_t kThreads = kWarps * 32u;  // 1024
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kRowsPerWarp = kHeadDim / kWarps;  // 4
constexpr uint32_t kRopeDim = 64u;
constexpr uint32_t kLatentDim = 512u;
constexpr uint32_t kPayloadBytes = kHeadDim / 2u;  // 64
constexpr uint32_t kScaleBytes = 4u;
constexpr uint32_t kSlotBytes = kPayloadBytes + kScaleBytes;  // 68
constexpr uint32_t kPageSize = FIK_PAGE_SIZE;
constexpr uint32_t kRatio = FIK_RATIO;
constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;
constexpr float kInvSix = 1.0f / 6.0f;

static_assert((kRatio & (kRatio - 1u)) == 0u, "kRatio must be power of two");
static_assert(kHeadDim == kWarps * kRowsPerWarp, "32 warps x 4 rows = 128 channels");

struct alignas(32) Vec32 {
  uint32_t u[8];
};

__device__ __forceinline__ Vec32 load_vec32(void const* ptr) {
  Vec32 v;
  asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]), "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]),
                 "=r"(v.u[7])
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ float fma_f32_bf16_bits(uint16_t const a, uint16_t const b, float const acc) {
  float res;
  asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(res) : "h"(a), "h"(b), "f"(acc));
  return res;
}

__device__ __forceinline__ float dot_v32_bf16(Vec32 const& a, Vec32 const& b) {
  float acc = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < 8u; ++i) {
    acc = fma_f32_bf16_bits(static_cast<uint16_t>(a.u[i] & 0xFFFFu), static_cast<uint16_t>(b.u[i] & 0xFFFFu), acc);
    acc = fma_f32_bf16_bits(static_cast<uint16_t>(a.u[i] >> 16), static_cast<uint16_t>(b.u[i] >> 16), acc);
  }
  return acc;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (uint32_t mask = 16u; mask >= 1u; mask >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, mask);
  }
  return v;
}

__device__ __forceinline__ float halfwarp_reduce_max(float v) {
#pragma unroll
  for (uint32_t mask = 8u; mask >= 1u; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask, 16));
  }
  return v;
}

__device__ __forceinline__ int32_t cast_to_ue8m0(float const x) {
  uint32_t const u = __float_as_uint(x);
  int32_t const exp = static_cast<int32_t>((u >> 23) & 0xFFu);
  uint32_t const mant = u & 0x7FFFFFu;
  return exp + (mant != 0u ? 1 : 0);
}

__device__ __forceinline__ float inv_scale_ue8m0(int32_t const exp) {
  return __uint_as_float(static_cast<uint32_t>(254 - exp) << 23);
}

__device__ __forceinline__ uint32_t index_pack_exponent(float const amax) {
  int32_t const exp = cast_to_ue8m0(fmaxf(amax / 6.0f, 1.0e-4f));
  return static_cast<uint32_t>(min(max(exp, 1), 254));
}

__device__ __forceinline__ uint32_t clear_negative_zero(uint32_t const packed) {
  uint32_t const any_mag = (packed | (packed >> 1) | (packed >> 2)) & 0x11111111u;
  return packed & ((any_mag << 3) | 0x77777777u);
}

__device__ __forceinline__ uint32_t cvt_f32x2_to_e2m1x2(float const x, float const y) {
  return static_cast<uint32_t>(__nv_cvt_float2_to_fp4x2(make_float2(x, y), __NV_E2M1, cudaRoundNearest));
}

__device__ __forceinline__ float2 cvt_e2m1x2_to_f32x2(uint32_t const code) {
  __half2_raw const hraw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(code), __NV_E2M1);
  return __half22float2(__half2(hraw));
}

}  // namespace

extern "C" __global__ __launch_bounds__(kThreads, 1) void dsv41_fused_index_k(
    __nv_bfloat16 const* __restrict__ latent, int64_t const latent_stride,
    __nv_bfloat16 const* __restrict__ wk, __nv_bfloat16 const* __restrict__ norm_weight,
    float const* __restrict__ freqs_cis, void const* __restrict__ positions,
    int64_t const* __restrict__ loc, uint8_t* __restrict__ cache, uint32_t const num_tokens, float const eps) {
  uint32_t const row = blockIdx.x;
  if (row >= num_tokens) return;

  // Early exit for padding or incomplete c2 groups (loc <= 0) before any weight loads.
  int64_t const slot_id = loc[row];
  if (slot_id <= 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    return;
  }

  __shared__ alignas(16) __nv_bfloat16 s_k_row[kHeadDim];

  uint32_t const tid = threadIdx.x;
  uint32_t const warp = tid >> 5;
  uint32_t const lane = tid & 31u;

  // Preload wk (4 rows per warp, 1x 256-bit load per lane per row), k_norm.weight, and
  // freqs_cis ahead of PDL wait.
  uint32_t const ch0 = warp * kRowsPerWarp;
  Vec32 w[kRowsPerWarp];
#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
    w[r] = load_vec32(wk + static_cast<int64_t>(ch0 + r) * kLatentDim + lane * 16u);
  }

  __nv_bfloat162 head_w, tail_w;
  float2 freq;
  if (warp == 0) {
    int64_t const pos = (FIK_POS_I64 != 0) ? reinterpret_cast<int64_t const*>(positions)[row]
                                           : static_cast<int64_t>(reinterpret_cast<int32_t const*>(positions)[row]);
    int64_t const gpos = pos & ~static_cast<int64_t>(kRatio - 1u);
    head_w = reinterpret_cast<__nv_bfloat162 const*>(norm_weight)[lane];
    tail_w = reinterpret_cast<__nv_bfloat162 const*>(norm_weight)[lane + 32u];
    freq = reinterpret_cast<float2 const*>(freqs_cis + gpos * kRopeDim)[lane];
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  Vec32 const x = load_vec32(latent + static_cast<int64_t>(row) * latent_stride + lane * 16u);

#pragma unroll
  for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
    float const sum = warp_reduce_sum(dot_v32_bf16(x, w[r]));
    if (lane == r) s_k_row[ch0 + r] = __float2bfloat16_rn(sum);
  }
  __syncthreads();

  if (warp == 0) {
    __nv_bfloat162 const head_in = reinterpret_cast<__nv_bfloat162 const*>(s_k_row)[lane];
    __nv_bfloat162 const tail_in = reinterpret_cast<__nv_bfloat162 const*>(s_k_row)[lane + 32u];
    float2 const hf = __bfloat1622float2(head_in);
    float2 const tf = __bfloat1622float2(tail_in);
    float const sqrsum = warp_reduce_sum(hf.x * hf.x + hf.y * hf.y + tf.x * tf.x + tf.y * tf.y);
    float const inv_rms = rsqrtf(sqrsum * (1.0f / static_cast<float>(kHeadDim)) + eps);
    float2 const wh = __bfloat1622float2(head_w);
    float2 const wt = __bfloat1622float2(tail_w);
    float2 const head = __bfloat1622float2(__floats2bfloat162_rn(wh.x * (hf.x * inv_rms), wh.y * (hf.y * inv_rms)));
    float2 const tail = __bfloat1622float2(__floats2bfloat162_rn(wt.x * (tf.x * inv_rms), wt.y * (tf.y * inv_rms)));

    float2 const rot = __bfloat1622float2(__floats2bfloat162_rn(
        __fmaf_rn(tail.x, freq.x, -__fmul_rn(tail.y, freq.y)),
        __fmaf_rn(tail.x, freq.y, __fmul_rn(tail.y, freq.x))));

    float data[4] = {head.x, head.y, rot.x, rot.y};
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
      float const amax = halfwarp_reduce_max(fmaxf(fabsf(data[half * 2u]), fabsf(data[half * 2u + 1u])));
      int32_t const exp = cast_to_ue8m0(fmaxf(amax, kAmaxFloor) * kInvSix);
      float const scale = __uint_as_float(static_cast<uint32_t>(exp) << 23);
      float const inv_s = inv_scale_ue8m0(exp);
      uint32_t const code =
          cvt_f32x2_to_e2m1x2(__fmaf_rn(data[half * 2u], inv_s, 0.0f), __fmaf_rn(data[half * 2u + 1u], inv_s, 0.0f));
      float2 const grid = cvt_e2m1x2_to_f32x2(code);
      data[half * 2u + 0u] = grid.x * scale;
      data[half * 2u + 1u] = grid.y * scale;
    }

    uint32_t payload[2];
    uint32_t exponent[2];
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
      float const amax = halfwarp_reduce_max(fmaxf(fabsf(data[half * 2u]), fabsf(data[half * 2u + 1u])));
      exponent[half] = index_pack_exponent(amax);
      float const inv_s = inv_scale_ue8m0(static_cast<int32_t>(exponent[half]));
      uint32_t const code = cvt_f32x2_to_e2m1x2(data[half * 2u] * inv_s, data[half * 2u + 1u] * inv_s);
      payload[half] = clear_negative_zero(code);
    }

    uint32_t const exp_1 = __shfl_sync(0xFFFFFFFFu, exponent[0], 16);
    uint32_t const exp_3 = __shfl_sync(0xFFFFFFFFu, exponent[1], 16);
    uint32_t const scale_word = exponent[0] | (exp_1 << 8) | (exponent[1] << 16) | (exp_3 << 24);

    int64_t const page = slot_id / static_cast<int64_t>(kPageSize);
    int64_t const slot = slot_id % static_cast<int64_t>(kPageSize);
    uint8_t* page_ptr = cache + page * static_cast<int64_t>(kPageSize * kSlotBytes);
    uint8_t* payload_ptr = page_ptr + slot * static_cast<int64_t>(kPayloadBytes);
    payload_ptr[lane] = static_cast<uint8_t>(payload[0]);
    payload_ptr[lane + 32u] = static_cast<uint8_t>(payload[1]);
    if (lane == 0) {
      *reinterpret_cast<uint32_t*>(page_ptr + kPageSize * kPayloadBytes + slot * kScaleBytes) = scale_word;
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
