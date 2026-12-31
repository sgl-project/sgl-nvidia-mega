// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Fused DeepSeek-V4.1 ratio-1 / ratio-2 compressor (RMSNorm + pair-pool + main-KV
// RoPE/quant/paged store) + index-K projection (wk) + k_norm + RoPE + two-stage FP4
// pack + 68B paged store in one zero-cluster SM103 kernel.
//
// Replaces:
//   c1_decode_norm_rope_store / c2_decode_norm_rope_store
//   + dsv41_fused_index_k
// bit for bit on KVLayout::V41_NEW (4) and KVLayout::V41_FP4_NEW (5).
//
// Grid (num_tokens, 1, 1), 1024 threads (32 warps):
// - Before griddepcontrol.wait (overlapped with wkv / wkv_gate tiny_gemm_bf16):
//   active CTAs preload wk (all 32 warps, 4 rows/warp via 256-bit loads),
//   norm_weight, k_norm.weight, RoPE freqs, and (for c2 ring-reading rows) kv_state.
// - After griddepcontrol.wait:
//   warps 0..7 compute pair-pool (c2) + RMSNorm -> s_latent[512] in SMEM;
//   all 32 warps compute wk * s_latent from SMEM x registers -> s_k_row[128];
//   warp 0 writes 68B index-K slot in parallel with warps 8..15 writing the main-KV slot.

#if !defined(FCI_RATIO) || !defined(FCI_KV_LAYOUT)
#error "fused_compress_index_k.cu: launcher passes FCI_RATIO and FCI_KV_LAYOUT"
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
#include <cuda_fp8.h>

namespace {

constexpr uint32_t kThreads = 1024u;
constexpr uint32_t kWarps = kThreads / 32u;  // 32
constexpr uint32_t kCompressThreads = 256u;  // 8 warps, 2 elements/thread over 512 dims
constexpr uint32_t kCompressWarps = kCompressThreads / 32u;  // 8
constexpr uint32_t kLatentDim = 512u;
constexpr uint32_t kC2Stride = 1024u;
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kRowsPerWarp = kHeadDim / kWarps;  // 4
constexpr uint32_t kRopeDim = 64u;
constexpr uint32_t kNopeLanes = (kLatentDim - kRopeDim) / 2u;  // 224
constexpr uint32_t kIkPayloadBytes = kHeadDim / 2u;            // 64
constexpr uint32_t kIkScaleBytes = 4u;
constexpr uint32_t kIkSlotBytes = kIkPayloadBytes + kIkScaleBytes;  // 68
constexpr uint32_t kRatio = FCI_RATIO;
constexpr int32_t kKvLayout = FCI_KV_LAYOUT;
constexpr int32_t kLayoutV41New = 4;
constexpr int32_t kLayoutV41Fp4New = 5;
constexpr uint32_t kKvDataBytes = (kKvLayout == kLayoutV41Fp4New) ? 256u : 512u;
constexpr uint32_t kKvScaleBytes = (kKvLayout == kLayoutV41Fp4New) ? 32u : 16u;
constexpr uint32_t kKvBytesPerToken = kKvDataBytes + kKvScaleBytes;  // 288 or 528

constexpr float kAmaxFloor = 6.0f * 1.1754943508222875e-38f;
constexpr float kInvSix = 1.0f / 6.0f;
constexpr float kInvLatentDim = 1.0f / static_cast<float>(kLatentDim);
constexpr float kInvHeadDim = 1.0f / static_cast<float>(kHeadDim);

static_assert(kRatio == 1u || kRatio == 2u, "FCI_RATIO must be 1 or 2");
static_assert(kKvLayout == kLayoutV41New || kKvLayout == kLayoutV41Fp4New,
              "FCI_KV_LAYOUT must be V41_NEW (4) or V41_FP4_NEW (5)");

struct alignas(32) Vec32 {
  uint32_t u[8];
};

__device__ __forceinline__ Vec32 load_global_vec32(void const* ptr) {
  Vec32 v;
  asm volatile("ld.global.nc.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=r"(v.u[0]), "=r"(v.u[1]), "=r"(v.u[2]), "=r"(v.u[3]), "=r"(v.u[4]), "=r"(v.u[5]), "=r"(v.u[6]),
                 "=r"(v.u[7])
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ Vec32 load_smem_vec32(__nv_bfloat16 const* ptr) {
  Vec32 v;
  uint4 const* const p = reinterpret_cast<uint4 const*>(ptr);
  uint4 const lo = p[0];
  uint4 const hi = p[1];
  v.u[0] = lo.x;
  v.u[1] = lo.y;
  v.u[2] = lo.z;
  v.u[3] = lo.w;
  v.u[4] = hi.x;
  v.u[5] = hi.y;
  v.u[6] = hi.z;
  v.u[7] = hi.w;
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

template <uint32_t kWidth>
__device__ __forceinline__ float subwarp_reduce_max(float v) {
#pragma unroll
  for (uint32_t mask = kWidth >> 1; mask >= 1u; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask, kWidth));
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

__device__ __forceinline__ int64_t load_index(void const* ptr, uint32_t const idx, uint32_t const is_i64) {
  return (is_i64 != 0u) ? reinterpret_cast<int64_t const*>(ptr)[idx]
                        : static_cast<int64_t>(reinterpret_cast<int32_t const*>(ptr)[idx]);
}

__device__ __forceinline__ void store_main_kv_row(uint8_t* const kv_cache, int32_t const out_loc,
                                                  uint32_t const kv_page_bits, uint32_t const tx, float v0, float v1) {
  int64_t const loc64 = static_cast<int64_t>(out_loc);
  int64_t const page_idx = loc64 >> kv_page_bits;
  int64_t const slot_idx = loc64 & ((1LL << kv_page_bits) - 1LL);
  int64_t const page_bytes = (1LL << kv_page_bits) * static_cast<int64_t>(kKvBytesPerToken);
  uint8_t* const data_row = kv_cache + page_idx * page_bytes + slot_idx * static_cast<int64_t>(kKvBytesPerToken);
  uint8_t* const scale_row = data_row + kKvDataBytes;

  if constexpr (kKvLayout == kLayoutV41Fp4New) {
    float const amax = subwarp_reduce_max<8u>(fmaxf(fabsf(v0), fabsf(v1)));
    __nv_fp8_e4m3 const scale_e4m3{fminf(fmaxf(__fdiv_rn(amax, 6.0f), 0x1p-9f), 448.0f)};
    float const scale = static_cast<float>(scale_e4m3);
    uint8_t const code = static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(make_float2(__fdiv_rn(v0, scale), __fdiv_rn(v1, scale)), __NV_E2M1, cudaRoundNearest));
    data_row[tx] = code;
    if ((tx & 7u) == 0u) scale_row[tx >> 3] = scale_e4m3.__x;
  } else {
    // V41_NEW: per-16 E4M3 FP4 fake-quant followed by per-32 UE8M0 FP8 store.
    float const amax_fp4 = subwarp_reduce_max<8u>(fmaxf(fabsf(v0), fabsf(v1)));
    float const scale_fp4 = static_cast<float>(__nv_fp8_e4m3(fminf(fmaxf(amax_fp4 * kInvSix, 0x1p-9f), 448.0f)));
    uint32_t const fp4_code = cvt_f32x2_to_e2m1x2(__fdiv_rn(v0, scale_fp4) + 0.0f, __fdiv_rn(v1, scale_fp4) + 0.0f);
    float2 const grid = cvt_e2m1x2_to_f32x2(fp4_code);
    v0 = grid.x * scale_fp4;
    v1 = grid.y * scale_fp4;

    float const amax_fp8 = subwarp_reduce_max<16u>(fmaxf(fabsf(v0), fabsf(v1)));
    uint32_t const bits = __float_as_uint(amax_fp8);
    int32_t const exponent =
        max(static_cast<int32_t>(bits >> 23) - 8 + static_cast<int32_t>((bits & 0x7FFFFFu) > 0x600000u), 114);
    float const inv_scale = inv_scale_ue8m0(exponent);
    __nv_fp8x2_e4m3 const packed{make_float2(v0 * inv_scale, v1 * inv_scale)};
    reinterpret_cast<uint16_t*>(data_row)[tx] = packed.__x;
    if ((tx & 15u) == 0u) scale_row[tx >> 4] = static_cast<uint8_t>(exponent);
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kThreads, 1) void dsv41_fused_compress_index_k(
    void const* __restrict__ kv_input, float* __restrict__ kv_state, __nv_bfloat16 const* __restrict__ norm_weight,
    float const* __restrict__ freqs_cis, void const* __restrict__ positions, void const* __restrict__ req,
    void const* __restrict__ raw_out_loc_ptr, uint8_t* __restrict__ kv_cache,
    __nv_bfloat16 const* __restrict__ wk, __nv_bfloat16 const* __restrict__ ik_norm_weight,
    int64_t const* __restrict__ ik_loc_ptr, uint8_t* __restrict__ ik_cache, uint32_t const num_tokens,
    float const norm_eps, float const ik_eps, uint32_t const kv_page_bits, uint32_t const ik_page_size,
    uint32_t const ring_size, uint32_t const draft_len, uint32_t const pos_i64, uint32_t const loc_i64,
    uint32_t const req_i64) {
  uint32_t const row = blockIdx.x;
  if (row >= num_tokens) return;

  uint32_t const tid = threadIdx.x;
  uint32_t const warp = tid >> 5;
  uint32_t const lane = tid & 31u;

  int64_t const raw_out_loc = load_index(raw_out_loc_ptr, row, loc_i64);
  int64_t const ik_slot = ik_loc_ptr[row];

  if constexpr (kRatio == 2u) {
    if (raw_out_loc == 0) {
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      return;
    }
  } else {
    if (static_cast<int32_t>(raw_out_loc) <= 0 && ik_slot <= 0) {
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      return;
    }
  }

  int64_t const pos = load_index(positions, row, pos_i64);

  // Ratio-2 even positions park their projection in the per-request ring and emit no KV/index-K.
  if constexpr (kRatio == 2u) {
    if ((pos & 1LL) == 0LL) {
      if (tid < kCompressThreads) {
        int64_t const rid = load_index(req, row, req_i64);
        int64_t const write_row = rid * static_cast<int64_t>(ring_size) +
                                  static_cast<int64_t>(static_cast<uint32_t>(pos) % ring_size);
        float const* const in_row = reinterpret_cast<float const*>(kv_input) + static_cast<int64_t>(row) * kC2Stride;
        asm volatile("griddepcontrol.wait;" ::: "memory");
        float2 const kv_new = reinterpret_cast<float2 const*>(in_row)[tid];
        float2 const score_new = reinterpret_cast<float2 const*>(in_row)[tid + kCompressThreads];
        float* const dst_row = kv_state + write_row * static_cast<int64_t>(kC2Stride);
        reinterpret_cast<float2*>(dst_row)[tid] = kv_new;
        reinterpret_cast<float2*>(dst_row)[tid + kCompressThreads] = score_new;
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      return;
    }
  }

  __shared__ alignas(16) __nv_bfloat16 s_latent[kLatentDim];
  __shared__ alignas(16) __nv_bfloat16 s_k_row[kHeadDim];
  __shared__ float s_warp_sum[kCompressWarps];

  // ---- Preload weights, RoPE frequencies, and prior ring state ahead of PDL wait ----
  uint32_t const ch0 = warp * kRowsPerWarp;
  Vec32 w[kRowsPerWarp];
  if (ik_slot > 0) {
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
      w[r] = load_global_vec32(wk + static_cast<int64_t>(ch0 + r) * kLatentDim + lane * 16u);
    }
  }

  __nv_bfloat162 ik_head_w, ik_tail_w;
  float2 ik_freq;
  if (warp == 0u && ik_slot > 0) {
    int64_t const gpos = pos & ~static_cast<int64_t>(kRatio - 1u);
    ik_head_w = reinterpret_cast<__nv_bfloat162 const*>(ik_norm_weight)[lane];
    ik_tail_w = reinterpret_cast<__nv_bfloat162 const*>(ik_norm_weight)[lane + 32u];
    ik_freq = reinterpret_cast<float2 const*>(freqs_cis + gpos * kRopeDim)[lane];
  }

  __nv_bfloat162 comp_w;
  float2 kv_old = make_float2(0.0f, 0.0f);
  float2 score_old = make_float2(0.0f, 0.0f);
  bool const use_prev_input = (kRatio == 2u) && (draft_len > 1u) && ((row % draft_len) != 0u);
  if (tid < kCompressThreads) {
    comp_w = reinterpret_cast<__nv_bfloat162 const*>(norm_weight)[tid];
    if constexpr (kRatio == 2u) {
      if (!use_prev_input) {
        int64_t const rid = load_index(req, row, req_i64);
        uint32_t const write_offset = static_cast<uint32_t>(pos) % ring_size;
        uint32_t const read_offset = (write_offset == 0u) ? (ring_size - 1u) : (write_offset - 1u);
        int64_t const read_row = rid * static_cast<int64_t>(ring_size) + static_cast<int64_t>(read_offset);
        float const* const ring_ptr = kv_state + read_row * static_cast<int64_t>(kC2Stride);
        kv_old = reinterpret_cast<float2 const*>(ring_ptr)[tid];
        score_old = reinterpret_cast<float2 const*>(ring_ptr)[tid + kCompressThreads];
      }
    }
  }

  float2 kv_freq = make_float2(0.0f, 0.0f);
  bool const is_kv_writer = (tid >= kCompressThreads) && (tid < 2u * kCompressThreads);
  uint32_t const kv_tx = tid - kCompressThreads;
  if (is_kv_writer && kv_tx >= kNopeLanes) {
    int64_t const kv_pos = (kRatio == 2u) ? (pos - 1LL) : pos;
    kv_freq = reinterpret_cast<float2 const*>(freqs_cis + kv_pos * kRopeDim)[kv_tx - kNopeLanes];
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  // ---- Stage 1 (warps 0..7): pair-pool (c2) + RMSNorm -> s_latent[512] ----
  if (tid < kCompressThreads) {
    float x0, x1;
    if constexpr (kRatio == 2u) {
      float const* const cur_ptr = reinterpret_cast<float const*>(kv_input) + static_cast<int64_t>(row) * kC2Stride;
      float2 const kv_new = reinterpret_cast<float2 const*>(cur_ptr)[tid];
      float2 const score_new = reinterpret_cast<float2 const*>(cur_ptr)[tid + kCompressThreads];
      if (use_prev_input) {
        float const* const prev_ptr =
            reinterpret_cast<float const*>(kv_input) + static_cast<int64_t>(row - 1u) * kC2Stride;
        kv_old = reinterpret_cast<float2 const*>(prev_ptr)[tid];
        score_old = reinterpret_cast<float2 const*>(prev_ptr)[tid + kCompressThreads];
      }

      float const d0 = score_old.x - score_new.x;
      float const s0 = expf(-fabsf(d0));
      float const s0_a = d0 > 0.0f ? 1.0f : s0;
      float const s0_b = d0 > 0.0f ? s0 : 1.0f;
      float const p0 = (kv_old.x * s0_a + kv_new.x * s0_b) / (1.0f + s0);

      float const d1 = score_old.y - score_new.y;
      float const s1 = expf(-fabsf(d1));
      float const s1_a = d1 > 0.0f ? 1.0f : s1;
      float const s1_b = d1 > 0.0f ? s1 : 1.0f;
      float const p1 = (kv_old.y * s1_a + kv_new.y * s1_b) / (1.0f + s1);

      float2 const rounded = __bfloat1622float2(__floats2bfloat162_rn(p0, p1));
      x0 = rounded.x;
      x1 = rounded.y;
    } else {
      __nv_bfloat162 const in_val = reinterpret_cast<__nv_bfloat162 const*>(
          reinterpret_cast<__nv_bfloat16 const*>(kv_input) + static_cast<int64_t>(row) * kLatentDim)[tid];
      float2 const inf = __bfloat1622float2(in_val);
      x0 = inf.x;
      x1 = inf.y;
    }

    float const local_sqr = x0 * x0 + x1 * x1;
    float const warp_sum = warp_reduce_sum(local_sqr);
    if (lane == 0u) s_warp_sum[warp] = warp_sum;
    asm volatile("bar.sync 1, 256;" ::: "memory");

    float sqrsum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kCompressWarps; ++i) {
      sqrsum += s_warp_sum[i];
    }
    float const norm_factor = rsqrtf(sqrsum * kInvLatentDim + norm_eps);
    float2 const wf = __bfloat1622float2(comp_w);
    reinterpret_cast<__nv_bfloat162*>(s_latent)[tid] =
        __floats2bfloat162_rn(x0 * norm_factor * wf.x, x1 * norm_factor * wf.y);
  }

  __syncthreads();

  // ---- Stage 2 (all warps): index-K wk projection from SMEM x registers ----
  if (ik_slot > 0) {
    Vec32 const x = load_smem_vec32(s_latent + lane * 16u);
#pragma unroll
    for (uint32_t r = 0; r < kRowsPerWarp; ++r) {
      float const sum = warp_reduce_sum(dot_v32_bf16(x, w[r]));
      if (lane == r) s_k_row[ch0 + r] = __float2bfloat16_rn(sum);
    }
  }

  __syncthreads();

  // ---- Stage 3 (parallel): warp 0 writes 68B index-K slot; warps 8..15 write main-KV slot ----
  if (warp == 0u && ik_slot > 0) {
    __nv_bfloat162 const head_in = reinterpret_cast<__nv_bfloat162 const*>(s_k_row)[lane];
    __nv_bfloat162 const tail_in = reinterpret_cast<__nv_bfloat162 const*>(s_k_row)[lane + 32u];
    float2 const hf = __bfloat1622float2(head_in);
    float2 const tf = __bfloat1622float2(tail_in);
    float const sqrsum = warp_reduce_sum(hf.x * hf.x + hf.y * hf.y + tf.x * tf.x + tf.y * tf.y);
    float const inv_rms = rsqrtf(sqrsum * kInvHeadDim + ik_eps);
    float2 const wh = __bfloat1622float2(ik_head_w);
    float2 const wt = __bfloat1622float2(ik_tail_w);
    float2 const head = __bfloat1622float2(__floats2bfloat162_rn(wh.x * (hf.x * inv_rms), wh.y * (hf.y * inv_rms)));
    float2 const tail = __bfloat1622float2(__floats2bfloat162_rn(wt.x * (tf.x * inv_rms), wt.y * (tf.y * inv_rms)));

    float2 const rot = __bfloat1622float2(__floats2bfloat162_rn(
        __fmaf_rn(tail.x, ik_freq.x, -__fmul_rn(tail.y, ik_freq.y)),
        __fmaf_rn(tail.x, ik_freq.y, __fmul_rn(tail.y, ik_freq.x))));

    float data[4] = {head.x, head.y, rot.x, rot.y};
#pragma unroll
    for (uint32_t half = 0; half < 2u; ++half) {
      float const amax = subwarp_reduce_max<16u>(fmaxf(fabsf(data[half * 2u]), fabsf(data[half * 2u + 1u])));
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
      float const amax = subwarp_reduce_max<16u>(fmaxf(fabsf(data[half * 2u]), fabsf(data[half * 2u + 1u])));
      exponent[half] = index_pack_exponent(amax);
      float const inv_s = inv_scale_ue8m0(static_cast<int32_t>(exponent[half]));
      uint32_t const code = cvt_f32x2_to_e2m1x2(data[half * 2u] * inv_s, data[half * 2u + 1u] * inv_s);
      payload[half] = clear_negative_zero(code);
    }

    uint32_t const exp_1 = __shfl_sync(0xFFFFFFFFu, exponent[0], 16);
    uint32_t const exp_3 = __shfl_sync(0xFFFFFFFFu, exponent[1], 16);
    uint32_t const scale_word = exponent[0] | (exp_1 << 8) | (exponent[1] << 16) | (exp_3 << 24);

    int64_t const page = ik_slot / static_cast<int64_t>(ik_page_size);
    int64_t const slot = ik_slot - page * static_cast<int64_t>(ik_page_size);
    uint8_t* const page_ptr = ik_cache + page * static_cast<int64_t>(ik_page_size * kIkSlotBytes);
    uint8_t* const payload_ptr = page_ptr + slot * static_cast<int64_t>(kIkPayloadBytes);
    payload_ptr[lane] = static_cast<uint8_t>(payload[0]);
    payload_ptr[lane + 32u] = static_cast<uint8_t>(payload[1]);
    if (lane == 0u) {
      *reinterpret_cast<uint32_t*>(page_ptr + static_cast<int64_t>(ik_page_size * kIkPayloadBytes) +
                                   slot * static_cast<int64_t>(kIkScaleBytes)) = scale_word;
    }
  } else if (is_kv_writer) {
    int32_t const out_loc =
        (kRatio == 2u) ? static_cast<int32_t>(static_cast<uint32_t>(raw_out_loc) >> 1) : static_cast<int32_t>(raw_out_loc);
    if (kRatio == 2u || out_loc > 0) {
      float2 v = __bfloat1622float2(reinterpret_cast<__nv_bfloat162 const*>(s_latent)[kv_tx]);
      if (kv_tx >= kNopeLanes) {
        float const r0 = v.x * kv_freq.x - v.y * kv_freq.y;
        float const r1 = v.x * kv_freq.y + v.y * kv_freq.x;
        v = __bfloat1622float2(__floats2bfloat162_rn(r0, r1));
      }
      store_main_kv_row(kv_cache, out_loc, kv_page_bits, kv_tx, v.x, v.y);
    }
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
