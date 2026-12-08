// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SM103 2-CTA/SM routed-expert GEMM1 + SwiGLU + MXFP8 quantize (bitwise exact
// with gemm1.cu). Uses K=128 with a 6-stage TMA pipeline (109.0 KB SMEM, 64
// TMEM cols, 256 threads, CLC idle-CTA drain) so two CTAs co-reside per SM
// (304 CTAs on 152 SMs), eliminating the 152-SM Wave-2 cliff for n_exp >= 16.

#if defined(__CUDACC_RTC__)
using int8_t = signed char;
using uint8_t = unsigned char;
using int16_t = short;
using uint16_t = unsigned short;
using int32_t = int;
using uint32_t = unsigned int;
using int64_t = long long;
using uint64_t = unsigned long long;
struct __align__(128) CUtensorMap {
  uint64_t opaque[16];
};
#else
#include <cstdint>
#include <cuda.h>
#endif

namespace {

constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kTotalKChunks = 40u;
constexpr uint32_t kKChunks = 1u;
constexpr uint32_t kKIters = kTotalKChunks / kKChunks;
constexpr uint32_t kStages = 6u;

constexpr uint32_t kSmemAOff = 1024u;
constexpr uint32_t kSmemAStageBytes = kKChunks * 16384u;
constexpr uint32_t kSmemBOff = kSmemAOff + kStages * kSmemAStageBytes;
constexpr uint32_t kSmemBStageBytes = kKChunks * 1024u;
constexpr uint32_t kSmemSfaOff = kSmemBOff + kStages * kSmemBStageBytes;
constexpr uint32_t kSmemSfaStageBytes = kKChunks * 512u;
constexpr uint32_t kSmemSfbOff = kSmemSfaOff + kStages * kSmemSfaStageBytes;
constexpr uint32_t kSmemSfbStageBytes = 512u;
constexpr uint32_t kSmemTotalBytes =
    kSmemSfbOff + kStages * kSmemSfbStageBytes;

static_assert(kSmemTotalBytes == 111616u, "GEMM1_2CTA_SMEM_BYTES mismatch");

constexpr uint32_t kTmemAccumOff = 0u;
constexpr uint32_t kTmemSfaOff = 8u;
constexpr uint32_t kTmemSfaStageCols = kKChunks * 4u;
constexpr uint32_t kTmemSfbOff = kTmemSfaOff + kStages * kTmemSfaStageCols;
constexpr uint32_t kTmemAllocCols = 64u;

constexpr uint32_t kMbarAbFullOff = 0u;
constexpr uint32_t kMbarKDoneOff = 64u;
constexpr uint32_t kMbarMmaFullOff = 128u;
constexpr uint32_t kMbarDrainFullOff = 160u;
constexpr uint32_t kDrainRespOff = 192u;
constexpr uint32_t kTmemStorageOff = 272u;
constexpr uint32_t kAmaxXOff = 512u;

__device__ __forceinline__ uint32_t elect_sync() {
  uint32_t pred = 0u;
  asm volatile("{\n\t"
               ".reg .pred %%px;\n\t"
               "elect.sync _|%%px, %1;\n\t"
               "@%%px mov.s32 %0, 1;\n\t"
               "}"
               : "+r"(pred)
               : "r"(0xFFFFFFFFu));
  return pred;
}

__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t const val) {
  return __shfl_sync(0xFFFFFFFFu, val, 0);
}

__device__ __forceinline__ uint32_t as_u32(float const v) {
  uint32_t r;
  asm("mov.b32 %0, %1;" : "=r"(r) : "f"(v));
  return r;
}

__device__ __forceinline__ void mbarrier_init(uint32_t const addr,
                                              uint32_t const count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr),
               "r"(count));
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t const addr) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(
                   addr)
               : "memory");
}

__device__ __forceinline__ void
mbarrier_arrive_expect_tx(uint32_t const addr, uint32_t const tx_bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::
          "r"(addr),
      "r"(tx_bytes)
      : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint32_t const addr,
                                              uint32_t const phase) {
  asm volatile(
      "{\n\t"
      ".reg .pred P1;\n\t"
      "LAB_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1;\n\t"
      "@P1 bra.uni DONE_%=;\n\t"
      "bra.uni LAB_WAIT_%=;\n\t"
      "DONE_%=:\n\t"
      "}" ::"r"(addr),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void tcgen05_commit(uint32_t const mbar_addr) {
  asm volatile(
      "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 "
      "[%0];" ::"r"(mbar_addr)
      : "memory");
}

__device__ __forceinline__ void elect_commit(uint32_t const mbar_addr) {
  if (elect_sync()) {
    tcgen05_commit(mbar_addr);
  }
}

__device__ __forceinline__ void elect_commit2(uint32_t const mbar_addr0,
                                              uint32_t const mbar_addr1) {
  if (elect_sync()) {
    tcgen05_commit(mbar_addr0);
    tcgen05_commit(mbar_addr1);
  }
}

__device__ __forceinline__ void tcgen05_mma_mxf8_bs(
    uint32_t const tmem_d, uint64_t const a_desc, uint64_t const b_desc,
    uint32_t const idesc, uint32_t const sfa_tmem, uint32_t const sfb_tmem,
    uint32_t const enable_input_d) {
  asm volatile("{\n\t"
               ".reg .pred p;\n\t"
               "setp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::"
               "1X [%0], %1, %2, %3, [%4], [%5], p;\n\t"
               "}" ::"r"(tmem_d),
               "l"(a_desc), "l"(b_desc), "r"(idesc), "r"(sfa_tmem),
               "r"(sfb_tmem), "r"(enable_input_d)
               : "memory");
}

__device__ __forceinline__ float approx_exp2(float const x) {
  float out;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float approx_rcp(float const x) {
  float out;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
  return out;
}

__device__ __forceinline__ float2 clamped_swiglu_pair(
    float const u0, float const u1, float const g0, float const g1,
    float const limit, float const neg_limit, float const neg_max,
    float2 const one2, float2 const neg_one2, float2 const zero2,
    float2 const log2e2) {
  float cu0 = u0;
  if (u0 > limit) {
    cu0 = limit;
  }
  if (u0 < neg_limit) {
    cu0 = neg_limit;
  }
  float cg0 = g0;
  if (g0 > limit) {
    cg0 = limit;
  }
  if (g0 < neg_max) {
    cg0 = neg_max;
  }
  float cu1 = u1;
  if (u1 > limit) {
    cu1 = limit;
  }
  if (u1 < neg_limit) {
    cu1 = neg_limit;
  }
  float cg1 = g1;
  if (g1 > limit) {
    cg1 = limit;
  }
  if (g1 < neg_max) {
    cg1 = neg_max;
  }
  float2 const up2 = make_float2(cu0, cu1);
  float2 const gate2 = make_float2(cg0, cg1);
  float2 up_fma;
  asm volatile("fma.rn.f32x2 %0, %1, %2, %3;"
               : "=l"(reinterpret_cast<uint64_t &>(up_fma))
               : "l"(reinterpret_cast<uint64_t const &>(up2)),
                 "l"(reinterpret_cast<uint64_t const &>(one2)),
                 "l"(reinterpret_cast<uint64_t const &>(zero2)));
  float2 gate_log2;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(gate_log2))
      : "l"(reinterpret_cast<uint64_t const &>(gate2)),
        "l"(reinterpret_cast<uint64_t const &>(log2e2)));
  float2 neg_gate_log2;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(neg_gate_log2))
      : "l"(reinterpret_cast<uint64_t const &>(neg_one2)),
        "l"(reinterpret_cast<uint64_t const &>(gate_log2)));
  float2 const exp2_v =
      make_float2(approx_exp2(neg_gate_log2.x), approx_exp2(neg_gate_log2.y));
  float2 denom;
  asm volatile("add.f32x2 %0, %1, %2;"
               : "=l"(reinterpret_cast<uint64_t &>(denom))
               : "l"(reinterpret_cast<uint64_t const &>(one2)),
                 "l"(reinterpret_cast<uint64_t const &>(exp2_v)));
  float2 const sig = make_float2(approx_rcp(denom.x), approx_rcp(denom.y));
  float2 silu;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(silu))
      : "l"(reinterpret_cast<uint64_t const &>(gate2)),
        "l"(reinterpret_cast<uint64_t const &>(sig)));
  float2 out;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(out))
      : "l"(reinterpret_cast<uint64_t const &>(up_fma)),
        "l"(reinterpret_cast<uint64_t const &>(silu)));
  return out;
}

__device__ __forceinline__ void
epilogue_tile(uint32_t const warp, uint32_t const lane,
              uint32_t const taddr, uint32_t const mma_full_addr,
              float *const amax_x, int32_t const *const route,
              float const *const clamp, uint16_t *const H, uint8_t *const HS,
              uint32_t const cta_words, uint32_t const m_tile,
              uint32_t const n_tile) {
  int32_t const pair = static_cast<int32_t>(warp * 16u + (lane >> 2u) * 2u);
  int32_t const token0 = static_cast<int32_t>((lane & 3u) * 2u);
  float2 const one2 =
      make_float2(__uint_as_float(1065353216u), __uint_as_float(1065353216u));
  float2 const neg_one2 =
      make_float2(__uint_as_float(3212836864u), __uint_as_float(3212836864u));
  float2 const zero2 = make_float2(0.0f, 0.0f);
  float2 const log2e2 =
      make_float2(__uint_as_float(1069066811u), __uint_as_float(1069066811u));
  float2 const rcp448_2 =
      make_float2(__uint_as_float(991054117u), __uint_as_float(991054117u));
  float const neg_max = __uint_as_float(4286578687u);

  uint32_t const expert = static_cast<uint32_t>(route[4u + n_tile]);
  int32_t const valid_rows =
      static_cast<int32_t>(static_cast<uint32_t>(route[4u + cta_words + n_tile]) -
                           n_tile * 8u);
  float const limit = clamp[expert];
  float const neg_limit = -limit;

  mbarrier_wait(mma_full_addr, 0u);
  asm volatile("tcgen05.fence::after_thread_sync;");

  float tmem_lo[4];
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32"
               " {%0, %1, %2, %3}, [%4];"
               : "=r"(*reinterpret_cast<uint32_t *>(&tmem_lo[0])),
                 "=r"(*reinterpret_cast<uint32_t *>(&tmem_lo[1])),
                 "=r"(*reinterpret_cast<uint32_t *>(&tmem_lo[2])),
                 "=r"(*reinterpret_cast<uint32_t *>(&tmem_lo[3]))
               : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;");
  float tmem_hi[4];
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32"
               " {%0, %1, %2, %3}, [%4];"
               : "=r"(*reinterpret_cast<uint32_t *>(&tmem_hi[0])),
                 "=r"(*reinterpret_cast<uint32_t *>(&tmem_hi[1])),
                 "=r"(*reinterpret_cast<uint32_t *>(&tmem_hi[2])),
                 "=r"(*reinterpret_cast<uint32_t *>(&tmem_hi[3]))
               : "r"(taddr + 1048576u));
  asm volatile("tcgen05.wait::ld.sync.aligned;");
  asm volatile("tcgen05.fence::before_thread_sync;");

  float2 const swiglu_lo =
      clamped_swiglu_pair(tmem_lo[0], tmem_lo[1], tmem_lo[2], tmem_lo[3], limit,
                          neg_limit, neg_max, one2, neg_one2, zero2, log2e2);
  float2 const swiglu_hi =
      clamped_swiglu_pair(tmem_hi[0], tmem_hi[1], tmem_hi[2], tmem_hi[3], limit,
                          neg_limit, neg_max, one2, neg_one2, zero2, log2e2);

  float m0 = fmaxf(fabsf(swiglu_lo.x), fabsf(swiglu_hi.x));
  m0 = fmaxf(fabsf(m0), 0.0f);
  m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 16));
  m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 8));
  m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 4));

  float m1 = fmaxf(fabsf(swiglu_lo.y), fabsf(swiglu_hi.y));
  m1 = fmaxf(fabsf(m1), 0.0f);
  m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 16));
  m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 8));
  m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 4));

  if (lane < 4u) {
    amax_x[warp * 8u + static_cast<uint32_t>(token0)] = m0;
    amax_x[warp * 8u + static_cast<uint32_t>(token0) + 1u] = m1;
  }
  asm volatile("barrier.sync 7, 128;" ::: "memory");

  uint32_t const partner = warp ^ 1u;
  float const block_max0 =
      fmaxf(m0, amax_x[partner * 8u + static_cast<uint32_t>(token0)]);
  float numerator0 = block_max0;
  if (block_max0 == 0.0f) {
    numerator0 = __uint_as_float(1138753536u);
  }
  float const block_max1 =
      fmaxf(m1, amax_x[partner * 8u + static_cast<uint32_t>(token0) + 1u]);
  float numerator1 = block_max1;
  if (block_max1 == 0.0f) {
    numerator1 = __uint_as_float(1138753536u);
  }
  float2 const num2 = make_float2(numerator0, numerator1);
  float2 scaled_num;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(scaled_num))
      : "l"(reinterpret_cast<uint64_t const &>(num2)),
        "l"(reinterpret_cast<uint64_t const &>(rcp448_2)));

  auto encode_ue8m0 = [](float const val, uint32_t &code_out,
                         uint32_t &inv_out) {
    uint32_t const bits = as_u32(val);
    uint32_t const exponent = (bits >> 23u) & 255u;
    uint32_t const mantissa = bits & 8388607u;
    uint32_t code = exponent;
    if (mantissa != 0u) {
      if (exponent != 254u) {
        if (exponent != 0u) {
          code = exponent + 1u;
        }
        if (exponent == 0u && mantissa > 4194304u) {
          code = 1u;
        }
      }
    }
    if (exponent == 255u) {
      code = 255u;
    }
    uint32_t inv = (254u - code) << 23u;
    if (code == 254u) {
      inv = 4194304u;
    }
    code_out = code;
    inv_out = inv;
  };

  uint32_t code0, inv0;
  uint32_t code1, inv1;
  encode_ue8m0(scaled_num.x, code0, inv0);
  encode_ue8m0(scaled_num.y, code1, inv1);

  uint16_t packed0;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(packed0)
      : "f"(swiglu_hi.x * __uint_as_float(inv0)),
        "f"(swiglu_lo.x * __uint_as_float(inv0)));
  if (token0 < valid_rows) {
    H[((n_tile * 8u + static_cast<uint32_t>(token0)) * 640u + m_tile * 64u +
       static_cast<uint32_t>(pair)) /
      2u] = packed0;
  }

  uint16_t packed1;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(packed1)
      : "f"(swiglu_hi.y * __uint_as_float(inv1)),
        "f"(swiglu_lo.y * __uint_as_float(inv1)));
  if (token0 + 1 < valid_rows) {
    H[((n_tile * 8u + static_cast<uint32_t>(token0 + 1)) * 640u + m_tile * 64u +
       static_cast<uint32_t>(pair)) /
      2u] = packed1;
  }

  if ((warp & 1u) == 0u && lane < 8u) {
    int32_t const token = static_cast<int32_t>((lane & 3u) * 2u + (lane >> 2u));
    uint32_t const block = m_tile * 2u + (warp >> 1u);
    uint32_t const code_sel = (lane >= 4u) ? code1 : code0;
    if (token < valid_rows) {
      HS[n_tile * 160u + (block >> 2u) * 32u +
         static_cast<uint32_t>(token) * 4u + (block & 3u)] =
          static_cast<uint8_t>(code_sel);
    }
  }

  // Zero-pad columns 576..639 (and set their 2 UE8M0 scale blocks to 127) for
  // GEMM2's K=640 tile.
  if (m_tile == 8u) {
    uint32_t const thread = warp * 32u + lane;
    int32_t const pad_row = static_cast<int32_t>(thread >> 4u);
    if (pad_row < valid_rows) {
      uint32_t const base =
          ((n_tile * 8u + static_cast<uint32_t>(pad_row)) * 640u + 576u +
           (thread & 15u) * 4u) /
          2u;
      H[base] = 0u;
      H[base + 1u] = 0u;
    }
    if (thread < 16u) {
      int32_t const pad_token = static_cast<int32_t>(thread >> 1u);
      uint32_t const pad_block = 18u + (thread & 1u);
      if (pad_token < valid_rows) {
        HS[n_tile * 160u + (pad_block >> 2u) * 32u +
           static_cast<uint32_t>(pad_token) * 4u + (pad_block & 3u)] = 127u;
      }
    }
  }
}

__device__ __forceinline__ void
load_b_tile(uint32_t const lane, uint8_t const *const X,
            uint8_t const *const XS, int32_t const *const route,
            uint32_t const cta_words, uint32_t const n_tile,
            uint32_t const smem_b_addr, uint32_t const smem_sfb_addr,
            uint32_t const k_done_addr, uint32_t const ab_full_addr) {
  int32_t const valid_rows =
      static_cast<int32_t>(static_cast<uint32_t>(route[4u + cta_words + n_tile]) -
                           n_tile * 8u);
  uint32_t const row0 = lane >> 3u;
  uint32_t const row1 = row0 + 4u;
  uint32_t const chunk16 = lane & 7u;
  uint32_t const p0 = (static_cast<int32_t>(row0) < valid_rows) ? 1u : 0u;
  uint32_t const p1 = (static_cast<int32_t>(row1) < valid_rows) ? 1u : 0u;
  uint32_t const routed0 =
      p0 ? static_cast<uint32_t>(route[4u + 2u * cta_words + n_tile * 8u + row0])
         : 0u;
  uint32_t const routed1 =
      p1 ? static_cast<uint32_t>(route[4u + 2u * cta_words + n_tile * 8u + row1])
         : 0u;

  uint32_t const sf_row = lane & 7u;
  uint32_t const sf_grp = lane >> 3u;
  uint32_t const p_sf =
      (lane < 8u * kKChunks && static_cast<int32_t>(sf_row) < valid_rows) ? 1u
                                                                          : 0u;
  uint32_t const routed_sf =
      p_sf ? static_cast<uint32_t>(
                 route[4u + 2u * cta_words + n_tile * 8u + sf_row])
           : 0u;

  uint32_t stage = 0u;
  uint32_t phase_k_done = 1u;

#pragma unroll 1
  for (uint32_t iter_k = 0u; iter_k < kKIters; ++iter_k) {
    mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
    uint32_t const dst_b = smem_b_addr + stage * kSmemBStageBytes;
#pragma unroll
    for (uint32_t atom = 0u; atom < kKChunks; ++atom) {
      uint32_t const k_byte = (iter_k * kKChunks + atom) * 128u + chunk16 * 16u;
      asm volatile("{\n\t"
                   ".reg .pred p;\n\t"
                   "setp.ne.b32 p, %0, 0;\n\t"
                   "@p cp.async.ca.shared::cta.global [%1], [%2], 16;\n\t"
                   "}" ::"r"(p0),
                   "r"(dst_b + atom * 1024u + row0 * 128u +
                       (chunk16 ^ row0) * 16u),
                   "l"(X + routed0 * kHidden + k_byte));
      asm volatile("{\n\t"
                   ".reg .pred p;\n\t"
                   "setp.ne.b32 p, %0, 0;\n\t"
                   "@p cp.async.ca.shared::cta.global [%1], [%2], 16;\n\t"
                   "}" ::"r"(p1),
                   "r"(dst_b + atom * 1024u + row1 * 128u +
                       (chunk16 ^ row1) * 16u),
                   "l"(X + routed1 * kHidden + k_byte));
    }
    asm volatile("{\n\t"
                 ".reg .pred p;\n\t"
                 "setp.ne.b32 p, %0, 0;\n\t"
                 "@p cp.async.ca.shared::cta.global [%1], [%2], 4;\n\t"
                 "}" ::"r"(p_sf),
                 "r"(smem_sfb_addr + stage * kSmemSfbStageBytes + sf_row * 16u +
                     sf_grp * 8u),
                 "l"(XS + routed_sf * 160u + (iter_k * kKChunks + sf_grp) * 4u));
    asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];" ::"r"(
                     ab_full_addr + stage * 8u)
                 : "memory");
    __syncwarp();
    if (elect_sync()) {
      mbarrier_arrive(ab_full_addr + stage * 8u);
    }
    stage += 1u;
    if (stage == kStages) {
      stage = 0u;
      phase_k_done ^= 1u;
    }
  }
}

__device__ __forceinline__ void
load_a_tile(CUtensorMap const *const A, CUtensorMap const *const SFA,
            int32_t const *const route, uint32_t const m_tile,
            uint32_t const n_tile, uint32_t const smem_a_addr,
            uint32_t const smem_sfa_addr, uint32_t const k_done_addr,
            uint32_t const ab_full_addr) {
  uint32_t const expert = static_cast<uint32_t>(route[4u + n_tile]);
  uint32_t const row_tile = expert * 10u + m_tile;
  constexpr uint32_t kTxBytes = kKChunks * (8192u + 512u);

  uint32_t stage = 0u;
  uint32_t phase_k_done = 1u;

#pragma unroll 1
  for (uint32_t iter_k = 0u; iter_k < kKIters; ++iter_k) {
    mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
    if (elect_sync()) {
      asm volatile("cp.async.bulk.tensor.4d.shared::cta.global."
                   "mbarrier::complete_tx::bytes.L2::cache_hint"
                   " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;" ::"r"(
                       smem_a_addr + stage * kSmemAStageBytes),
                   "l"(A), "r"(0u), "r"(m_tile * 128u), "r"(iter_k * kKChunks),
                   "r"(expert), "r"(ab_full_addr + stage * 8u),
                   "l"(0x12F0000000000000ULL)
                   : "memory");
      asm volatile("cp.async.bulk.tensor.2d.shared::cta.global."
                   "mbarrier::complete_tx::bytes.L2::cache_hint"
                   " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(
                       smem_sfa_addr + stage * kSmemSfaStageBytes),
                   "l"(SFA), "r"(0u),
                   "r"((row_tile * kTotalKChunks + iter_k * kKChunks) * 2u),
                   "r"(ab_full_addr + stage * 8u), "l"(0x12F0000000000000ULL)
                   : "memory");
      mbarrier_arrive_expect_tx(ab_full_addr + stage * 8u, kTxBytes);
    }
    stage += 1u;
    if (stage == kStages) {
      stage = 0u;
      phase_k_done ^= 1u;
    }
  }
}

__device__ __forceinline__ void
mma_tile(uint32_t const tmem_accum, uint32_t const tmem_sfa,
         uint32_t const tmem_sfb, uint32_t const smem_a_addr,
         uint32_t const smem_b_addr, uint32_t const smem_sfa_addr,
         uint32_t const smem_sfb_addr, uint32_t const ab_full_addr,
         uint32_t const k_done_addr, uint32_t const mma_full_addr) {
  uint32_t stage = 0u;
  uint32_t phase_ab_full = 0u;

#pragma unroll 1
  for (uint32_t iter_k = 0u; iter_k < kKIters; ++iter_k) {
    mbarrier_wait(ab_full_addr + stage * 8u, phase_ab_full);
    asm volatile("tcgen05.fence::after_thread_sync;");
    if (elect_sync()) {
#pragma unroll
      for (uint32_t grp = 0u; grp < kKChunks; ++grp) {
        uint64_t const sfa_desc =
            (((static_cast<uint64_t>(smem_sfa_addr +
                                     stage * kSmemSfaStageBytes + grp * 512u)) &
              0x3FFFFULL) >>
             4ULL) |
            ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
        asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                         tmem_sfa + stage * kTmemSfaStageCols + grp * 4u),
                     "l"(sfa_desc)
                     : "memory");
      }
      uint64_t const sfb_desc =
          (((static_cast<uint64_t>(smem_sfb_addr +
                                   stage * kSmemSfbStageBytes)) &
            0x3FFFFULL) >>
           4ULL) |
          ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
      asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                       tmem_sfb + stage * 4u),
                   "l"(sfb_desc)
                   : "memory");
    }
#pragma unroll
    for (uint32_t grp = 0u; grp < kKChunks; ++grp) {
      uint32_t const a_lo = make_warp_uniform(
          (((smem_a_addr + grp * 16384u) >> 4u) & 0x3FFFu) +
          stage * (kKChunks * 1024u));
      uint32_t const b_lo = make_warp_uniform(
          (((smem_b_addr + grp * 1024u) >> 4u) & 0x3FFFu) +
          stage * (kKChunks * 64u));
      if (elect_sync()) {
        uint64_t const a_desc =
            static_cast<uint64_t>(a_lo) | (0x40004040ULL << 32ULL);
        uint64_t const b_desc =
            static_cast<uint64_t>(b_lo) | (0x40004040ULL << 32ULL);
        uint32_t const sfa_c = tmem_sfa + stage * kTmemSfaStageCols + grp * 4u;
        uint32_t const sfb_c = tmem_sfb + stage * 4u + grp * 2u;
        tcgen05_mma_mxf8_bs(tmem_accum, a_desc + 0u, b_desc + 0u, 0x08820280u,
                            sfa_c, sfb_c,
                            (iter_k == 0u && grp == 0u) ? 0u : 1u);
        tcgen05_mma_mxf8_bs(tmem_accum, a_desc + 2u, b_desc + 2u, 0x28820290u,
                            sfa_c, sfb_c, 1u);
        tcgen05_mma_mxf8_bs(tmem_accum, a_desc + 4u, b_desc + 4u, 0x488202a0u,
                            sfa_c, sfb_c, 1u);
        tcgen05_mma_mxf8_bs(tmem_accum, a_desc + 6u, b_desc + 6u, 0x688202b0u,
                            sfa_c, sfb_c, 1u);
      }
    }
    if (iter_k == kKIters - 1u) {
      elect_commit2(k_done_addr + stage * 8u, mma_full_addr);
    } else {
      elect_commit(k_done_addr + stage * 8u);
    }
    stage += 1u;
    if (stage == kStages) {
      stage = 0u;
      phase_ab_full ^= 1u;
    }
  }
}

__device__ __forceinline__ void
drain_idle_ctas(uint32_t const drain_mbar_addr,
                uint32_t const drain_resp_addr) {
  uint32_t const rounds = (gridDim.x * gridDim.y + 3u) / 4u + 1u;
  uint32_t phase = 0u;
#pragma unroll 1
  for (uint32_t r = 0u; r < rounds; ++r) {
    if (elect_sync()) {
      mbarrier_arrive_expect_tx(drain_mbar_addr, 64u);
#pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        asm volatile("fence.proxy.async.shared::cta;\n\t"
                     "clusterlaunchcontrol.try_cancel.async.shared::cta"
                     ".mbarrier::complete_tx::bytes.b128 [%0], [%1];" ::"r"(
                         drain_resp_addr + j * 16u),
                     "r"(drain_mbar_addr)
                     : "memory");
      }
    }
    mbarrier_wait(drain_mbar_addr, phase);
    uint32_t canceled = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      uint32_t valid = 0u;
      asm volatile("{\n\t"
                   ".reg .pred p1;\n\t"
                   ".reg .b128 clc_r;\n\t"
                   "ld.shared.b128 clc_r, [%1];\n\t"
                   "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 "
                   "p1, clc_r;\n\t"
                   "selp.u32 %0, 1, 0, p1;\n\t"
                   "}"
                   : "=r"(valid)
                   : "r"(drain_resp_addr + j * 16u)
                   : "memory");
      canceled += valid;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    phase ^= 1u;
    if (canceled == 0u) {
      break;
    }
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256, 2) void
dsv41_routed_expert_gemm1_2cta(
    __grid_constant__ CUtensorMap const A,
    __grid_constant__ CUtensorMap const SFA,
    uint8_t const *__restrict__ const X, uint8_t const *__restrict__ const XS,
    int32_t const *__restrict__ const route,
    float const *__restrict__ const clamp, uint16_t *__restrict__ const H,
    uint8_t *__restrict__ const HS, int32_t const cta_words_i) {
  uint32_t const tid = threadIdx.x;
  uint32_t const warp = make_warp_uniform(tid >> 5u);
  uint32_t const lane = tid & 31u;
  uint32_t const cta_words = static_cast<uint32_t>(cta_words_i);

  extern __shared__ __align__(1024) char smem_raw[];
  uint32_t const smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

  uint32_t const ab_full_addr = smem + kMbarAbFullOff;
  uint32_t const k_done_addr = smem + kMbarKDoneOff;
  uint32_t const mma_full_addr = smem + kMbarMmaFullOff;
  uint32_t const drain_full_addr = smem + kMbarDrainFullOff;
  uint32_t const drain_resp_addr = smem + kDrainRespOff;

  uint32_t const smem_a_addr = smem + kSmemAOff;
  uint32_t const smem_b_addr = smem + kSmemBOff;
  uint32_t const smem_sfa_addr = smem + kSmemSfaOff;
  uint32_t const smem_sfb_addr = smem + kSmemSfbOff;
  float *const amax_x = reinterpret_cast<float *>(smem_raw + kAmaxXOff);

  if (warp == 5u) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&A))
                 : "memory");
    asm volatile("prefetch.tensormap [%0];" ::"l"(
                     reinterpret_cast<uint64_t>(&SFA))
                 : "memory");
  }

  if (warp == 4u) {
    uint32_t const zero = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::"r"(
                       smem_sfb_addr + s * kSmemSfbStageBytes + lane * 16u),
                   "r"(zero), "r"(zero), "r"(zero), "r"(zero)
                   : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }

  if (warp == 0u && elect_sync()) {
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      mbarrier_init(ab_full_addr + s * 8u, 2u);
      mbarrier_init(k_done_addr + s * 8u, 1u);
    }
    mbarrier_init(mma_full_addr, 1u);
    mbarrier_init(drain_full_addr, 1u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }

  volatile uint32_t *const tmem_addr_storage =
      reinterpret_cast<volatile uint32_t *>(smem_raw + kTmemStorageOff);
  if (warp == 0u) {
    asm volatile(
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::
            "r"(smem + kTmemStorageOff),
        "r"(kTmemAllocCols)
        : "memory");
    __syncwarp();
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }

  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  uint32_t const taddr = tmem_addr_storage[0];
  uint32_t const tmem_accum = taddr + kTmemAccumOff;
  uint32_t const tmem_sfa = taddr + kTmemSfaOff;
  uint32_t const tmem_sfb = taddr + kTmemSfbOff;

  uint32_t const init_m = blockIdx.x;
  uint32_t const init_n = blockIdx.y;

  if (warp <= 3u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (init_n < static_cast<uint32_t>(route[1])) {
      epilogue_tile(warp, lane, taddr, mma_full_addr, amax_x, route, clamp, H,
                    HS, cta_words, init_m, init_n);
    }
  }

  if (warp == 4u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (init_n < static_cast<uint32_t>(route[1])) {
      load_b_tile(lane, X, XS, route, cta_words, init_n, smem_b_addr,
                  smem_sfb_addr, k_done_addr, ab_full_addr);
    }
  }

  if (warp == 5u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (init_n < static_cast<uint32_t>(route[1])) {
      load_a_tile(&A, &SFA, route, init_m, init_n, smem_a_addr, smem_sfa_addr,
                  k_done_addr, ab_full_addr);
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
  }

  if (warp == 6u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (init_n < static_cast<uint32_t>(route[1])) {
      mma_tile(tmem_accum, tmem_sfa, tmem_sfb, smem_a_addr, smem_b_addr,
               smem_sfa_addr, smem_sfb_addr, ab_full_addr, k_done_addr,
               mma_full_addr);
    }
  }

  if (warp == 7u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (init_n >= static_cast<uint32_t>(route[1])) {
      drain_idle_ctas(drain_full_addr, drain_resp_addr);
    }
  }

  __syncthreads();

  if (warp == 0u) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(
                     tmem_addr_storage[0]),
                 "r"(kTmemAllocCols));
  }
}
