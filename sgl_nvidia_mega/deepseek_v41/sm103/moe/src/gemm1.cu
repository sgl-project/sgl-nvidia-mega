// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SM103 1-CTA/SM routed-expert GEMM1 + clamped SwiGLU + MXFP8 quantize.
// K=256 with a 6-stage unified TMA/cp.async pipeline (219,136 B SMEM, 128 TMEM
// cols, 224 threads), persistent static stride, and early PDL release.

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
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace {

constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kTotalKChunks = 40u;
constexpr uint32_t kKChunks = 2u;
constexpr uint32_t kKIters = kTotalKChunks / kKChunks;
constexpr uint32_t kStages = 6u;
constexpr uint32_t kEarlyLdIter = 14u;

constexpr uint32_t kSmemAStageBytes = 32768u;
constexpr uint32_t kSmemBStageBytes = 2048u;
constexpr uint32_t kSmemSfaStageBytes = 1024u;
constexpr uint32_t kSmemSfbStageBytes = 512u;
constexpr uint32_t kTxBytes = 16384u + 1024u;

constexpr uint32_t kAbFullOff = 0u;
constexpr uint32_t kKDoneOff = kAbFullOff + kStages * 8u;
constexpr uint32_t kMmaFullOff = kKDoneOff + kStages * 8u;
constexpr uint32_t kMmaFreeOff = kMmaFullOff + 16u;
constexpr uint32_t kTmemStorageOff = 384u;
constexpr uint32_t kAmaxXOff = 512u;

constexpr uint32_t kSmemAOff = 1024u;
constexpr uint32_t kSmemBOff = kSmemAOff + kStages * kSmemAStageBytes;
constexpr uint32_t kSmemSfaOff = kSmemBOff + kStages * kSmemBStageBytes;
constexpr uint32_t kSmemSfbOff = kSmemSfaOff + kStages * kSmemSfaStageBytes;
constexpr uint32_t kSmemTotalBytes =
    ((kSmemSfbOff + kStages * kSmemSfbStageBytes + 1023u) / 1024u) * 1024u;

static_assert(kSmemTotalBytes == 219136u, "gemm1 shared_memory_bytes mismatch");

constexpr uint32_t kTmemAccumOff = 0u;
constexpr uint32_t kTmemSfaOff = 16u;
constexpr uint32_t kTmemSfbOff = kTmemSfaOff + kStages * 8u;
constexpr uint32_t kTmemAllocCols = 128u;

__device__ __forceinline__ uint32_t elect_sync() {
  uint32_t pred = 0u;
  asm volatile("{\n\t"
               ".reg .pred %%px;\n\t"
               "elect.sync _|%%px, %1;\n\t"
               "@%%px mov.s32 %0, 1;\n\t"
               "}\n"
               : "+r"(pred)
               : "r"(0xFFFFFFFFu));
  return pred;
}

__device__ __forceinline__ void mbarrier_init(uint32_t const addr,
                                              uint32_t const count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count)
               : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint32_t const addr,
                                              uint32_t const phase) {
  asm volatile("{\n\t"
               ".reg .pred P1;\n\t"
               "LAB_WAIT:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64"
               " P1, [%0], %1;\n\t"
               "@P1 bra.uni DONE_WAIT;\n\t"
               "bra.uni LAB_WAIT;\n\t"
               "DONE_WAIT:\n\t"
               "}\n" ::"r"(addr),
               "r"(phase)
               : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint32_t const addr) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(addr)
               : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t const addr,
                                                          uint32_t const bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" ::
          "r"(addr),
      "r"(bytes)
      : "memory");
}

__device__ __forceinline__ void elect_commit(uint32_t const addr) {
  asm volatile("{\n\t"
               ".reg .pred leader;\n\t"
               "elect.sync _|leader, 0xFFFFFFFF;\n\t"
               "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
               ".shared::cluster.b64 [%0];\n\t"
               "}\n" ::"r"(addr)
               : "memory");
}

__device__ __forceinline__ void elect_commit2(uint32_t const addr0,
                                              uint32_t const addr1) {
  asm volatile("{\n\t"
               ".reg .pred leader;\n\t"
               "elect.sync _|leader, 0xFFFFFFFF;\n\t"
               "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
               ".shared::cluster.b64 [%0];\n\t"
               "@leader tcgen05.commit.cta_group::1.mbarrier::arrive::one"
               ".shared::cluster.b64 [%1];\n\t"
               "}\n" ::"r"(addr0),
               "r"(addr1)
               : "memory");
}

__device__ __forceinline__ void
tcgen05_mma_mxf8_bs(uint32_t const taddr, uint64_t const a_desc,
                    uint64_t const b_desc, uint32_t const i_desc,
                    uint32_t const sfa_taddr, uint32_t const sfb_taddr,
                    uint32_t const enable_input_d) {
  asm volatile("{\n\t"
               ".reg .pred p;\n\t"
               "setp.ne.b32 p, %6, 0;\n\t"
               "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
               " [%0], %1, %2, %3, [%4], [%5], p;\n\t"
               "}\n" ::"r"(taddr),
               "l"(a_desc), "l"(b_desc), "r"(i_desc), "r"(sfa_taddr),
               "r"(sfb_taddr), "r"(enable_input_d));
}

__device__ __forceinline__ uint32_t make_warp_uniform(uint32_t const val) {
  uint32_t result = 0u;
  asm volatile("shfl.sync.idx.b32 %0, %1, 0, 0x1f, 0xffffffff;"
               : "=r"(result)
               : "r"(val));
  return result;
}

__device__ __forceinline__ float approx_exp2(float const x) {
  float y = 0.0f;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float approx_rcp(float const x) {
  float y = 0.0f;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t f32_bits(float const v) {
  uint32_t u = 0u;
  asm("mov.b32 %0, %1;" : "=r"(u) : "f"(v));
  return u;
}

__device__ __forceinline__ float2
swiglu_pair(float const u0, float const g0, float const u1, float const g1,
            float const limit, float const neg_limit, float const neg_max,
            float2 const one2, float2 const neg_one2, float2 const zero2,
            float2 const log2e2) {
  float cu0 = (u0 > limit) ? limit : u0;
  if (cu0 < neg_limit) {
    cu0 = neg_limit;
  }
  float cg0 = (g0 > limit) ? limit : g0;
  if (cg0 < neg_max) {
    cg0 = neg_max;
  }
  float cu1 = (u1 > limit) ? limit : u1;
  if (cu1 < neg_limit) {
    cu1 = neg_limit;
  }
  float cg1 = (g1 > limit) ? limit : g1;
  if (cg1 < neg_max) {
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

  float2 gl2;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(gl2))
      : "l"(reinterpret_cast<uint64_t const &>(gate2)),
        "l"(reinterpret_cast<uint64_t const &>(log2e2)));

  float2 ngl2;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(ngl2))
      : "l"(reinterpret_cast<uint64_t const &>(neg_one2)),
        "l"(reinterpret_cast<uint64_t const &>(gl2)));

  float2 const e2 = make_float2(approx_exp2(ngl2.x), approx_exp2(ngl2.y));

  float2 denom;
  asm volatile("add.f32x2 %0, %1, %2;"
               : "=l"(reinterpret_cast<uint64_t &>(denom))
               : "l"(reinterpret_cast<uint64_t const &>(one2)),
                 "l"(reinterpret_cast<uint64_t const &>(e2)));

  float2 const r2 = make_float2(approx_rcp(denom.x), approx_rcp(denom.y));

  float2 silu;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(silu))
      : "l"(reinterpret_cast<uint64_t const &>(gate2)),
        "l"(reinterpret_cast<uint64_t const &>(r2)));

  float2 out;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(out))
      : "l"(reinterpret_cast<uint64_t const &>(up_fma)),
        "l"(reinterpret_cast<uint64_t const &>(silu)));
  return out;
}

__device__ __forceinline__ void e8m0_code_inv(float const scaled,
                                              uint32_t &code, uint32_t &inv) {
  uint32_t const bits = f32_bits(scaled);
  uint32_t const exponent = (bits >> 23u) & 255u;
  uint32_t const mantissa = bits & 8388607u;
  code = exponent;
  if (mantissa != 0u && exponent != 254u) {
    if (exponent != 0u) {
      code = exponent + 1u;
    } else if (mantissa > 4194304u) {
      code = 1u;
    }
  }
  if (exponent == 255u) {
    code = 255u;
  }
  inv = (code == 254u) ? 4194304u : ((254u - code) << 23u);
}

__device__ __forceinline__ void
epilogue_tile(uint32_t const warp, uint32_t const lane, uint32_t const taddr,
              uint32_t const acc_stage, uint32_t const mma_full_addr,
              uint32_t const phase_mma_full, uint32_t const mma_free_addr,
              float *const amax_x, int32_t const *const route,
              float const *const clamp, uint16_t *__restrict__ const H,
              uint8_t *__restrict__ const HS, uint32_t const cta_words,
              uint32_t const m_tile, uint32_t const n_tile) {
  uint32_t const pair = warp * 16u + (lane >> 2u) * 2u;
  uint32_t const token0 = (lane & 3u) * 2u;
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

  int32_t const expert = route[4u + n_tile];
  int32_t const valid_rows = static_cast<int32_t>(
      static_cast<uint32_t>(route[4u + cta_words + n_tile]) - n_tile * 8u);
  float const limit = clamp[expert];
  float const neg_limit = -limit;

  mbarrier_wait(mma_full_addr + acc_stage * 8u, phase_mma_full);
  asm volatile("tcgen05.fence::after_thread_sync;");
  uint32_t const acc_off = acc_stage * 8u;
  float t0[4];
  float t1[4];
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(*reinterpret_cast<uint32_t *>(&t0[0])),
                 "=r"(*reinterpret_cast<uint32_t *>(&t0[1])),
                 "=r"(*reinterpret_cast<uint32_t *>(&t0[2])),
                 "=r"(*reinterpret_cast<uint32_t *>(&t0[3]))
               : "r"(taddr + acc_off));
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
               : "=r"(*reinterpret_cast<uint32_t *>(&t1[0])),
                 "=r"(*reinterpret_cast<uint32_t *>(&t1[1])),
                 "=r"(*reinterpret_cast<uint32_t *>(&t1[2])),
                 "=r"(*reinterpret_cast<uint32_t *>(&t1[3]))
               : "r"(taddr + 1048576u + acc_off));
  asm volatile("tcgen05.wait::ld.sync.aligned;");
  asm volatile("tcgen05.fence::before_thread_sync;");
  if (elect_sync()) {
    mbarrier_arrive(mma_free_addr + acc_stage * 8u);
  }

  float2 const res0 =
      swiglu_pair(t0[0], t0[2], t0[1], t0[3], limit, neg_limit, neg_max, one2,
                  neg_one2, zero2, log2e2);
  float2 const res1 =
      swiglu_pair(t1[0], t1[2], t1[1], t1[3], limit, neg_limit, neg_max, one2,
                  neg_one2, zero2, log2e2);

  float m0 = fmaxf(fabsf(fmaxf(fabsf(res0.x), fabsf(res1.x))), 0.0f);
  m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 16));
  m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 8));
  m0 = fmaxf(m0, __shfl_xor_sync(0xFFFFFFFFu, m0, 4));
  float m1 = fmaxf(fabsf(fmaxf(fabsf(res0.y), fabsf(res1.y))), 0.0f);
  m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 16));
  m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 8));
  m1 = fmaxf(m1, __shfl_xor_sync(0xFFFFFFFFu, m1, 4));

  uint32_t const amax_base = acc_stage * 32u;
  if (lane < 4u) {
    amax_x[amax_base + warp * 8u + token0] = m0;
    amax_x[amax_base + warp * 8u + token0 + 1u] = m1;
  }
  asm volatile("barrier.sync 7, 128;" ::: "memory");

  uint32_t const partner = warp ^ 1u;
  float const bmax0 = fmaxf(m0, amax_x[amax_base + partner * 8u + token0]);
  float const bmax1 = fmaxf(m1, amax_x[amax_base + partner * 8u + token0 + 1u]);
  float2 const num2 =
      make_float2(bmax0 == 0.0f ? __uint_as_float(1138753536u) : bmax0,
                  bmax1 == 0.0f ? __uint_as_float(1138753536u) : bmax1);

  float2 scaled;
  asm("mul.rn.f32x2 %0, %1, %2;"
      : "=l"(reinterpret_cast<uint64_t &>(scaled))
      : "l"(reinterpret_cast<uint64_t const &>(num2)),
        "l"(reinterpret_cast<uint64_t const &>(rcp448_2)));

  uint32_t code0 = 0u;
  uint32_t inv0 = 0u;
  uint32_t code1 = 0u;
  uint32_t inv1 = 0u;
  e8m0_code_inv(scaled.x, code0, inv0);
  e8m0_code_inv(scaled.y, code1, inv1);

  uint16_t p0 = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(p0)
      : "f"(res1.x * __uint_as_float(inv0)),
        "f"(res0.x * __uint_as_float(inv0)));
  if (static_cast<int32_t>(token0) < valid_rows) {
    H[((n_tile * 8u + token0) * 640u + m_tile * 64u + pair) >> 1u] = p0;
  }

  uint16_t p1 = 0u;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(p1)
      : "f"(res1.y * __uint_as_float(inv1)),
        "f"(res0.y * __uint_as_float(inv1)));
  if (static_cast<int32_t>(token0 + 1u) < valid_rows) {
    H[((n_tile * 8u + token0 + 1u) * 640u + m_tile * 64u + pair) >> 1u] = p1;
  }

  if ((warp & 1u) == 0u && lane < 8u) {
    uint32_t const tok = (lane & 3u) * 2u + (lane >> 2u);
    uint32_t const blk = m_tile * 2u + (warp >> 1u);
    if (static_cast<int32_t>(tok) < valid_rows) {
      HS[n_tile * 160u + (blk >> 2u) * 32u + tok * 4u + (blk & 3u)] =
          static_cast<uint8_t>(lane >= 4u ? code1 : code0);
    }
  }

  if (m_tile == 8u) {
    uint32_t const thr = warp * 32u + lane;
    uint32_t const pad_row = thr >> 4u;
    if (static_cast<int32_t>(pad_row) < valid_rows) {
      uint32_t const off =
          ((n_tile * 8u + pad_row) * 640u + 576u + (thr & 15u) * 4u) >> 1u;
      *reinterpret_cast<uint32_t *>(H + off) = 0u;
    }
    if (thr < 16u) {
      uint32_t const pt = thr >> 1u;
      uint32_t const pb = 18u + (thr & 1u);
      if (static_cast<int32_t>(pt) < valid_rows) {
        HS[n_tile * 160u + (pb >> 2u) * 32u + pt * 4u + (pb & 3u)] = 127u;
      }
    }
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(224, 1) void dsv41_routed_expert_gemm1(
    CUtensorMap const __grid_constant__ A,
    CUtensorMap const __grid_constant__ SFA,
    uint8_t const *__restrict__ const X, uint8_t const *__restrict__ const XS,
    int32_t const *const route, float const *const clamp,
    uint16_t *__restrict__ const H, uint8_t *__restrict__ const HS,
    int32_t const cta_words_i32) {
  uint32_t const cta_words = static_cast<uint32_t>(cta_words_i32);
  uint32_t const tid = threadIdx.x;
  uint32_t const warp = make_warp_uniform(tid >> 5u);
  uint32_t const lane = tid & 31u;

  if (warp == 5u) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&A))
                 : "memory");
    asm volatile(
        "prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&SFA))
        : "memory");
  }

  extern __shared__ __align__(1024) char smem_raw[];
  uint32_t const smem =
      static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
  uint32_t const ab_full_addr = smem + kAbFullOff;
  uint32_t const k_done_addr = smem + kKDoneOff;
  uint32_t const mma_full_addr = smem + kMmaFullOff;
  uint32_t const mma_free_addr = smem + kMmaFreeOff;
  uint32_t const smem_a_addr = smem + kSmemAOff;
  uint32_t const smem_b_addr = smem + kSmemBOff;
  uint32_t const smem_sfa_addr = smem + kSmemSfaOff;
  uint32_t const smem_sfb_addr = smem + kSmemSfbOff;
  float *const amax_x = reinterpret_cast<float *>(smem_raw + kAmaxXOff);

  if (warp == 4u) {
    uint32_t const z = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
                       smem_sfb_addr + s * kSmemSfbStageBytes + lane * 16u),
                   "r"(z), "r"(z), "r"(z), "r"(z)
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
    mbarrier_init(mma_full_addr + 0u, 1u);
    mbarrier_init(mma_full_addr + 8u, 1u);
    mbarrier_init(mma_free_addr + 0u, 4u);
    mbarrier_init(mma_free_addr + 8u, 4u);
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

  if (warp <= 3u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t const total_tiles = static_cast<uint32_t>(route[1]) * 9u;
    uint32_t acc_stage = 0u;
    uint32_t phase_mma_full = 0u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      epilogue_tile(warp, lane, taddr, acc_stage, mma_full_addr, phase_mma_full,
                    mma_free_addr, amax_x, route, clamp, H, HS, cta_words,
                    tile % 9u, tile / 9u);
      acc_stage ^= 1u;
      if (acc_stage == 0u) {
        phase_mma_full ^= 1u;
      }
    }
  }

  if (warp == 4u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t const total_tiles = static_cast<uint32_t>(route[1]) * 9u;
    uint32_t stage = 0u;
    uint32_t phase_k_done = 1u;
    uint32_t const sub_r = lane >> 3u;
    uint32_t const c16 = lane & 7u;
    uint32_t const sf_row = lane & 7u;
    uint32_t const sf_grp = lane >> 3u;
    uint32_t const sf_off = (sf_row << 4u) + (sf_grp << 3u);
    uint32_t const r0 = sub_r;
    uint32_t const r1 = sub_r + 4u;
    uint32_t const b_off0 = r0 * 128u + (c16 ^ r0) * 16u;
    uint32_t const b_off1 = r1 * 128u + (c16 ^ r1) * 16u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      uint32_t const n_tile = tile / 9u;
      int32_t const valid_rows = static_cast<int32_t>(
          static_cast<uint32_t>(route[4u + cta_words + n_tile]) - n_tile * 8u);
      uint32_t const p0 = (static_cast<int32_t>(r0) < valid_rows) ? 1u : 0u;
      uint32_t const p1 = (static_cast<int32_t>(r1) < valid_rows) ? 1u : 0u;
      uint32_t const p_sf =
          (sf_grp < kKChunks && static_cast<int32_t>(sf_row) < valid_rows) ? 1u
                                                                           : 0u;
      int32_t const routed0 =
          p0 ? route[4u + 2u * cta_words + n_tile * 8u + r0] : 0;
      int32_t const routed1 =
          p1 ? route[4u + 2u * cta_words + n_tile * 8u + r1] : 0;
      int32_t const routed_sf =
          p_sf ? route[4u + 2u * cta_words + n_tile * 8u + sf_row] : 0;
      uint8_t const *const x0_base =
          X + static_cast<uint32_t>(routed0) * kHidden + c16 * 16u;
      uint8_t const *const x1_base =
          X + static_cast<uint32_t>(routed1) * kHidden + c16 * 16u;
      uint8_t const *const xs_base =
          XS + static_cast<uint32_t>(routed_sf) * 160u + sf_grp * 4u;
#pragma unroll 1
      for (uint32_t iter_k = 0u; iter_k < kKIters; ++iter_k) {
        mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
        uint32_t const dst_b = smem_b_addr + stage * kSmemBStageBytes;
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %0, 0;\n\t"
                     "@p cp.async.ca.shared::cta.global [%1], [%2], 16;\n\t"
                     "}" ::"r"(p0),
                     "r"(dst_b + b_off0), "l"(x0_base + iter_k * 256u));
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %0, 0;\n\t"
                     "@p cp.async.ca.shared::cta.global [%1], [%2], 16;\n\t"
                     "}" ::"r"(p1),
                     "r"(dst_b + b_off1), "l"(x1_base + iter_k * 256u));
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %0, 0;\n\t"
                     "@p cp.async.ca.shared::cta.global [%1], [%2], 16;\n\t"
                     "}" ::"r"(p0),
                     "r"(dst_b + 1024u + b_off0),
                     "l"(x0_base + iter_k * 256u + 128u));
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %0, 0;\n\t"
                     "@p cp.async.ca.shared::cta.global [%1], [%2], 16;\n\t"
                     "}" ::"r"(p1),
                     "r"(dst_b + 1024u + b_off1),
                     "l"(x1_base + iter_k * 256u + 128u));
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %0, 0;\n\t"
                     "@p cp.async.ca.shared::cta.global [%1], [%2], 4;\n\t"
                     "}" ::"r"(p_sf),
                     "r"(smem_sfb_addr + stage * kSmemSfbStageBytes + sf_off),
                     "l"(xs_base + iter_k * 8u));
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
  }

  if (warp == 5u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t const total_tiles = static_cast<uint32_t>(route[1]) * 9u;
    uint32_t stage = 0u;
    uint32_t phase_k_done = 1u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      uint32_t const m_tile = tile % 9u;
      uint32_t const n_tile = tile / 9u;
      uint32_t const expert = static_cast<uint32_t>(route[4u + n_tile]);
      uint32_t const row_tile = expert * 10u + m_tile;
      bool const is_first = (tile == blockIdx.x);
#pragma unroll 1
      for (uint32_t iter_k = 0u; iter_k < kKIters; ++iter_k) {
        mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
        if (elect_sync()) {
          asm volatile("cp.async.bulk.tensor.4d.shared::cta.global."
                       "mbarrier::complete_tx::bytes.L2::cache_hint"
                       " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;" ::"r"(
                           smem_a_addr + stage * kSmemAStageBytes),
                       "l"(&A), "r"(0u), "r"(m_tile * 128u),
                       "r"(iter_k * kKChunks), "r"(expert),
                       "r"(ab_full_addr + stage * 8u), "l"(0x12F0000000000000ULL)
                       : "memory");
          asm volatile("cp.async.bulk.tensor.2d.shared::cta.global."
                       "mbarrier::complete_tx::bytes.L2::cache_hint"
                       " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(
                           smem_sfa_addr + stage * kSmemSfaStageBytes),
                       "l"(&SFA), "r"(0u),
                       "r"((row_tile * kTotalKChunks + iter_k * kKChunks) * 2u),
                       "r"(ab_full_addr + stage * 8u), "l"(0x12F0000000000000ULL)
                       : "memory");
          mbarrier_arrive_expect_tx(ab_full_addr + stage * 8u, kTxBytes);
        }
        if (is_first && iter_k == kEarlyLdIter) {
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        stage += 1u;
        if (stage == kStages) {
          stage = 0u;
          phase_k_done ^= 1u;
        }
      }
    }
  }

  if (warp == 6u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t const total_tiles = static_cast<uint32_t>(route[1]) * 9u;
    uint32_t stage = 0u;
    uint32_t phase_ab_full = 0u;
    uint32_t acc_stage = 0u;
    uint32_t phase_mma_free = 1u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      mbarrier_wait(mma_free_addr + acc_stage * 8u, phase_mma_free);
      uint32_t const acc = tmem_accum + acc_stage * 8u;
#pragma unroll 1
      for (uint32_t iter_k = 0u; iter_k < kKIters; ++iter_k) {
        mbarrier_wait(ab_full_addr + stage * 8u, phase_ab_full);
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (elect_sync()) {
          uint64_t const sfa0 =
              (((static_cast<uint64_t>(smem_sfa_addr + stage * 1024u)) &
                0x3FFFFULL) >>
               4ULL) |
              ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
          uint64_t const sfa1 =
              (((static_cast<uint64_t>(smem_sfa_addr + stage * 1024u + 512u)) &
                0x3FFFFULL) >>
               4ULL) |
              ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
          uint64_t const sfb0 =
              (((static_cast<uint64_t>(smem_sfb_addr + stage * 512u)) &
                0x3FFFFULL) >>
               4ULL) |
              ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
          uint32_t const sc0 = tmem_sfa + stage * 8u;
          uint32_t const sbc = tmem_sfb + stage * 4u;
          asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                           sc0),
                       "l"(sfa0)
                       : "memory");
          asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                           sc0 + 4u),
                       "l"(sfa1)
                       : "memory");
          asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                           sbc),
                       "l"(sfb0)
                       : "memory");

          uint32_t const a0 = ((smem_a_addr >> 4u) & 0x3FFFu) + stage * 2048u;
          uint32_t const b0 = ((smem_b_addr >> 4u) & 0x3FFFu) + stage * 128u;
          uint64_t const ad0 =
              static_cast<uint64_t>(a0) | (0x40004040ULL << 32u);
          uint64_t const bd0 =
              static_cast<uint64_t>(b0) | (0x40004040ULL << 32u);
          tcgen05_mma_mxf8_bs(acc, ad0 + 0u, bd0 + 0u, 0x8820280u, sc0, sbc,
                              (iter_k == 0u) ? 0u : 1u);
          tcgen05_mma_mxf8_bs(acc, ad0 + 2u, bd0 + 2u, 0x28820290u, sc0, sbc,
                              1u);
          tcgen05_mma_mxf8_bs(acc, ad0 + 4u, bd0 + 4u, 0x488202a0u, sc0, sbc,
                              1u);
          tcgen05_mma_mxf8_bs(acc, ad0 + 6u, bd0 + 6u, 0x688202b0u, sc0, sbc,
                              1u);

          uint64_t const ad1 =
              static_cast<uint64_t>(a0 + 1024u) | (0x40004040ULL << 32u);
          uint64_t const bd1 =
              static_cast<uint64_t>(b0 + 64u) | (0x40004040ULL << 32u);
          tcgen05_mma_mxf8_bs(acc, ad1 + 0u, bd1 + 0u, 0x8820280u, sc0 + 4u,
                              sbc + 2u, 1u);
          tcgen05_mma_mxf8_bs(acc, ad1 + 2u, bd1 + 2u, 0x28820290u, sc0 + 4u,
                              sbc + 2u, 1u);
          tcgen05_mma_mxf8_bs(acc, ad1 + 4u, bd1 + 4u, 0x488202a0u, sc0 + 4u,
                              sbc + 2u, 1u);
          tcgen05_mma_mxf8_bs(acc, ad1 + 6u, bd1 + 6u, 0x688202b0u, sc0 + 4u,
                              sbc + 2u, 1u);
        }
        if (iter_k + 1u == kKIters) {
          elect_commit2(k_done_addr + stage * 8u,
                        mma_full_addr + acc_stage * 8u);
        } else {
          elect_commit(k_done_addr + stage * 8u);
        }
        stage += 1u;
        if (stage == kStages) {
          stage = 0u;
          phase_ab_full ^= 1u;
        }
      }
      acc_stage ^= 1u;
      if (acc_stage == 0u) {
        phase_mma_free ^= 1u;
      }
    }
  }

  __syncthreads();
  if (warp == 0u) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(
                     tmem_addr_storage[0]),
                 "r"(kTmemAllocCols));
  }
}
