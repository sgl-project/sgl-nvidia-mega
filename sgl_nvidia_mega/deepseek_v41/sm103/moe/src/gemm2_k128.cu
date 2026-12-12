// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// SM103 2-CTA/SM K=128 routed-expert GEMM2 (bitwise exact with gemm2_pipe.cu).
// 6-stage unified TMA/cp.async pipeline (111,616 B SMEM, 64 TMEM cols, 224
// threads) lets Warp 5 preload an entire 5-chunk tile plus the next tile's
// first chunk during PDL overlap before GEMM1 completes.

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

namespace {

constexpr uint32_t kStages = 6u;
constexpr uint32_t kUnits = 40u;
constexpr uint32_t kKChunks = 5u;

constexpr uint32_t kAbFullOff = 0u;
constexpr uint32_t kKDoneOff = kAbFullOff + kStages * 8u;
constexpr uint32_t kMmaFullOff = kKDoneOff + kStages * 8u;
constexpr uint32_t kMmaFreeOff = kMmaFullOff + 16u;
constexpr uint32_t kTmemStorageOff = 384u;

constexpr uint32_t kSmemAOff = 1024u;
constexpr uint32_t kSmemBOff = kSmemAOff + kStages * 16384u;
constexpr uint32_t kSmemSfaOff = kSmemBOff + kStages * 1024u;
constexpr uint32_t kSmemSfbOff = kSmemSfaOff + kStages * 512u;
constexpr uint32_t kSmemTotalBytes =
    ((kSmemSfbOff + kStages * 512u + 1023u) / 1024u) * 1024u;

static_assert(kSmemTotalBytes == 111616u, "GEMM2_K128_SMEM_BYTES mismatch");

constexpr uint32_t kTmemAccumOff = 0u;
constexpr uint32_t kTmemSfaOff = 16u;
constexpr uint32_t kTmemSfbOff = kTmemSfaOff + kStages * 4u;
constexpr uint32_t kTmemAllocCols = 64u;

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

__device__ __forceinline__ void tma_2d(uint32_t const dst,
                                       void const *const tmap, uint32_t const x,
                                       uint32_t const y, uint32_t const mbar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global."
               "mbarrier::complete_tx::bytes"
               " [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
               "l"(tmap), "r"(x), "r"(y), "r"(mbar)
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

__device__ __forceinline__ uint32_t bf162_u32(float const a, float const b) {
  __nv_bfloat162 const v = __float22bfloat162_rn(make_float2(a, b));
  return *reinterpret_cast<uint32_t const *>(&v);
}

__device__ __forceinline__ void advance_stage(uint32_t &stage,
                                              uint32_t &phase) {
  stage += 1u;
  if (stage == kStages) {
    stage = 0u;
    phase ^= 1u;
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(224, 2) void
dsv41_routed_expert_gemm2_k128(
    CUtensorMap const __grid_constant__ A,
    CUtensorMap const __grid_constant__ SFA,
    CUtensorMap const __grid_constant__ H,
    uint8_t const *__restrict__ const HS, int32_t const *const route,
    uint32_t *__restrict__ const Y, int32_t const cta_words_i32) {
  uint32_t const total_tiles = static_cast<uint32_t>(route[1]) * kUnits;
  if (blockIdx.x >= total_tiles) {
    return;
  }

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
  if (warp == 4u) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(reinterpret_cast<uint64_t>(&H))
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

  if (warp == 4u) {
    uint32_t const z = 0u;
#pragma unroll
    for (uint32_t s = 0u; s < kStages; ++s) {
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(
                       smem_sfb_addr + s * 512u + lane * 16u),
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
    uint32_t const hidden0 = warp * 32u + (lane >> 2u) * 4u;
    uint32_t const token0 = (lane & 3u) * 2u;
    uint32_t acc_stage = 0u;
    uint32_t phase_mma_full = 0u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      uint32_t const n_tile = tile / kUnits;
      uint32_t const m_tile = tile % kUnits;
      int32_t const valid_rows = static_cast<int32_t>(
          static_cast<uint32_t>(route[4u + cta_words + n_tile]) - n_tile * 8u);
      mbarrier_wait(mma_full_addr + acc_stage * 8u, phase_mma_full);
      asm volatile("tcgen05.fence::after_thread_sync;");
      uint32_t const acc_off = acc_stage * 8u;
      float t0[4];
      float t1[4];
      asm volatile(
          "tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
          : "=r"(*reinterpret_cast<uint32_t *>(&t0[0])),
            "=r"(*reinterpret_cast<uint32_t *>(&t0[1])),
            "=r"(*reinterpret_cast<uint32_t *>(&t0[2])),
            "=r"(*reinterpret_cast<uint32_t *>(&t0[3]))
          : "r"(taddr + acc_off));
      asm volatile(
          "tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0, %1, %2, %3}, [%4];"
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

      uint32_t const base_col = (m_tile * 128u + hidden0) >> 1u;
      if (static_cast<int32_t>(token0) < valid_rows) {
        uint32_t const word = (n_tile * 8u + token0) * 2560u + base_col;
        *reinterpret_cast<uint2 *>(Y + word) =
            make_uint2(bf162_u32(t0[0], t0[2]), bf162_u32(t1[0], t1[2]));
      }
      if (static_cast<int32_t>(token0 + 1u) < valid_rows) {
        uint32_t const word = (n_tile * 8u + token0 + 1u) * 2560u + base_col;
        *reinterpret_cast<uint2 *>(Y + word) =
            make_uint2(bf162_u32(t0[1], t0[3]), bf162_u32(t1[1], t1[3]));
      }
      acc_stage ^= 1u;
      if (acc_stage == 0u) {
        phase_mma_full ^= 1u;
      }
    }
  }

  if (warp == 4u) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint32_t const sf_row = lane & 7u;
    uint32_t stage = 0u;
    uint32_t phase_k_done = 1u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      uint32_t const n_tile = tile / kUnits;
      int32_t const valid_rows = static_cast<int32_t>(
          static_cast<uint32_t>(route[4u + cta_words + n_tile]) - n_tile * 8u);
      uint32_t const p_sf =
          (lane < 8u && static_cast<int32_t>(sf_row) < valid_rows) ? 1u : 0u;
      uint8_t const *const hs_base = HS + n_tile * 160u + lane * 4u;
      uint32_t const h_y = n_tile * 8u;
#pragma unroll
      for (uint32_t ki = 0u; ki < kKChunks; ++ki) {
        mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
        asm volatile("{\n\t"
                     ".reg .pred p;\n\t"
                     "setp.ne.b32 p, %0, 0;\n\t"
                     "@p cp.async.ca.shared::cta.global [%1], [%2], 4;\n\t"
                     "}" ::"r"(p_sf),
                     "r"(smem_sfb_addr + stage * 512u + sf_row * 16u),
                     "l"(hs_base + ki * 32u));
        asm volatile("cp.async.mbarrier.arrive.shared::cta.b64 [%0];" ::"r"(
                         ab_full_addr + stage * 8u)
                     : "memory");
        __syncwarp();
        if (elect_sync()) {
          tma_2d(smem_b_addr + stage * 1024u, &H, ki * 128u, h_y,
                 ab_full_addr + stage * 8u);
          mbarrier_arrive_expect_tx(ab_full_addr + stage * 8u, 1024u);
        }
        advance_stage(stage, phase_k_done);
      }
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }

  if (warp == 5u) {
    uint32_t stage = 0u;
    uint32_t phase_k_done = 1u;
    bool const use_evict = (total_tiles <= 2u * gridDim.x);
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      uint32_t const n_tile = tile / kUnits;
      uint32_t const m_tile = tile % kUnits;
      uint32_t const expert = static_cast<uint32_t>(route[4u + n_tile]);
      uint32_t const row_tile = expert * kUnits + m_tile;
      uint32_t const m_coord = m_tile * 128u;
      if (use_evict) {
#pragma unroll
        for (uint32_t ki = 0u; ki < kKChunks; ++ki) {
          mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
          if (elect_sync()) {
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global."
                         "mbarrier::complete_tx::bytes.L2::cache_hint"
                         " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;" ::"r"(
                             smem_a_addr + stage * 16384u),
                         "l"(&A), "r"(0u), "r"(m_coord), "r"(ki), "r"(expert),
                         "r"(ab_full_addr + stage * 8u),
                         "l"(0x12F0000000000000ULL)
                         : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global."
                         "mbarrier::complete_tx::bytes.L2::cache_hint"
                         " [%0], [%1, {%2, %3}], [%4], %5;" ::"r"(
                             smem_sfa_addr + stage * 512u),
                         "l"(&SFA), "r"(0u), "r"((row_tile * 5u + ki) * 2u),
                         "r"(ab_full_addr + stage * 8u),
                         "l"(0x12F0000000000000ULL)
                         : "memory");
            mbarrier_arrive_expect_tx(ab_full_addr + stage * 8u, 8704u);
          }
          advance_stage(stage, phase_k_done);
        }
      } else {
#pragma unroll
        for (uint32_t ki = 0u; ki < kKChunks; ++ki) {
          mbarrier_wait(k_done_addr + stage * 8u, phase_k_done);
          if (elect_sync()) {
            asm volatile("cp.async.bulk.tensor.4d.shared::cta.global."
                         "mbarrier::complete_tx::bytes"
                         " [%0], [%1, {%2, %3, %4, %5}], [%6];" ::"r"(
                             smem_a_addr + stage * 16384u),
                         "l"(&A), "r"(0u), "r"(m_coord), "r"(ki), "r"(expert),
                         "r"(ab_full_addr + stage * 8u)
                         : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cta.global."
                         "mbarrier::complete_tx::bytes"
                         " [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_sfa_addr +
                                                               stage * 512u),
                         "l"(&SFA), "r"(0u), "r"((row_tile * 5u + ki) * 2u),
                         "r"(ab_full_addr + stage * 8u)
                         : "memory");
            mbarrier_arrive_expect_tx(ab_full_addr + stage * 8u, 8704u);
          }
          advance_stage(stage, phase_k_done);
        }
      }
    }
  }

  if (warp == 6u) {
    uint32_t stage = 0u;
    uint32_t phase_ab_full = 0u;
    uint32_t acc_stage = 0u;
    uint32_t phase_mma_free = 1u;
#pragma unroll 1
    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
      mbarrier_wait(mma_free_addr + acc_stage * 8u, phase_mma_free);
      uint32_t const acc_col = tmem_accum + acc_stage * 8u;
#pragma unroll
      for (uint32_t ki = 0u; ki < kKChunks; ++ki) {
        mbarrier_wait(ab_full_addr + stage * 8u, phase_ab_full);
        asm volatile("tcgen05.fence::after_thread_sync;");
        if (elect_sync()) {
          uint64_t const d_sfa =
              (((static_cast<uint64_t>(smem_sfa_addr + stage * 512u)) &
                0x3FFFFULL) >>
               4ULL) |
              ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
          uint64_t const d_sfb =
              (((static_cast<uint64_t>(smem_sfb_addr + stage * 512u)) &
                0x3FFFFULL) >>
               4ULL) |
              ((128ULL >> 4ULL) << 32ULL) | (1ULL << 46ULL);
          uint32_t const sfa_c = tmem_sfa + stage * 4u;
          uint32_t const sfb_c = tmem_sfb + stage * 4u;
          asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                           sfa_c),
                       "l"(d_sfa)
                       : "memory");
          asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(
                           sfb_c),
                       "l"(d_sfb)
                       : "memory");

          uint32_t const a_lo = ((smem_a_addr >> 4u) & 0x3FFFu) + stage * 1024u;
          uint32_t const b_lo = ((smem_b_addr >> 4u) & 0x3FFFu) + stage * 64u;
          uint64_t const a_desc =
              static_cast<uint64_t>(a_lo) | (0x40004040ULL << 32u);
          uint64_t const b_desc =
              static_cast<uint64_t>(b_lo) | (0x40004040ULL << 32u);
          tcgen05_mma_mxf8_bs(acc_col, a_desc + 0u, b_desc + 0u, 0x8820280u,
                              sfa_c, sfb_c, (ki == 0u) ? 0u : 1u);
          tcgen05_mma_mxf8_bs(acc_col, a_desc + 2u, b_desc + 2u, 0x28820290u,
                              sfa_c, sfb_c, 1u);
          tcgen05_mma_mxf8_bs(acc_col, a_desc + 4u, b_desc + 4u, 0x488202a0u,
                              sfa_c, sfb_c, 1u);
          tcgen05_mma_mxf8_bs(acc_col, a_desc + 6u, b_desc + 6u, 0x688202b0u,
                              sfa_c, sfb_c, 1u);
        }
        if (ki + 1u == kKChunks) {
          elect_commit2(k_done_addr + stage * 8u,
                        mma_full_addr + acc_stage * 8u);
        } else {
          elect_commit(k_done_addr + stage * 8u);
        }
        advance_stage(stage, phase_ab_full);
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
