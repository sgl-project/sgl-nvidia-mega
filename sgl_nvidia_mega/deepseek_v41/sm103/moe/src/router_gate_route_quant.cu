// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Fused 2-stage PDL router + MXFP8 quant + route (slot router_2stage_quant):
//   Stage 1 (`dsv41_router_stage1_quant`, grid = (N/16)*cluster, cluster = cluster):
//     BF16 router MMA with 256-bit evict-first weight loads, GateScore/GateKey, and
//     16-lane per-tile top-k into packed uint4 L2 workspace (`ws_cand`), while
//     rank != 0 cluster peers quantize BF16 `x` to MXFP8 (`x_q`, `x_s`).
//   Stage 2 (`dsv41_router_stage2_route`, grid = 1, block = 256, clusterless):
//     Pre-clears shared `route::Scratch` and dedicated per-layer `record` before
//     `griddepcontrol.wait` (hiding L2 write-allocate latency inside Stage 1's PDL
//     wait), then merges (N/16)*kTopK packed candidates across one warp per token
//     and builds the routing record.
// Bitwise identical to `dsv41_router_mma` + `dsv41_gate_route_quant` across M=1..8.

#include "gate_topk.cuh"
#include "route.cuh"
#include "route_quant.cuh"

#if defined(__CUDACC_RTC__)
using uint8_t = unsigned char;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
using int32_t = int;
using int64_t = long long;
#else
#include <cstdint>
#endif

#ifndef ROUTER_STAGE2_RELEASE
#define ROUTER_STAGE2_RELEASE 3
#endif

#ifndef ROUTER_STAGE2_ZERO_BEFORE_WAIT
#define ROUTER_STAGE2_ZERO_BEFORE_WAIT 1
#endif

namespace {

constexpr uint32_t kN = ROUTER_N;
constexpr uint32_t kK = ROUTER_K;
constexpr int32_t kTopK = ROUTER_TOPK;
constexpr uint32_t kNumWarps = ROUTER_WARPS;
constexpr uint32_t kClusterSize = ROUTER_CLUSTER;
constexpr uint32_t kWarpThreads = 32u;
constexpr uint32_t kBlockSize = kNumWarps * kWarpThreads;
constexpr uint32_t kTileN = 16u;
constexpr uint32_t kTileM = 8u;
constexpr uint32_t kChunkK = 64u;
constexpr uint32_t kNumChunks = kK / kChunkK;
constexpr uint32_t kNumSplits = kNumWarps * kClusterSize;
constexpr uint32_t kMaxChunks = (kNumChunks + kNumSplits - 1u) / kNumSplits;
constexpr bool kEvenSplit = (kNumChunks % kNumSplits) == 0u;
constexpr uint32_t kWords = 8u;
constexpr uint32_t kCTAsPerSM = kBlockSize <= 256u ? 2u : 1u;
constexpr uint32_t kNumOutputs = kTileM * kTileN;
constexpr uint32_t kNumTiles = kN / kTileN;
constexpr uint32_t kQuantWarpsPerRow = kK / 256u;
constexpr uint32_t kNumCands = kNumTiles * static_cast<uint32_t>(kTopK);
constexpr uint32_t kSlots = (kNumCands + kWarpThreads - 1u) / kWarpThreads;
constexpr uint32_t kStage2BlockSize = 256u;

static_assert(kN % kTileN == 0u && kK % kChunkK == 0u, "router shape must align to tile/chunk");
static_assert(kK % 256u == 0u, "router K must align to MXFP8 quant warp width");
static_assert(kNumSplits <= kNumChunks, "every warp needs at least one K chunk");
static_assert(kClusterSize >= 1u && kClusterSize <= 8u, "portable cluster sizes only");
static_assert(kTopK >= 1 && kTopK <= static_cast<int32_t>(kTileN), "kTopK must fit in kTileN");

struct Words {
  uint32_t w[kWords];
};

__device__ __forceinline__ void LoadWeight256(Words& r, uint16_t const* const p) {
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 "
      "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
      : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3]),
        "=r"(r.w[4]), "=r"(r.w[5]), "=r"(r.w[6]), "=r"(r.w[7])
      : "l"(p));
}

__device__ __forceinline__ void LoadWords128(Words& r, uint16_t const* const p) {
  uint4 const* const q = reinterpret_cast<uint4 const*>(p);
  uint4 const a = q[0];
  uint4 const b = q[1];
  r.w[0] = a.x;
  r.w[1] = a.y;
  r.w[2] = a.z;
  r.w[3] = a.w;
  r.w[4] = b.x;
  r.w[5] = b.y;
  r.w[6] = b.z;
  r.w[7] = b.w;
}

__device__ __forceinline__ float AddRnF32(float const a, float const b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

__device__ __forceinline__ void Mma(float (&d)[4], uint32_t const (&a)[4], uint32_t const (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void MmaChunk(float (&sums)[4], Words const (&w)[2], Words const& x) {
#pragma unroll
  for (uint32_t s = 0u; s < 4u; ++s) {
    uint32_t const a[4] = {w[0].w[2u * s], w[1].w[2u * s], w[0].w[2u * s + 1u], w[1].w[2u * s + 1u]};
    uint32_t const b[2] = {x.w[2u * s], x.w[2u * s + 1u]};
    Mma(sums, a, b);
  }
}

__device__ __forceinline__ uint32_t ToShared(void const* const p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t Mapa(uint32_t const address, uint32_t const rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(address), "r"(rank));
  return r;
}

__device__ __forceinline__ void RunQuantSlice(
    uint16_t const* __restrict__ const x,
    uint8_t* __restrict__ const x_q,
    uint8_t* __restrict__ const x_s,
    uint32_t const num_tokens,
    uint32_t const q_cta_id,
    uint32_t const q_num_ctas,
    uint32_t const warp_id,
    uint32_t const lane_id) {
  uint32_t const total_warps = num_tokens * kQuantWarpsPerRow;
  for (uint32_t w = warp_id * q_num_ctas + q_cta_id; w < total_warps; w += q_num_ctas * kNumWarps) {
    int32_t const row = static_cast<int32_t>(w / kQuantWarpsPerRow);
    int32_t const f = static_cast<int32_t>((w % kQuantWarpsPerRow) * kWarpThreads + lane_id);
    route_quant::Store(route_quant::Load(x, row, f), x_q, x_s, row, f);
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(kBlockSize, kCTAsPerSM) void dsv41_router_stage1_quant(
    uint16_t const* __restrict__ const x,
    uint16_t const* __restrict__ const w_router,
    int64_t const stride_x,
    uint32_t const num_tokens,
    float const* __restrict__ const bias,
    float const* __restrict__ const bias_alt,
    void const* __restrict__ const input_ids,
    int32_t const input_ids_i64,
    int64_t const alt_token_id,
    uint8_t* __restrict__ const x_q,
    uint8_t* __restrict__ const x_s,
    uint4* __restrict__ const ws_cand) {
  __shared__ __align__(16) float s_partial[kNumWarps][kNumOutputs];
  __shared__ __align__(16) float s_inbox[kClusterSize > 1u ? (kClusterSize - 1u) : 1u][kNumOutputs];
  __shared__ __align__(8) uint64_t s_bar;
  __shared__ float s_bias[kTileN];
  __shared__ float s_bias_alt[kTileN];

  uint32_t const tid = threadIdx.x;
  uint32_t const warp_id = tid / kWarpThreads;
  uint32_t const lane_id = tid % kWarpThreads;
  uint32_t const g = lane_id / 4u;
  uint32_t const t = lane_id % 4u;
  uint32_t const rank = (kClusterSize > 1u) ? (blockIdx.x % kClusterSize) : 0u;
  uint32_t const tile = (kClusterSize > 1u) ? (blockIdx.x / kClusterSize) : blockIdx.x;
  uint32_t const split = rank * kNumWarps + warp_id;
  uint32_t const chunk_begin = split * kNumChunks / kNumSplits;
  uint32_t const num_chunks = (split + 1u) * kNumChunks / kNumSplits - chunk_begin;

  uint16_t const* const w_row =
      w_router + static_cast<uint64_t>(tile * kTileN + g) * kK + chunk_begin * kChunkK + t * 16u;
  Words w_reg[kMaxChunks][2];
#pragma unroll
  for (uint32_t c = 0u; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
#pragma unroll
      for (uint32_t h = 0u; h < 2u; ++h) {
        LoadWeight256(w_reg[c][h], w_row + h * 8u * kK + c * kChunkK);
      }
    }
  }
  if (rank == 0u && tid < kTileN) {
    float const bm = bias[tile * kTileN + tid];
    s_bias[tid] = bm;
    s_bias_alt[tid] = (bias_alt != nullptr) ? bias_alt[tile * kTileN + tid] : bm;
  }

  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  if constexpr (kClusterSize > 1u) {
    if (rank == 0u && tid == 0u) {
      uint32_t const bar = ToShared(&s_bar);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(bar) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      uint32_t const bytes = (kClusterSize - 1u) * num_tokens * kTileN * 4u;
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                   ::"r"(bar), "r"(bytes) : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }

  asm volatile("griddepcontrol.wait;" ::: "memory");

  uint32_t const m_row = min(g, num_tokens - 1u);
  uint16_t const* const x_row = x + static_cast<int64_t>(m_row) * stride_x + chunk_begin * kChunkK + t * 16u;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint32_t c = 0u; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
      Words x_reg;
      LoadWords128(x_reg, x_row + c * kChunkK);
      float ca[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      MmaChunk(ca, w_reg[c], x_reg);
#pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        acc[r] = (c == 0u) ? ca[r] : AddRnF32(acc[r], ca[r]);
      }
    }
  }
  s_partial[warp_id][(t * 2u + 0u) * kTileN + (g + 0u)] = acc[0];
  s_partial[warp_id][(t * 2u + 1u) * kTileN + (g + 0u)] = acc[1];
  s_partial[warp_id][(t * 2u + 0u) * kTileN + (g + 8u)] = acc[2];
  s_partial[warp_id][(t * 2u + 1u) * kTileN + (g + 8u)] = acc[3];
  __syncthreads();

  auto const cta_sum = [&](uint32_t const idx) -> float {
    float s = s_partial[0][idx];
#pragma unroll
    for (uint32_t k = 1u; k < kNumWarps; ++k) {
      s = AddRnF32(s, s_partial[k][idx]);
    }
    return s;
  };

  if constexpr (kClusterSize > 1u) {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    if (rank != 0u) {
      uint32_t const total_elems = num_tokens * kTileN;
      uint32_t const aw = (total_elems + kWarpThreads - 1u) & ~(kWarpThreads - 1u);
      for (uint32_t idx = tid; idx < aw; idx += kBlockSize) {
        float const v0 = (idx < total_elems) ? cta_sum(idx) : 0.0f;
        float const v1 = __shfl_down_sync(0xffffffffu, v0, 1);
        float const v2 = __shfl_down_sync(0xffffffffu, v0, 2);
        float const v3 = __shfl_down_sync(0xffffffffu, v0, 3);
        if (idx < total_elems && (idx & 3u) == 0u) {
          uint32_t const remote_dst = Mapa(ToShared(&s_inbox[rank - 1u][0]) + idx * 4u, 0u);
          uint32_t const remote_bar = Mapa(ToShared(&s_bar), 0u);
          asm volatile(
              "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];"
              ::"r"(remote_dst), "f"(v0), "f"(v1), "f"(v2), "f"(v3), "r"(remote_bar) : "memory");
        }
      }
      if (x_q != nullptr) {
        RunQuantSlice(x, x_q, x_s, num_tokens, tile * (kClusterSize - 1u) + (rank - 1u),
                      kNumTiles * (kClusterSize - 1u), warp_id, lane_id);
      }
      return;
    }
  }

  float own_sum = 0.0f;
  if (warp_id < num_tokens && lane_id < kTileN) {
    own_sum = cta_sum(warp_id * kTileN + lane_id);
  }
  if constexpr (kClusterSize > 1u) {
    uint32_t const bar = ToShared(&s_bar);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n\t"
        "@!p bra WAIT_%=;\n\t}\n" ::"r"(bar) : "memory");
  }

  for (uint32_t m = warp_id; m < num_tokens; m += kNumWarps) {
    uint32_t key = 0u;
    float act = 0.0f;
    uint32_t const e_global = tile * kTileN + lane_id;
    if (lane_id < kTileN) {
      uint32_t const idx = m * kTileN + lane_id;
      float val = (m == warp_id) ? own_sum : cta_sum(idx);
      if constexpr (kClusterSize > 1u) {
#pragma unroll
        for (uint32_t p = 0u; p < kClusterSize - 1u; ++p) {
          val = AddRnF32(val, s_inbox[p][idx]);
        }
      }
      bool use_alt = false;
      if (bias_alt != nullptr && input_ids != nullptr) {
        int64_t const tok = input_ids_i64 != 0
            ? static_cast<int64_t const*>(input_ids)[m]
            : static_cast<int64_t>(static_cast<int32_t const*>(input_ids)[m]);
        use_alt = (tok == alt_token_id);
      }
      float const b_val = use_alt ? s_bias_alt[lane_id] : s_bias[lane_id];
      act = GateScore(val);
      key = GateKey(act, b_val);
    }
    uint32_t my_key = 0u;
    uint32_t my_id = 0u;
    uint32_t my_act_u = 0u;
#pragma unroll
    for (uint32_t k = 0u; k < static_cast<uint32_t>(kTopK); ++k) {
      uint32_t const top = __reduce_max_sync(0xffffffffu, key);
      uint32_t const win = __reduce_min_sync(
          0xffffffffu, (lane_id < kTileN && key == top) ? e_global : 0xffffffffu);
      float const win_act = __shfl_sync(0xffffffffu, act, static_cast<int32_t>(win - tile * kTileN));
      if (lane_id == k) {
        my_key = top;
        my_id = win;
        my_act_u = __float_as_uint(win_act);
      }
      if (lane_id < kTileN && e_global == win) {
        key = 0u;
      }
    }
    if (lane_id < static_cast<uint32_t>(kTopK)) {
      uint32_t const base = m * kNumCands + tile * static_cast<uint32_t>(kTopK);
      ws_cand[base + lane_id] = make_uint4(my_key, my_id, my_act_u, 0u);
    }
  }

  if constexpr (kClusterSize == 1u) {
    if (x_q != nullptr) {
      RunQuantSlice(x, x_q, x_s, num_tokens, tile, kNumTiles, warp_id, lane_id);
    }
  }
}

extern "C" __global__ __launch_bounds__(kStage2BlockSize, 2) void dsv41_router_stage2_route(
    uint4 const* __restrict__ const ws_cand,
    uint32_t const num_tokens,
    int32_t const* __restrict__ const num_valid,
    float* __restrict__ const weights,
    int32_t* __restrict__ const ids,
    float const routed_scale,
    float const renorm_eps,
    int32_t* __restrict__ const permuted,
    int32_t* __restrict__ const record,
    int32_t const experts,
    int32_t const expert_offset) {
  __shared__ route::Scratch s_route_scratch;
  __shared__ int32_t s_row_ids[route::kTile * kTopK];

  uint32_t const tid = threadIdx.x;
  uint32_t const warp_id = tid / kWarpThreads;
  uint32_t const lane_id = tid % kWarpThreads;

#if ROUTER_STAGE2_RELEASE == 0
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  route::Clear(s_route_scratch, static_cast<int32_t>(tid), static_cast<int32_t>(kStage2BlockSize));
#if ROUTER_STAGE2_ZERO_BEFORE_WAIT
  // Safe with a dedicated per-layer/per-slot `record` buffer that never aliases live tensors.
  route::Zero(record, static_cast<int32_t>(num_tokens), kTopK, experts,
              static_cast<int32_t>(tid), static_cast<int32_t>(kStage2BlockSize));
#endif

  asm volatile("griddepcontrol.wait;" ::: "memory");
#if ROUTER_STAGE2_RELEASE == 1
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif

#if !ROUTER_STAGE2_ZERO_BEFORE_WAIT
  if (num_tokens >= 7u) {
    route::Zero(record, static_cast<int32_t>(num_tokens), kTopK, experts,
                static_cast<int32_t>(tid), static_cast<int32_t>(kStage2BlockSize));
  } else if (warp_id >= 6u) {
    uint32_t const z_tid = (warp_id - 6u) * kWarpThreads + lane_id;
    route::Zero(record, static_cast<int32_t>(num_tokens), kTopK, experts,
                static_cast<int32_t>(z_tid), static_cast<int32_t>(2u * kWarpThreads));
  }
#endif

  int32_t const valid_count =
      (num_valid != nullptr) ? *num_valid : static_cast<int32_t>(num_tokens);

  if (warp_id < num_tokens) {
    bool const row_valid = static_cast<int32_t>(warp_id) < valid_count;
    if (!row_valid) {
      if (lane_id < static_cast<uint32_t>(kTopK)) {
        weights[warp_id * static_cast<uint32_t>(kTopK) + lane_id] = 0.0f;
        ids[warp_id * static_cast<uint32_t>(kTopK) + lane_id] = -1;
        s_row_ids[warp_id * static_cast<uint32_t>(kTopK) + lane_id] = -1;
      }
    } else {
      uint4 const* const row_cand = ws_cand + warp_id * kNumCands;
      uint32_t ck[kSlots];
      uint32_t ci[kSlots];
      float ca[kSlots];
#pragma unroll
      for (uint32_t j = 0u; j < kSlots; ++j) {
        uint32_t const c = lane_id + kWarpThreads * j;
        if (c < kNumCands) {
          uint4 const v = row_cand[c];
          ck[j] = v.x;
          ci[j] = v.y;
          ca[j] = __uint_as_float(v.z);
        } else {
          ck[j] = 0u;
          ci[j] = kN;
          ca[j] = 0.0f;
        }
      }
      float sel_w[kTopK];
      float my_w = 0.0f;
      int32_t my_i = -1;
#pragma unroll
      for (int32_t k = 0; k < kTopK; ++k) {
        uint32_t best = ck[0];
#pragma unroll
        for (uint32_t j = 1u; j < kSlots; ++j) {
          best = max(best, ck[j]);
        }
        uint32_t const top = __reduce_max_sync(0xffffffffu, best);
        uint32_t mine = 0xffffffffu;
#pragma unroll
        for (uint32_t j = 0u; j < kSlots; ++j) {
          if (ck[j] == top) {
            mine = min(mine, ci[j]);
          }
        }
        uint32_t const win_id = __reduce_min_sync(0xffffffffu, mine);
        float win_act = 0.0f;
        bool hit = false;
#pragma unroll
        for (uint32_t j = 0u; j < kSlots; ++j) {
          if (ck[j] == top && ci[j] == win_id) {
            win_act = ca[j];
            ck[j] = 0u;
            hit = true;
          }
        }
        uint32_t const owner_mask = __ballot_sync(0xffffffffu, hit);
        int32_t const owner_lane = __ffs(static_cast<int32_t>(owner_mask)) - 1;
        float const w_k = __shfl_sync(0xffffffffu, win_act, owner_lane);
        sel_w[k] = w_k;
        if (lane_id == static_cast<uint32_t>(k)) {
          my_w = w_k;
          my_i = static_cast<int32_t>(win_id);
        }
      }
      float const sum = RoutedSum<kTopK>(sel_w);
      if (lane_id < static_cast<uint32_t>(kTopK)) {
        weights[warp_id * static_cast<uint32_t>(kTopK) + lane_id] =
            GateWeight(my_w, sum, renorm_eps, routed_scale);
        ids[warp_id * static_cast<uint32_t>(kTopK) + lane_id] = my_i;
        s_row_ids[warp_id * static_cast<uint32_t>(kTopK) + lane_id] = my_i;
      }
    }
  }

#if ROUTER_STAGE2_RELEASE == 3
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  __syncthreads();
  route::Build(s_route_scratch, s_row_ids, permuted, record, nullptr,
               static_cast<int32_t>(num_tokens), kTopK, experts, expert_offset,
               static_cast<int32_t>(tid));
}
