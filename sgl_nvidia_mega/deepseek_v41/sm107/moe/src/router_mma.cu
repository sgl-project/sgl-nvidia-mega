// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Adapted from SGLang (https://github.com/sgl-project/sglang),
// python/sglang/kernels/jit/csrc/gemm/tiny_gemm/mma.cuh (Apache License 2.0, Copyright SGLang
// Team): tiny_mma_kernel, the tensor-core router GEMM SGLang's MoEGate runs at decode widths
// (BF16 x and w, FP32 logits). Modified by NVIDIA for slot gate_route_early:
//
//   * a standalone NVRTC build of one schedule (ROUTER_N, ROUTER_K, ROUTER_WARPS,
//     ROUTER_CLUSTER, ROUTER_MTILES: SGLang's own _mma_schedule for the router's shape, read at
//     build), Blackwell's 32-byte lane groups, the parameters as plain arguments;
//   * the same loads, MMAs (m16n8k16, one chunk per accumulator, chunks added in FP32 from the
//     first), warp sums in warp order and cluster sums in rank order, so the logits are
//     SGLang's bit for bit;
//   * with ROUTER_EARLY_RELEASE the grid releases its programmatic dependents once its weight
//     loads are issued (before its own griddepcontrol.wait, as TensorRT-LLM's low-M router GEMM
//     does) instead of after its cluster reduction, so the router's top-k (gate_route.cuh)
//     launches while this GEMM runs and does its setup before its own griddepcontrol.wait,
//     which still returns only once this grid has completed and its stores are visible.
//
// With ROUTER_FIRST (slot moe_first) the router
// also does what gate_route_quant's launch would before its top-k, so the persistent GEMM1
// routes the call itself (persistent_first_src.py) and that launch is gone:
//
//   * each logit's 64-bit slot, slots[token, expert] = (GateScore bits << 32) | GateKey of
//     the score and the expert's bias (bias_alt for a row whose token is alt_token_id):
//     gate_topk.cuh's own functions on the same FP32 logit, so the top-k GEMM1 takes from
//     the slots is SelectRow's (DSV41_GATE_REFERENCE 1 or 2: every float operation is PTX,
//     so this build's options do not reach them); `out` (may be null) still gets the logits;
//   * the routed input's MXFP8 quant (route_quant.cuh, gate_route_quant's bit for bit),
//     dealt over the grid: grid thread g converts fragment g % 640 of row g / 640, whole
//     warps per row (640 is a multiple of 32). The rows are loaded right after the wait,
//     beside the MMA operands, and converted after the MMAs.
//
// The biases of the CTA's 16 experts are read before the wait (static, as gate_route's);
// the rows' token ids after it.
//
// With ROUTER_FRONT (slot draft_moe_front: the DSpark draft's router, top-FRONT_TOP_K
// of ROUTER_N experts) this one launch is the MoE front, router + top-k + route record +
// routed-input quant, after the internal tree's dsv41_moe_front (moe_front.cu: router CTAs post
// per-(row, expert) words, a gate CTA of the same grid polls them and takes the top-k and the
// record). The router CTAs are ROUTER_FIRST's (the same logits, slots and quant) and one
// more cluster follows them, whose first CTA does what gate_route_quant's launch does after
// the router (gate_route.cuh), bit for bit:
//
//   * the routers post each slot with a relaxed store into a buffer that holds all ones
//     between launches (a posted slot never does: its key is GateKey's, never all ones);
//     the gate CTA's warp w polls the slots of rows w, w + ROUTER_WARPS, ... together, re-arms
//     them and takes each row's top-k as SelectRow selects it (the largest key, then the lowest
//     expert), with SelectRow's routed sum and weights (gate_topk.cuh's functions), writes
//     the weights and ids, then builds the record and the slot -> row map (route.cuh's Zero
//     and Build, as gate_route's CTA 0);
//   * the routers convert the routed input after posting their slots, off the gate's path;
//   * the gate cluster is the grid's last, so the routers are placed first. The routers
//     release their dependents at ROUTER_EARLY_RELEASE's point (at their weight loads, or
//     after their cluster reduction), the gate cluster's other CTAs by exiting at once, and
//     the gate CTA at FRONT_RELEASE (GATE_ROUTE_RELEASE's points: 3 after the top-k, 1 after
//     its grid-dependency wait, 0 at entry, 2 at the grid's completion; router_mma.py's
//     front_release). A dependent (GEMM1) therefore launches only once every CTA of this
//     grid has been resident: the polling gate cannot hold an SM a router CTA waits for.
//
// With FRONT_ROW_CTAS as well (slot moe_front: the target's router, top-6 of 384
// experts) every CTA of the gate cluster takes a row, as gate_route.cuh's cluster does, instead
// of the first CTA taking every row: one CTA's warps would each poll and select up to two rows
// of 384 slots, which measured slower than gate_route_quant at 5-8 rows. CTA r polls and
// re-arms row r's slots (thread t: experts t, t + the block size, ...), each warp takes the
// top-k of its experts as SelectRow's warps do, and warp 0 merges the warps' candidates (every
// one of the row's top-k is in its warp's top-k), so the selection, its order, the routed sum
// and the weights are SelectRow's; CTAs r > 0 send their ids to CTA 0 (gate_route.cuh's
// st.async exchange), which builds the record. CTAs without a row exit after the cluster
// barrier's arrival. The release points are the same, per gate CTA.

#ifndef ROUTER_EARLY_RELEASE
#define ROUTER_EARLY_RELEASE 1
#endif

#ifndef ROUTER_FIRST
#define ROUTER_FIRST 0
#endif

#ifndef ROUTER_FRONT
#define ROUTER_FRONT 0
#endif

// the routing slots and the routed input's quant: ROUTER_FIRST's, which ROUTER_FRONT extends
#define ROUTER_SLOTS (ROUTER_FIRST || ROUTER_FRONT)

#if ROUTER_SLOTS
#include "gate_topk.cuh"
#include "route_quant.cuh"
static_assert(DSV41_GATE_REFERENCE != 0, "the routing slots score with the warp router's PTX math");
#endif

#if ROUTER_FRONT
#include "route.cuh"
static_assert(!ROUTER_FIRST, "one routing-slot build at a time");
#ifndef FRONT_RELEASE
#define FRONT_RELEASE 3
#endif
#ifndef FRONT_ROW_CTAS
#define FRONT_ROW_CTAS 0
#endif
#endif

namespace {

constexpr unsigned int kN = ROUTER_N;
constexpr unsigned int kK = ROUTER_K;
constexpr unsigned int kNumWarps = ROUTER_WARPS;
constexpr unsigned int kClusterSize = ROUTER_CLUSTER;
constexpr unsigned int kMTiles = ROUTER_MTILES;
constexpr unsigned int kWarpThreads = 32;
constexpr unsigned int kBlockSize = kNumWarps * kWarpThreads;
constexpr unsigned int kTileN = 16;
constexpr unsigned int kTileM = 8;
constexpr unsigned int kChunkK = 64;
constexpr unsigned int kNumChunks = kK / kChunkK;
constexpr unsigned int kNumSplits = kNumWarps * kClusterSize;
constexpr unsigned int kMaxChunks = (kNumChunks + kNumSplits - 1) / kNumSplits;
constexpr bool kEvenSplit = kNumChunks % kNumSplits == 0;
// Blackwell: a lane's 16 elements of a chunk are one 32-byte group (kVecBytes 32, kGroup 16)
constexpr unsigned int kWords = 8;
constexpr unsigned int kCTAsPerSM = kBlockSize <= 256 ? 2 : 1;
constexpr unsigned int kNumTokens = kMTiles * kTileM;
constexpr unsigned int kNumOutputs = kNumTokens * kTileN;
constexpr unsigned int kSlice = (kNumOutputs + kClusterSize - 1) / kClusterSize;

static_assert(kN % kTileN == 0 && kK % kChunkK == 0);
static_assert(kNumSplits <= kNumChunks, "every warp needs at least one chunk");
static_assert(kClusterSize >= 1 && kClusterSize <= 8, "portable cluster sizes only");

#if ROUTER_SLOTS
// the routed input's quant over the grid's first token tile row of CTAs (slot moe_first
// serves 1-8 rows: one tile)
constexpr unsigned int kQuantRows = 8;
constexpr unsigned int kQuantThreads = kN / kTileN * kClusterSize * kBlockSize;
constexpr unsigned int kQuantPasses =
    (kQuantRows * route_quant::kFragments + kQuantThreads - 1) / kQuantThreads;
static_assert(kK == route_quant::kHidden, "the routed input is the router's input");
static_assert(kNumTokens == kQuantRows, "one token tile");
#endif

#if ROUTER_FRONT
constexpr int kFrontTopK = FRONT_TOP_K;
constexpr unsigned int kRouterCtas = kN / kTileN * kClusterSize;  // the gate cluster follows
constexpr int kPerLane = kN / 32;                                  // a row's slots per lane
constexpr unsigned long long kUnposted = ~0ull;
constexpr int kRowsPerWarp = (kNumTokens + kNumWarps - 1) / kNumWarps;  // the gate CTA's rows a warp
static_assert(kN % 32 == 0 && kN <= route::kMaxExperts, "whole warps of experts, route.cuh's bitmap");
static_assert(kNumTokens * kFrontTopK <= kBlockSize, "route::Build takes a thread per slot");
#if FRONT_ROW_CTAS
constexpr int kRowSlots = (kN + kBlockSize - 1) / kBlockSize;  // a gate thread's slots of its row
constexpr int kCandidates = kNumWarps * kFrontTopK;           // the warps' top-k, merged by warp 0
static_assert(kClusterSize >= kNumTokens, "a gate CTA per row");
static_assert(kCandidates <= 32, "warp 0 merges one candidate a lane");
static_assert(kN / kBlockSize * kWarpThreads >= static_cast<unsigned int>(kFrontTopK),
              "every warp holds at least a top-k of experts");
#endif
#endif

struct Words {
  unsigned int w[kWords];
};

__device__ __forceinline__ void LoadWords(Words& r, const unsigned short* p) {
  const uint4* q = reinterpret_cast<const uint4*>(p);
  const uint4 a = q[0];
  const uint4 b = q[1];
  r.w[0] = a.x, r.w[1] = a.y, r.w[2] = a.z, r.w[3] = a.w;
  r.w[4] = b.x, r.w[5] = b.y, r.w[6] = b.z, r.w[7] = b.w;
}

__device__ __forceinline__ void Mma(float (&d)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// sums[i] += x[token tile i] . w over one 64-element chunk (SGLang's mma_chunk)
__device__ __forceinline__ void MmaChunk(float (&sums)[kMTiles][4], const Words (&w)[2], const Words (&x)[kMTiles]) {
#pragma unroll
  for (unsigned int s = 0; s < 4; ++s) {
    const unsigned int a[4] = {w[0].w[2 * s], w[1].w[2 * s], w[0].w[2 * s + 1], w[1].w[2 * s + 1]};
#pragma unroll
    for (unsigned int i = 0; i < kMTiles; ++i) {
      const unsigned int b[2] = {x[i].w[2 * s], x[i].w[2 * s + 1]};
      Mma(sums[i], a, b);
    }
  }
}

__device__ __forceinline__ unsigned int ToShared(const void* p) {
  return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ unsigned int Mapa(unsigned int address, unsigned int rank) {
  unsigned int r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(address), "r"(rank));
  return r;
}

__device__ __forceinline__ void ReleaseDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

#if ROUTER_FRONT
__device__ __forceinline__ unsigned long long LoadPosted(const unsigned long long* p) {
  unsigned long long v;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void Post(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

// One warp: the top-k of rows warp, warp + ROUTER_WARPS, ... (< rows) from their posted slots
// (lane l holds experts l + 32 j), as SelectRow selects it (the largest key, then the lowest
// expert: each lane's best, then the warp's), with SelectRow's routed sum and weights. Polls
// every slot of its rows together until all are posted, then re-arms them. Lane k < kFrontTopK
// writes slot k's weight and id (0 and -1 on an invalid row, as SelectRow's) to `weights` /
// `ids` and the id to `row_ids` (shared, for the record).
__device__ __forceinline__ void FrontRows(unsigned long long* slots, unsigned int rows, unsigned int warp,
                                          unsigned int lane, int valid, float scale, float eps,
                                          float* __restrict__ weights, int* __restrict__ ids, int* row_ids) {
  unsigned long long v[kRowsPerWarp][kPerLane];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) v[r][j] = kUnposted;
  }
  for (bool pending = true; pending;) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const unsigned int row = warp + r * kNumWarps;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        if (row < rows && v[r][j] == kUnposted) v[r][j] = LoadPosted(slots + row * kN + j * 32 + lane);
      }
    }
    pending = false;
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      const unsigned int row = warp + r * kNumWarps;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) pending |= row < rows && v[r][j] == kUnposted;
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const unsigned int row = warp + r * kNumWarps;
    if (row < rows) {
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) Post(slots + row * kN + j * 32 + lane, kUnposted);
    }
  }
  unsigned int key[kRowsPerWarp][kPerLane];
  float act[kRowsPerWarp][kPerLane];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      key[r][j] = static_cast<unsigned int>(v[r][j]);
      act[r][j] = __uint_as_float(static_cast<unsigned int>(v[r][j] >> 32));
    }
  }
  float sel_w[kRowsPerWarp][kFrontTopK];
  int sel_i[kRowsPerWarp][kFrontTopK];
#pragma unroll
  for (int k = 0; k < kFrontTopK; ++k) {
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      unsigned int best = key[r][0];
      float best_act = act[r][0];
      unsigned int best_id = lane;
#pragma unroll
      for (int j = 1; j < kPerLane; ++j) {
        if (key[r][j] > best) {
          best = key[r][j];
          best_act = act[r][j];
          best_id = j * 32 + lane;
        }
      }
      const unsigned int top = __reduce_max_sync(0xffffffffU, best);
      const unsigned int id = __reduce_min_sync(0xffffffffU, best == top ? best_id : 0xffffffffU);
      sel_w[r][k] = __shfl_sync(0xffffffffU, best_act, id & 31);
      sel_i[r][k] = static_cast<int>(id);
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        if (id == j * 32 + lane) key[r][j] = 0U;  // taken (no posted key is 0)
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    const unsigned int row = warp + r * kNumWarps;
    const float sum = RoutedSum<kFrontTopK>(sel_w[r]);
    if (row < rows && lane < kFrontTopK) {
      float w = 0.0f;
      int id = 0;
#pragma unroll
      for (int k = 0; k < kFrontTopK; ++k) {
        if (lane == k) {
          w = sel_w[r][k];
          id = sel_i[r][k];
        }
      }
      w = GateWeight(w, sum, eps, scale);
      if (static_cast<int>(row) >= valid) {
        w = 0.0f;
        id = -1;
      }
      weights[row * kFrontTopK + lane] = w;
      ids[row * kFrontTopK + lane] = id;
      row_ids[row * kFrontTopK + lane] = id;
    }
  }
}

// The gate CTA: every row's top-k from the routers' slots, then the record (gate_route.cuh's
// CTA 0: route::Zero, then route::Build over the rows' ids, -1 for an invalid row). Nothing
// global before its grid-dependency wait.
__device__ __forceinline__ void FrontGate(unsigned long long* slots, unsigned int rows, const int* num_valid,
                                          float* __restrict__ weights, int* __restrict__ ids,
                                          int* __restrict__ permuted, int* __restrict__ record, float scale,
                                          float eps, int experts, int expert_offset) {
  __shared__ route::Scratch scratch;
  __shared__ int s_ids[kNumTokens * kFrontTopK];
  const int tid = static_cast<int>(threadIdx.x);
  route::Clear(scratch, tid, kBlockSize);
#if FRONT_RELEASE == 0
  ReleaseDependents();
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if FRONT_RELEASE == 1
  ReleaseDependents();
#endif
  const int valid = num_valid != nullptr ? *num_valid : static_cast<int>(rows);
  route::Zero(record, static_cast<int>(rows), kFrontTopK, experts, tid, kBlockSize);
  FrontRows(slots, rows, threadIdx.x / kWarpThreads, threadIdx.x % kWarpThreads, valid, scale, eps, weights, ids,
            s_ids);
  __syncthreads();
#if FRONT_RELEASE == 3
  ReleaseDependents();
#endif
  route::Build(scratch, s_ids, permuted, record, nullptr, static_cast<int>(rows), kFrontTopK, experts,
               expert_offset, tid);
}

#if FRONT_ROW_CTAS
__device__ __forceinline__ unsigned int GateClusterRank() {
  unsigned int r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

// The gate cluster's CTA (its rank r = row r): row r's top-k from the routers' slots, written as
// FrontRows writes it, the ids sent to CTA 0, which builds the record (gate_route.cuh's CTA 0:
// route::Zero, then route::Build over the rows' ids, -1 for an invalid row). Every thread arrives
// at the cluster barrier first (CTA 0's mbarrier init), a CTA without a row then exits. Nothing
// global before the grid-dependency wait.
__device__ __forceinline__ void FrontRowGate(unsigned long long* slots, unsigned int rows, const int* num_valid,
                                             float* __restrict__ weights, int* __restrict__ ids,
                                             int* __restrict__ permuted, int* __restrict__ record, float scale,
                                             float eps, int experts, int expert_offset) {
  __shared__ route::Scratch scratch;                      // CTA 0
  __shared__ int s_ids[kNumTokens * kFrontTopK];          // CTA 0: every row's ids
  __shared__ __align__(8) unsigned long long s_received;  // CTA 0: the other rows' ids landed
  __shared__ unsigned int s_key[kCandidates];             // warp w's top-k: candidates w * k ..
  __shared__ int s_id[kCandidates];
  __shared__ float s_act[kCandidates];
  const int tid = static_cast<int>(threadIdx.x);
  const unsigned int warp = threadIdx.x / kWarpThreads;
  const unsigned int lane = threadIdx.x % kWarpThreads;
  const unsigned int row = GateClusterRank();
  const unsigned int received = ToShared(&s_received);
  if (row == 0) {
    route::Clear(scratch, tid, kBlockSize);
    if (tid == 0) {
      // one arrival (this thread's, with the byte count), completed by the other rows' st.async
      const unsigned int bytes = (rows - 1) * kFrontTopK * 4;
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(received) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(received), "r"(bytes)
                   : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
#if FRONT_RELEASE == 0
  ReleaseDependents();
#endif
  if (row >= rows) return;
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if FRONT_RELEASE == 1
  ReleaseDependents();
#endif
  const int valid = num_valid != nullptr ? *num_valid : static_cast<int>(rows);
  if (row == 0) route::Zero(record, static_cast<int>(rows), kFrontTopK, experts, tid, kBlockSize);

  // the row's slots, polled until every one is posted, then re-armed
  unsigned long long* const row_slots = slots + static_cast<unsigned long long>(row) * kN;
  unsigned long long v[kRowSlots];
#pragma unroll
  for (int j = 0; j < kRowSlots; ++j) v[j] = kUnposted;
  for (bool pending = true; __any_sync(0xffffffffU, pending);) {
    pending = false;
#pragma unroll
    for (int j = 0; j < kRowSlots; ++j) {
      const unsigned int e = threadIdx.x + j * kBlockSize;
      if (e < kN && v[j] == kUnposted) v[j] = LoadPosted(row_slots + e);
    }
#pragma unroll
    for (int j = 0; j < kRowSlots; ++j) pending |= threadIdx.x + j * kBlockSize < kN && v[j] == kUnposted;
  }
  unsigned int key[kRowSlots];
  float act[kRowSlots];
#pragma unroll
  for (int j = 0; j < kRowSlots; ++j) {
    const bool real = threadIdx.x + j * kBlockSize < kN;
    if (real) Post(row_slots + threadIdx.x + j * kBlockSize, kUnposted);
    key[j] = real ? static_cast<unsigned int>(v[j]) : 0U;  // no posted key is 0
    act[j] = __uint_as_float(static_cast<unsigned int>(v[j] >> 32));
  }

  // this warp's top-k (the largest key, then the lowest expert: each lane's best, then the warp's)
#pragma unroll
  for (int k = 0; k < kFrontTopK; ++k) {
    unsigned int best = key[0];
    float best_act = act[0];
    unsigned int best_e = threadIdx.x;
#pragma unroll
    for (int j = 1; j < kRowSlots; ++j) {
      if (key[j] > best) {
        best = key[j];
        best_act = act[j];
        best_e = threadIdx.x + j * kBlockSize;
      }
    }
    const unsigned int top = __reduce_max_sync(0xffffffffU, best);
    const unsigned int win = __reduce_min_sync(0xffffffffU, best == top ? best_e : 0xffffffffU);
    if (best_e == win) {
      s_key[warp * kFrontTopK + k] = top;
      s_id[warp * kFrontTopK + k] = static_cast<int>(win);
      s_act[warp * kFrontTopK + k] = best_act;
    }
#pragma unroll
    for (int j = 0; j < kRowSlots; ++j) {
      if (threadIdx.x + j * kBlockSize == win) key[j] = 0U;  // taken
    }
  }
  __syncthreads();
  if (row != 0 && warp != 0) return;

  // warp 0: the row's top-k from the candidates, in SelectRow's order, with its routed sum
  int id = 0;
  if (warp == 0) {
    unsigned int ck = lane < kCandidates ? s_key[lane] : 0U;
    const unsigned int ci = lane < kCandidates ? static_cast<unsigned int>(s_id[lane]) : kN;
    const float ca = lane < kCandidates ? s_act[lane] : 0.0f;
    float sel_w[kFrontTopK];
    int sel_i[kFrontTopK];
#pragma unroll
    for (int k = 0; k < kFrontTopK; ++k) {
      const unsigned int top = __reduce_max_sync(0xffffffffU, ck);
      const unsigned int pick = __reduce_min_sync(0xffffffffU, ck == top ? ci : 0xffffffffU);
      const bool mine = ck == top && ci == pick;
      const unsigned int owner = __ballot_sync(0xffffffffU, mine);
      sel_w[k] = __shfl_sync(0xffffffffU, ca, __ffs(owner) - 1);
      sel_i[k] = static_cast<int>(pick);
      if (mine) ck = 0U;
    }
    const float sum = RoutedSum<kFrontTopK>(sel_w);
    if (lane < kFrontTopK) {
      float w = 0.0f;
#pragma unroll
      for (int k = 0; k < kFrontTopK; ++k) {
        if (lane == k) {
          w = sel_w[k];
          id = sel_i[k];
        }
      }
      w = GateWeight(w, sum, eps, scale);
      if (static_cast<int>(row) >= valid) {
        w = 0.0f;
        id = -1;
      }
      weights[row * kFrontTopK + lane] = w;
      ids[row * kFrontTopK + lane] = id;
      if (row == 0) s_ids[lane] = id;
    }
  }
  if (row != 0) {
    // warp 0 of CTA r: the row's ids to CTA 0, each store completing its bytes on CTA 0's mbarrier
#if FRONT_RELEASE == 3
    ReleaseDependents();
#endif
    asm volatile("barrier.cluster.wait;" ::: "memory");  // CTA 0's mbarrier is initialized
    if (lane < kFrontTopK) {
      const unsigned int remote = Mapa(ToShared(&s_ids[row * kFrontTopK + lane]), 0);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote),
                   "r"(id), "r"(Mapa(received, 0))
                   : "memory");
    }
    return;
  }
  asm volatile("barrier.cluster.wait;" ::: "memory");
  if (tid == 0) {
    unsigned int done = 0;
    while (!done) {
      asm volatile(
          "{\n"
          ".reg .pred p;\n"
          "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n"
          "selp.u32 %0, 1, 0, p;\n"
          "}\n"
          : "=r"(done)
          : "r"(received)
          : "memory");
    }
  }
  __syncthreads();
#if FRONT_RELEASE == 3
  ReleaseDependents();
#endif
  route::Build(scratch, s_ids, permuted, record, nullptr, static_cast<int>(rows), kFrontTopK, experts,
               expert_offset, tid);
}
#endif
#endif

}  // namespace

extern "C" __global__ __launch_bounds__(kBlockSize, kCTAsPerSM) void dsv41_router_mma(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ w, float* __restrict__ out,
    long long stride_x, unsigned int num_tokens
#if ROUTER_SLOTS
    ,
    const float* __restrict__ bias, const float* __restrict__ bias_alt, const void* __restrict__ input_ids, int ids64,
    long long alt_token_id, unsigned long long* __restrict__ slots, unsigned char* __restrict__ x_q,
    unsigned char* __restrict__ x_s
#endif
#if ROUTER_FRONT
    ,
    const int* __restrict__ num_valid, float* __restrict__ weights, int* __restrict__ ids,
    int* __restrict__ permuted, int* __restrict__ record, float scale, float eps, int experts, int expert_offset
#endif
) {
  __shared__ __align__(16) float s_partial[kNumWarps][kNumOutputs];
  __shared__ float s_inbox[kClusterSize][kClusterSize > 1 ? kSlice : 1];
  __shared__ __align__(8) unsigned long long s_bar;
#if ROUTER_SLOTS
  __shared__ float s_bias[2][kTileN];  // the tile's experts: bias, then the alternate one
  __shared__ int s_alt[kNumTokens];    // the tile's rows: ranks with the alternate bias
#endif
#if ROUTER_FRONT
  if (blockIdx.x >= kRouterCtas) {
#if FRONT_ROW_CTAS
    // the gate cluster: a row a CTA, CTA 0 builds the record
    FrontRowGate(slots, num_tokens, num_valid, weights, ids, permuted, record, scale, eps, experts, expert_offset);
#else
    // the gate cluster: its first CTA routes the call, the others are done
    if (blockIdx.x == kRouterCtas) {
      FrontGate(slots, num_tokens, num_valid, weights, ids, permuted, record, scale, eps, experts, expert_offset);
    }
#endif
    return;
  }
#endif

  const unsigned int warp_id = threadIdx.x / kWarpThreads;
  const unsigned int lane_id = threadIdx.x % kWarpThreads;
  const unsigned int g = lane_id / 4;
  const unsigned int t = lane_id % 4;
  const unsigned int rank = blockIdx.x % kClusterSize;
  const unsigned int tile = blockIdx.x / kClusterSize;
  const unsigned int token_begin = blockIdx.y * kNumTokens;
  const unsigned int split = rank * kNumWarps + warp_id;
  const unsigned int chunk_begin = split * kNumChunks / kNumSplits;
  const unsigned int num_chunks = (split + 1) * kNumChunks / kNumSplits - chunk_begin;

  // the weight does not depend on the producer: all of it before the wait
  const unsigned short* w_row = w + static_cast<unsigned long long>(tile * kTileN + g) * kK + chunk_begin * 64 + t * 16;
  Words w_reg[kMaxChunks][2];
#pragma unroll
  for (unsigned int c = 0; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
#pragma unroll
      for (unsigned int h = 0; h < 2; ++h) LoadWords(w_reg[c][h], w_row + h * 8 * kK + c * 64);
    }
  }
#if ROUTER_EARLY_RELEASE
  ReleaseDependents();  // the weight loads are issued
#endif

  if constexpr (kClusterSize > 1) {
    if (threadIdx.x == 0) {
      const unsigned int bar = ToShared(&s_bar);
      asm volatile("mbarrier.init.shared.b64 [%0], 1;" ::"r"(bar) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      const unsigned int slice = min(kSlice, kNumOutputs - rank * kSlice);
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" ::"r"(bar),
                   "r"(kClusterSize * slice * 4u)
                   : "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }

#if ROUTER_SLOTS
  // static: the tile's biases before the wait (the block barriers below publish them)
  if (threadIdx.x < 2 * kTileN) {
    const float* src = threadIdx.x >= kTileN && bias_alt != nullptr ? bias_alt : bias;
    s_bias[threadIdx.x / kTileN][threadIdx.x % kTileN] = src[tile * kTileN + threadIdx.x % kTileN];
  }
#endif

  asm volatile("griddepcontrol.wait;" ::: "memory");

#if ROUTER_SLOTS
  if (threadIdx.x < kNumTokens) {
    const unsigned int m = token_begin + threadIdx.x;
    int alt = 0;
    if (input_ids != nullptr && m < num_tokens) {
      const long long id = ids64 ? static_cast<const long long*>(input_ids)[m]
                                 : static_cast<long long>(static_cast<const int*>(input_ids)[m]);
      alt = id == alt_token_id && bias_alt != nullptr;
    }
    s_alt[threadIdx.x] = alt;
  }
  // this thread's fragments of the routed input (warp-uniform bounds: 640 and the warps'
  // grid offsets are multiples of 32)
  const unsigned int quant_base = blockIdx.x * kBlockSize + threadIdx.x;
  const unsigned int quant_end = blockIdx.y == 0 ? min(num_tokens, kQuantRows) * route_quant::kFragments : 0U;
  uint4 xq[kQuantPasses];
#pragma unroll
  for (unsigned int p = 0; p < kQuantPasses; ++p) {
    const unsigned int f = quant_base + p * kQuantThreads;
    if (f < quant_end) {
      const unsigned int row = f / route_quant::kFragments;
      const unsigned int frag = f % route_quant::kFragments;
      xq[p] = *reinterpret_cast<const uint4*>(x + static_cast<long long>(row) * stride_x + frag * route_quant::kFragment);
    }
  }
#endif
#if ROUTER_FRONT
  // the routed input's MXFP8, after the slots are posted
  const auto quant_rows = [&]() {
#pragma unroll
    for (unsigned int p = 0; p < kQuantPasses; ++p) {
      const unsigned int f = quant_base + p * kQuantThreads;
      if (f < quant_end) route_quant::Store(xq[p], x_q, x_s, f / route_quant::kFragments, f % route_quant::kFragments);
    }
  };
#endif

  const unsigned short* x_row[kMTiles];
#pragma unroll
  for (unsigned int i = 0; i < kMTiles; ++i) {
    const unsigned int m = min(token_begin + i * 8 + g, num_tokens - 1);
    x_row[i] = x + static_cast<long long>(m) * stride_x + chunk_begin * 64 + t * 16;
  }

  float acc[kMTiles][4];
#pragma unroll
  for (unsigned int c = 0; c < kMaxChunks; ++c) {
    if (kEvenSplit || c < num_chunks) {
      Words x_reg[kMTiles];
#pragma unroll
      for (unsigned int i = 0; i < kMTiles; ++i) LoadWords(x_reg[i], x_row[i] + c * 64);
      // the tensor cores truncate while accumulating: their sums stay one chunk, added in FP32
      float chunk_acc[kMTiles][4] = {};
      MmaChunk(chunk_acc, w_reg[c], x_reg);
#pragma unroll
      for (unsigned int i = 0; i < kMTiles; ++i) {
#pragma unroll
        for (unsigned int r = 0; r < 4; ++r) acc[i][r] = c == 0 ? chunk_acc[i][r] : acc[i][r] + chunk_acc[i][r];
      }
    }
  }

#if ROUTER_FIRST
#pragma unroll
  for (unsigned int p = 0; p < kQuantPasses; ++p) {
    const unsigned int f = quant_base + p * kQuantThreads;
    if (f < quant_end) route_quant::Store(xq[p], x_q, x_s, f / route_quant::kFragments, f % route_quant::kFragments);
  }
#endif

  float* const out_tile = out + tile * kTileN;
  const auto store = [&](unsigned int o, float value) {
    const unsigned int lane = o / 4 % kWarpThreads;
    const unsigned int token = token_begin + o / 128 * 8 + lane % 4 * 2 + o % 2;
    const unsigned int row = lane / 4 + o % 4 / 2 * 8;
#if ROUTER_SLOTS
    if (token < num_tokens) {
      if (out != nullptr) out_tile[token * kN + row] = value;
      const float act = GateScore(value);
      const unsigned int key = GateKey(act, s_bias[s_alt[token - token_begin]][row]);
#if ROUTER_FRONT
      Post(slots + static_cast<unsigned long long>(token) * kN + tile * kTileN + row,
           (static_cast<unsigned long long>(__float_as_uint(act)) << 32) | key);
#else
      slots[static_cast<unsigned long long>(token) * kN + tile * kTileN + row] =
          (static_cast<unsigned long long>(__float_as_uint(act)) << 32) | key;
#endif
    }
#else
    if (token < num_tokens) out_tile[token * kN + row] = value;
#endif
  };
  if constexpr (kNumWarps == 1 && kClusterSize == 1) {
#if !ROUTER_EARLY_RELEASE
    ReleaseDependents();
#endif
#if ROUTER_SLOTS
    __syncwarp();  // s_bias / s_alt (one warp)
#endif
#pragma unroll
    for (unsigned int i = 0; i < kMTiles; ++i) {
#pragma unroll
      for (unsigned int r = 0; r < 4; ++r) store((i * kWarpThreads + lane_id) * 4 + r, acc[i][r]);
    }
#if ROUTER_FRONT
    quant_rows();
#endif
    return;
  }

#pragma unroll
  for (unsigned int i = 0; i < kMTiles; ++i) {
    *reinterpret_cast<float4*>(&s_partial[warp_id][(i * kWarpThreads + lane_id) * 4]) =
        make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  }
  __syncthreads();

  const auto cta_sum = [&](unsigned int o) {
    float sum = s_partial[0][o];
#pragma unroll
    for (unsigned int k = 1; k < kNumWarps; ++k) sum += s_partial[k][o];
    return sum;
  };

  if constexpr (kClusterSize == 1) {
#if !ROUTER_EARLY_RELEASE
    ReleaseDependents();
#endif
    for (unsigned int o = threadIdx.x; o < kNumOutputs; o += kBlockSize) store(o, cta_sum(o));
#if ROUTER_FRONT
    quant_rows();
#endif
  } else {
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");  // the peers' mbarriers are initialized
    const unsigned int inbox = ToShared(&s_inbox[rank][0]);
    const unsigned int bar = ToShared(&s_bar);
    for (unsigned int o = threadIdx.x; o < kNumOutputs; o += kBlockSize) {
      const unsigned int dst = o / kSlice;
      const unsigned int byte_offset = (o % kSlice) * 4u;
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(
                       Mapa(inbox + byte_offset, dst)),
                   "f"(cta_sum(o)), "r"(Mapa(bar, dst))
                   : "memory");
    }
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "WAIT_%=: mbarrier.try_wait.parity.shared.b64 p, [%0], 0;\n\t"
        "@!p bra WAIT_%=;\n\t}\n" ::"r"(bar)
        : "memory");
#if !ROUTER_EARLY_RELEASE
    ReleaseDependents();
#endif
    const unsigned int slice = min(kSlice, kNumOutputs - rank * kSlice);
    for (unsigned int o = threadIdx.x; o < slice; o += kBlockSize) {
      float sum = s_inbox[0][o];
#pragma unroll
      for (unsigned int r = 1; r < kClusterSize; ++r) sum += s_inbox[r][o];
      store(rank * kSlice + o, sum);
    }
#if ROUTER_FRONT
    quant_rows();
#endif
  }
}
