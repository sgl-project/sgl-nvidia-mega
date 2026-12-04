// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Router top-k and route record of the DeepSeek-V4.1 low-batch routed-expert GEMMs at
// 9-16 rows in one cluster launch (slot gate_route past 8 rows): the VLLM_ROUTED front,
// vLLM's RoutedExpertFront (vllm main b582592d5a, routed_expert_front_cute.py and
// routed_expert_route_cute.py), for SGLang's router numerics and route_wide.cu's record. The
// outputs of dsv41_gate_topk followed by dsv41_routed_expert_route_wide, bit for bit.
//
// Work split (vLLM's): grid = cluster = kCtas CTAs of kRows * kParts warps. CTA c takes rows
// c, c + kCtas, ... (at most kRows); kParts warps per row each take the top-k of their share
// of the experts (kPerLane a lane: expert base + lane + 32 j), with gate_topk.cuh's score and
// key; one warp per row merges the kParts * kTopK candidates (one a lane) and normalizes with
// gate_topk.cuh's RoutedSum and GateWeight. The selection is a lexicographic maximum (key
// descending, then the lowest id), so the split does not change it. The merging warps send the
// ids to CTA 0's shared memory with st.async, each store completing its bytes on CTA 0's
// mbarrier (gate_route.cuh's protocol); CTA 0 zeroes the record while they land, then builds it.
//
// The record (vLLM's build_record, routed_expert_route_cute.py): the layout and values of
// route_wide.cu's, built from population counts instead of block scans. A row mask per expert
// gives a slot's rank (the earlier rows that chose its expert) and its expert's count; level l
// of a presence bitmap marks the experts chosen by more than 8 l rows (the slot of rank 8 l
// sets it), so an expert's first 8-row tile is the number of level bits below it, summed over
// the levels: one warp sums each bitmap word's bits over the levels and prefixes them over the
// words, then a slot adds its own word's bits below its expert. route_wide.cu's dealing
// (expert_offset < 0) keeps every other distinct expert in id order: the same warp deals each
// level-0 word's experts from the parity of the experts in the words below it.
//
// PDL: dependents (GEMM1) launch at once and read the record after their own wait. The
// static biases are read before this kernel's grid-dependency wait; the logits, the valid row
// count and the token ids after it. No global access touches the outputs before the wait.

#pragma once

#include "gate_route.cuh"

namespace {

namespace route_levels {
constexpr int kTile = 8;
constexpr int kMaxExperts = 384;
constexpr int kWords = kMaxExperts / 32;  // a bitmap level: one bit an expert

// route_wide.cu's: the most 8-row tiles any routing of rows * top_k slots needs.
__device__ __forceinline__ int MaxCtas(int rows, int top_k, int experts) {
  const int slots = rows * top_k;
  const int filled = experts < slots ? experts : slots;
  return filled + (slots - filled) / kTile;
}

template <int kLevels>
struct Scratch {
  // the rows that chose each expert (rows < 64), rows 32 w .. 32 w + 31 in word w:
  // (route32) 32-bit words, whose shared atomicOr is native (route_wide.cu)
  unsigned int rows_of[2][kMaxExperts];
  unsigned int present[kLevels * kWords];   // level l: the experts chosen by more than 8 l rows
  unsigned int prefix[kWords + 1];          // word w: the tiles of the experts below it; [kWords]: all
};

// Clear the row masks and the bitmap; a block barrier must order it before Build.
template <int kThreads, int kLevels>
__device__ __forceinline__ void Clear(Scratch<kLevels>& s, int thread) {
  for (int x = thread; x < kMaxExperts; x += kThreads) {
    s.rows_of[0][x] = 0U;
    s.rows_of[1][x] = 0U;
  }
  for (int x = thread; x < kLevels * kWords; x += kThreads) s.present[x] = 0U;
}

// route_wide.cu's zeroing: the record's words before the ready words (Build zeroes those of
// the record's tiles). A block barrier must order it before Build.
template <int kThreads>
__device__ __forceinline__ void Zero(int* __restrict__ record, int rows, int top_k, int experts, int thread) {
  const int max_ctas = MaxCtas(rows, top_k, experts);
  const int record_words = 4 + 2 * ((max_ctas + 3) / 4 * 4) + kTile * max_ctas;
  for (int word = thread; word < record_words; word += kThreads) record[word] = 0;
}

// The record and the slot -> row map from the rows' ids (visible to the block), route_wide.cu's
// bit for bit: thread t takes slot t (kThreads >= rows * top_k). expert_offset: the global id of
// local expert 0; negative: dealing to group -1 - expert_offset of two. Every thread of the
// block calls it (it synchronizes the block up to four times).
template <int kThreads, int kLevels>
__device__ __forceinline__ void Build(const int* ids, int* __restrict__ permuted, int* __restrict__ record,
                                      int rows, int top_k, int experts, int expert_offset, Scratch<kLevels>& s,
                                      int thread, int lane, int warp) {
  static_assert(kWords < 32, "one lane a bitmap word, plus the total");
  const int slots = rows * top_k;
  const int max_ctas = MaxCtas(rows, top_k, experts);
  const int cta_words = (max_ctas + 3) / 4 * 4;
  const int limit_offset = 4 + cta_words;
  const int token_offset = 4 + 2 * cta_words;
  const int record_words = token_offset + kTile * max_ctas;
  const bool deal = expert_offset < 0;
  const int group = deal ? -1 - expert_offset : 0;
  const int row = thread / top_k;
  int expert = -1;
  if (thread < slots) {
    expert = ids[thread] - (deal ? 0 : expert_offset);
    if (expert < 0 || expert >= experts) expert = -1;
  }
  if (expert >= 0) {
    atomicOr(&s.rows_of[row >> 5][expert], 1U << (row & 31));
    atomicOr(&s.present[expert >> 5], 1U << (expert & 31));
  }
  __syncthreads();
  if (deal) {
    // the step's distinct experts in id order, dealt alternately to the two groups: lane w
    // keeps its word's experts of this group's parity, from the count of the words below
    if (warp == 0) {
      const unsigned int word = lane < kWords ? s.present[lane] : 0U;
      int below = __popc(word);
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const int up = __shfl_up_sync(0xffffffffU, below, offset);
        if (lane >= offset) below += up;
      }
      below -= __popc(word);
      unsigned int kept = 0U;
      unsigned int rest = word;
      int parity = below & 1;
      while (rest != 0U) {
        const unsigned int bit = rest & (0U - rest);
        if (parity == group) kept |= bit;
        parity ^= 1;
        rest ^= bit;
      }
      if (lane < kWords) s.present[lane] = kept;
    }
    __syncthreads();
    if (expert >= 0 && ((s.present[expert >> 5] >> (expert & 31)) & 1U) == 0U) expert = -1;
  }

  // the slot's rank among its expert's rows; the slot of rank 8 l marks level l
  int count = 0;
  int rank = 0;
  if (expert >= 0) {
    const unsigned int low = s.rows_of[0][expert];
    const unsigned int high = s.rows_of[1][expert];
    count = __popc(low) + __popc(high);
    rank = row < 32 ? __popc(low & ((1U << row) - 1U)) : __popc(low) + __popc(high & ((1U << (row - 32)) - 1U));
    if (rank >= kTile && rank % kTile == 0) {
      atomicOr(&s.present[(rank / kTile) * kWords + (expert >> 5)], 1U << (expert & 31));
    }
  }
  if constexpr (kLevels > 1) __syncthreads();
  // warp 0: each word's tiles over the levels, prefixed over the words (lane kWords: the total)
  if (warp == 0) {
    int column = 0;
    if (lane < kWords) {
#pragma unroll
      for (int level = 0; level < kLevels; ++level) column += __popc(s.present[level * kWords + lane]);
    }
    int inclusive = column;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int up = __shfl_up_sync(0xffffffffU, inclusive, offset);
      if (lane >= offset) inclusive += up;
    }
    if (lane <= kWords) s.prefix[lane] = inclusive - column;
  }
  __syncthreads();
  if (thread == 0) {
    record[0] = s.prefix[kWords] * kTile;
    record[1] = s.prefix[kWords];
  }
  if (thread >= slots) return;
  if (expert < 0) {
    permuted[thread] = -1;
    return;
  }
  const int word = expert >> 5;
  const unsigned int below = (1U << (expert & 31)) - 1U;
  int tile = s.prefix[word];
#pragma unroll
  for (int level = 0; level < kLevels; ++level) tile += __popc(s.present[level * kWords + word] & below);
  const int first = tile * kTile;
  permuted[thread] = first + rank;
  record[token_offset + first + rank] = row;
  if (rank % kTile == 0) {
    const int cta = tile + rank / kTile;
    record[4 + cta] = expert;
    record[limit_offset + cta] = min(first + rank + kTile, first + count);
    record[record_words + cta] = 0;
  }
}
}  // namespace route_levels

// One warp's top-k of its share of a row's experts (expert base + lane + 32 j, j < kPerLane),
// in selection order (vLLM's part_top_k): each step takes the warp's largest key with one max
// reduction, then the lowest expert id holding it with one min; only the winning lane rescans
// its experts. Step k's key, id and unbiased score go to candidate k.
template <int kPerLane, int kTopK>
__device__ __forceinline__ void PartTopK(unsigned int (&key)[kPerLane], const float (&act)[kPerLane], int base,
                                         int lane, unsigned int* cand_key, int* cand_id, float* cand_act) {
  unsigned int best = key[0];
  int best_j = 0;
#pragma unroll
  for (int j = 1; j < kPerLane; ++j) {
    if (key[j] > best) { best = key[j]; best_j = j; }
  }
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const unsigned int top = __reduce_max_sync(0xffffffffU, best);
    const unsigned int mine = best == top ? static_cast<unsigned int>(base + lane + 32 * best_j) : 0xffffffffU;
    const unsigned int win = __reduce_min_sync(0xffffffffU, mine);
    if (mine == win) {
      float won = 0.0f;
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        if (j == best_j) { won = act[j]; key[j] = 0U; }  // 0: below every value's key
      }
      cand_key[k] = top;
      cand_id[k] = static_cast<int>(win);
      cand_act[k] = won;
      best = key[0];
      best_j = 0;
#pragma unroll
      for (int j = 1; j < kPerLane; ++j) {
        if (key[j] > best) { best = key[j]; best_j = j; }
      }
    }
  }
}

// One warp merges a row's kCandidates candidates (lane c holds candidate c) in SelectRow's
// order and normalizes as it does: lanes < kTopK end holding slot `lane`'s weight and id (id -1,
// weight 0 for an invalid row).
template <int kExperts, int kTopK, int kCandidates>
__device__ __forceinline__ void MergeRow(const unsigned int* cand_key, const int* cand_id, const float* cand_act,
                                         bool valid_row, float scale, float eps, int lane, float& out_w,
                                         int& out_id) {
  static_assert(kCandidates <= 32, "one candidate a lane");
  unsigned int key = lane < kCandidates ? cand_key[lane] : 0U;
  const int cid = lane < kCandidates ? cand_id[lane] : kExperts;
  const float cact = lane < kCandidates ? cand_act[lane] : 0.0f;
  float sel_w[kTopK];
  int sel_i[kTopK];
#pragma unroll
  for (int k = 0; k < kTopK; ++k) {
    const unsigned int top = __reduce_max_sync(0xffffffffU, key);
    const unsigned int mine = key == top ? static_cast<unsigned int>(cid) : 0xffffffffU;
    const int id = static_cast<int>(__reduce_min_sync(0xffffffffU, mine));
    const unsigned int owner = __ballot_sync(0xffffffffU, cid == id);
    sel_w[k] = __shfl_sync(0xffffffffU, cact, __ffs(owner) - 1);
    sel_i[k] = id;
    if (cid == id) key = 0U;
  }
  const float sum = RoutedSum<kTopK>(sel_w);
  float w = 0.0f;
  int id = 0;
  if (lane < kTopK) {
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      if (lane == k) { w = sel_w[k]; id = sel_i[k]; }
    }
    w = GateWeight(w, sum, eps, scale);
    if (!valid_row) { w = 0.0f; id = -1; }
  }
  out_w = w;
  out_id = id;
}

template <int kExperts, int kTopK, int kCtas, int kRows, int kParts>
__device__ __forceinline__ void GateRouteWide(
    const float* logits, const float* bias, const float* bias_alt, const void* input_ids, int ids64,
    long long alt_token_id, const int* num_valid, float* __restrict__ weights, int* __restrict__ ids,
    float scale, float eps, int* __restrict__ permuted, int* __restrict__ record, int rows, int experts,
    int expert_offset) {
  constexpr int kThreads = kRows * kParts * 32;
  constexpr int kPerLane = kExperts / (32 * kParts);
  constexpr int kCandidates = kParts * kTopK;
  constexpr int kLevels = (kCtas * kRows + route_levels::kTile - 1) / route_levels::kTile;
  static_assert(kExperts % (32 * kParts) == 0 && kExperts <= route_levels::kMaxExperts, "whole lanes of experts");
  static_assert(kCandidates <= 32, "one merging lane a candidate");
  static_assert(kCtas * kRows * kTopK <= kThreads, "a slot a thread in the record build");
  static_assert(kCtas * kRows <= 64, "one 64-bit row mask per expert");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  DSV41_STAMP(0);
  __shared__ unsigned int cand_key[kRows * kCandidates];
  __shared__ int cand_id[kRows * kCandidates];
  __shared__ float cand_act[kRows * kCandidates];
  __shared__ route_levels::Scratch<kLevels> route_scratch;  // CTA 0
  __shared__ int row_ids_of[kCtas * kRows * kTopK];          // CTA 0: every row's ids
  __shared__ __align__(8) unsigned long long received;      // CTA 0: the other rows' ids landed
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread & 31;
  const int warp = thread >> 5;
  const int local_row = warp / kParts;
  const int part = warp % kParts;
  const int cta = static_cast<int>(ClusterRank());
  // this CTA's rows: cta, cta + kCtas, ...
  const int own = rows > cta ? (rows - cta + kCtas - 1) / kCtas : 0;
  const bool has_row = local_row < own;
  const int row = cta + local_row * kCtas;
  const int base = part * 32 * kPerLane;  // this warp's experts: base + lane + 32 j
  const unsigned int received_address = SharedAddress(&received);
  if (cta == 0) {
    route_levels::Clear<kThreads, kLevels>(route_scratch, thread);
    if (thread == 0) {
      // one arrival (this thread's, with the byte count), completed by the other CTAs' rows'
      // st.async transactions
      const unsigned int bytes = static_cast<unsigned int>((rows - own) * kTopK * 4);
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(received_address) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(received_address), "r"(bytes)
                   : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
  }
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
  float b_main[kPerLane];
  float b_alt[kPerLane];
  if (has_row) {
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      b_main[j] = bias[base + lane + 32 * j];
      b_alt[j] = bias_alt != nullptr ? bias_alt[base + lane + 32 * j] : b_main[j];
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  DSV41_STAMP(1);

  const int valid = num_valid != nullptr ? *num_valid : rows;
  if (has_row) {
    long long token = 0;
    if (input_ids != nullptr) {
      token = ids64 ? static_cast<const long long*>(input_ids)[row]
                    : static_cast<long long>(static_cast<const int*>(input_ids)[row]);
    }
    float s[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) s[j] = logits[row * kExperts + base + lane + 32 * j];
    const bool alt = input_ids != nullptr && row < valid && token == alt_token_id;
    float act[kPerLane];
    unsigned int key[kPerLane];
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      act[j] = GateScore(s[j]);
      key[j] = GateKey(act[j], alt ? b_alt[j] : b_main[j]);
    }
    const int c = local_row * kCandidates + part * kTopK;
    PartTopK<kPerLane, kTopK>(key, act, base, lane, &cand_key[c], &cand_id[c], &cand_act[c]);
  }
  __syncthreads();
  DSV41_STAMP(2);
  // warp part 0 of each row merges it
  const bool merging = has_row && part == 0;
  float w = 0.0f;
  int id = -1;
  if (merging) {
    const int c = local_row * kCandidates;
    MergeRow<kExperts, kTopK, kCandidates>(&cand_key[c], &cand_id[c], &cand_act[c], row < valid, scale, eps, lane,
                                           w, id);
  }
  const bool slot_lane = merging && lane < kTopK;

  if (cta != 0) {
    asm volatile("barrier.cluster.wait;" ::: "memory");  // CTA 0's mbarrier is initialized
    if (slot_lane) {
      const unsigned int remote = MapToRank(SharedAddress(&row_ids_of[row * kTopK + lane]), 0);
      const unsigned int remote_received = MapToRank(received_address, 0);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote),
                   "r"(id), "r"(remote_received)
                   : "memory");
      weights[row * kTopK + lane] = w;
      ids[row * kTopK + lane] = id;
    }
    DSV41_STAMP(4);
    return;
  }

  // CTA 0: its own rows' ids, the record zeroed, then the other rows' ids
  if (slot_lane) {
    row_ids_of[row * kTopK + lane] = id;
    weights[row * kTopK + lane] = w;
    ids[row * kTopK + lane] = id;
  }
  route_levels::Zero<kThreads>(record, rows, kTopK, experts, thread);
  asm volatile("barrier.cluster.wait;" ::: "memory");
  if (thread == 0) {
    unsigned int done = 0;
    while (!done) {
      asm volatile(
          "{\n"
          ".reg .pred p;\n"
          "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n"
          "selp.u32 %0, 1, 0, p;\n"
          "}\n"
          : "=r"(done)
          : "r"(received_address)
          : "memory");
    }
  }
  __syncthreads();
  DSV41_STAMP(3);
  route_levels::Build<kThreads, kLevels>(row_ids_of, permuted, record, rows, kTopK, experts, expert_offset,
                                         route_scratch, thread, lane, warp);
  DSV41_STAMP(4);
}

}  // namespace
