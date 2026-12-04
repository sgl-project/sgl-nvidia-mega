// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Route kernel of the DeepSeek-V4.1 low-batch routed-expert GEMMs for 9-64
// rows. Same record as route.cuh, but an expert chosen by more than 8 rows owns
// ceil(count / 8) consecutive 8-row CTAs, so the unchanged GEMM pair (one
// expert and one row limit per CTA) serves it in several tiles. An expert's
// first CTA is the exclusive prefix sum of the tiles of the experts below it
// (one block scan over the expert ids); a slot's rank is the number of earlier
// rows that chose the expert (a row mask per expert). (route32) The
// mask is two 32-bit words, rows 32 w .. 32 w + 31 in word w: a 32-bit shared
// atomicOr is one native instruction, a 64-bit one a compare-and-swap loop that
// serializes the slots of an expert.
//
// PDL as route.cu: dependents launch at once and read the record after their
// own wait.

namespace {
constexpr int kTile = 8;
constexpr int kMaxExperts = 384;
constexpr int kThreads = 512; // >= rows * top_k (64 * 8) and >= kMaxExperts
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ int MaxCtas(int rows, int top_k, int experts) {
  const int slots = rows * top_k;
  const int filled = experts < slots ? experts : slots;
  return filled + (slots - filled) / kTile;
}

// Block-wide inclusive scan of `value` (thread order); `warp_total` ends holding
// the warps' inclusive totals. Every thread calls it.
__device__ __forceinline__ int BlockInclusiveScan(int value, int *warp_total,
                                                  int lane, int warp) {
  int inclusive = value;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int up = __shfl_up_sync(0xffffffffU, inclusive, offset);
    if (lane >= offset)
      inclusive += up;
  }
  if (lane == 31)
    warp_total[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    int total = lane < kWarps ? warp_total[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int up = __shfl_up_sync(0xffffffffU, total, offset);
      if (lane >= offset)
        total += up;
    }
    if (lane < kWarps)
      warp_total[lane] = total;
  }
  __syncthreads();
  return inclusive + (warp > 0 ? warp_total[warp - 1] : 0);
}
} // namespace

// experts (local) <= 384; rows <= 64; rows * top_k <= 512. expert_offset: the
// global id of local expert 0, as in route.cuh; negative: balanced dealing to
// group -1 - expert_offset of two (route.cuh), the rank holding every expert.
// barrier: unused.
extern "C" __global__
__launch_bounds__(kThreads) void dsv41_routed_expert_route_wide(
    const int *ids, int *__restrict__ permuted, int *__restrict__ record,
    int rows, int top_k, int experts, int expert_offset) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ unsigned int rows_of[2][kMaxExperts];
  __shared__ int first_cta[kMaxExperts];
  __shared__ int warp_total[kWarps];
  const int thread = static_cast<int>(threadIdx.x);
  const int lane = thread & 31;
  const int warp = thread >> 5;
  for (int e = thread; e < kMaxExperts; e += kThreads) {
    rows_of[0][e] = 0U;
    rows_of[1][e] = 0U;
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;" ::: "memory");

  const int slots = rows * top_k;
  const int max_ctas = MaxCtas(rows, top_k, experts);
  const int cta_words = (max_ctas + 3) / 4 * 4;
  const int limit_offset = 4 + cta_words;
  const int token_offset = 4 + 2 * cta_words;
  const int record_words = token_offset + kTile * max_ctas;
  for (int word = thread; word < record_words; word += kThreads)
    record[word] = 0;
  // the ready words (route.cuh) after them: zeroed below for the record's CTAs

  const bool deal = expert_offset < 0;
  const int group = deal ? -1 - expert_offset : 0;
  const int row = thread / top_k;
  int expert = -1;
  if (thread < slots) {
    expert = ids[thread] - (deal ? 0 : expert_offset);
    if (expert < 0 || expert >= experts)
      expert = -1;
  }
  if (expert >= 0)
    atomicOr(&rows_of[row >> 5][expert], 1U << (row & 31));
  __syncthreads();
  if (deal) {
    // the expert's deal rank among the step's distinct experts; drop the other
    // group's
    const int present =
        thread < experts && (rows_of[0][thread] | rows_of[1][thread]) != 0U;
    const int rank =
        BlockInclusiveScan(present, warp_total, lane, warp) - present;
    if (present && (rank & 1) != group) {
      rows_of[0][thread] = 0U;
      rows_of[1][thread] = 0U;
    }
    __syncthreads();
    if (expert >= 0 && (rows_of[0][expert] | rows_of[1][expert]) == 0U)
      expert = -1;
  }

  // Exclusive scan of tiles(e) = ceil(count(e) / 8) over e = thread.
  const int chosen =
      thread < experts ? __popc(rows_of[0][thread]) + __popc(rows_of[1][thread])
                       : 0;
  const int tiles = (chosen + kTile - 1) / kTile;
  int inclusive = tiles;
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const int up = __shfl_up_sync(0xffffffffU, inclusive, offset);
    if (lane >= offset)
      inclusive += up;
  }
  if (lane == 31)
    warp_total[warp] = inclusive;
  __syncthreads();
  if (warp == 0) {
    int total = lane < kWarps ? warp_total[lane] : 0;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const int up = __shfl_up_sync(0xffffffffU, total, offset);
      if (lane >= offset)
        total += up;
    }
    if (lane < kWarps)
      warp_total[lane] = total;
  }
  __syncthreads();
  if (thread < experts)
    first_cta[thread] =
        inclusive - tiles + (warp > 0 ? warp_total[warp - 1] : 0);
  if (thread == 0) {
    record[0] = warp_total[kWarps - 1] * kTile;
    record[1] = warp_total[kWarps - 1];
  }
  __syncthreads();

  if (thread >= slots)
    return;
  if (expert < 0) {
    permuted[thread] = -1;
    return;
  }
  const unsigned int low = rows_of[0][expert];
  const unsigned int high = rows_of[1][expert];
  const int count = __popc(low) + __popc(high);
  const int rank =
      row < 32 ? __popc(low & ((1U << row) - 1U))
               : __popc(low) + __popc(high & ((1U << (row - 32)) - 1U));
  const int base_row = first_cta[expert] * kTile;
  permuted[thread] = base_row + rank;
  record[token_offset + base_row + rank] = row;
  if (rank % kTile == 0) {
    const int cta = first_cta[expert] + rank / kTile;
    record[4 + cta] = expert;
    record[limit_offset + cta] = min((cta + 1) * kTile, base_row + count);
    record[record_words + cta] = 0;
  }
}
