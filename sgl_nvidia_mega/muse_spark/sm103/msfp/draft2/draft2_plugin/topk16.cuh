// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// DRAFT-2 T2: the DFlash draft shard top-16 at TP16 in one launch: [n, V] bf16 (V = vocab / 16 = 12628) -> the 16
// largest values per row (bf16, original bits) and their int64 column ids, sorted descending. Replaces
// sglang radix_topk (FlashInfer top_k sorted + deterministic: Fill + RadixTopK + StableSort + copy) on the draft path.
//
// Order: a 32-bit key per element, (order-preserving bf16 bits) << 16 | (tie-break rank), unique per element:
//   kZeroEq : -0 is keyed as +0 (float compare: equal values, the tie-break decides); else -0 < +0 (bit order,
//             FlashInfer's RadixTopKTraits<bf16>::ToOrdered)
//   kOrder  : equal values -> 0: lower index first; 1: higher index first; 2: FlashInfer 0.7.4 deterministic
//             single-CTA order: its 1024-thread strided traversal (thread i % 1024, then i / 1024) emits >pivot
//             then ==pivot entries in that order and the stable radix sort by value keeps it, so the served output
//             is (value desc, then (i % 1024) * J + i / 1024 asc), J = ceil(V / 1024)
// The served rule is pinned by lab_topk.py against radix_topk on random, tie-heavy and signed-zero rows:
// kZeroEq false + kOrder 2 is bitwise equal (ids and values, contiguous and strided rows) for n <= V / 256, where
// FlashInfer runs RadixTopKMultiCTA; above it FlashInfer switches to FilteredTopK and the plugin falls back.
// Selection (one CTA of 512 threads per row; thread t holds elements t + 512 j, j < kPer, in registers):
//   1. per-thread max key; per-warp bitonic sort of the 32 thread maxima (descending), top 16 -> smem (256 keys)
//   2. tau = the 16th largest of the 512 thread maxima (= of the 256: rank by binary search in the 16 sorted lists)
//   3. the 16 threads whose max >= tau append their keys >= tau (<= 16 kPer candidates; they contain the top 16)
//   4. rank of each candidate among the candidates -> output slot (keys are unique)
// No arithmetic on values: Q1 when the pinned rule matches (bitwise ids and values).
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cuda_runtime.h>

#include <cstdint>

namespace sglang {

namespace d2topk {

constexpr int kK = 16;
constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kPer = 32;                 // V <= 512 * 32 = 16384
constexpr int kCap = kK * kPer;          // candidate bound (16 threads x kPer keys)

constexpr int kFiThreads = 1024;          // FlashInfer RadixTopK BLOCK_THREADS

// tie-break rank of element idx (smaller = earlier = preferred)
template <int kOrder>
__device__ __forceinline__ unsigned tie_rank(int idx, int jn) {
  if constexpr (kOrder == 0) return static_cast<unsigned>(idx);
  if constexpr (kOrder == 1) return 0xffffu - static_cast<unsigned>(idx);
  return static_cast<unsigned>((idx & (kFiThreads - 1)) * jn + (idx >> 10));
}
template <int kOrder>
__device__ __forceinline__ int rank_index(unsigned r, int jn) {
  if constexpr (kOrder == 0) return static_cast<int>(r);
  if constexpr (kOrder == 1) return static_cast<int>(0xffffu - r);
  return static_cast<int>((r % static_cast<unsigned>(jn)) * kFiThreads + r / static_cast<unsigned>(jn));
}

template <bool kZeroEq, int kOrder>
__device__ __forceinline__ unsigned make_key(unsigned b, int idx, int jn) {
  if (kZeroEq && b == 0x8000u) b = 0u;
  const unsigned o = (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
  return (o << 16) | (0xffffu - tie_rank<kOrder>(idx, jn));  // valid keys > 0: tie ranks < 16384
}

template <bool kUsePDL, bool kZeroEq, int kOrder>
__global__ void __launch_bounds__(kThreads) topk16_kernel(const uint16_t* __restrict__ x, long long rs, int v,
                                                          uint16_t* __restrict__ vals, long long* __restrict__ ids) {
  __shared__ unsigned s_top[kWarps * kK];
  __shared__ unsigned s_cand[kCap];
  __shared__ unsigned s_tau;
  __shared__ int s_nc;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const uint16_t* row = x + static_cast<long long>(blockIdx.x) * rs;
  const int jn = (v + kFiThreads - 1) / kFiThreads;
  if (tid == 0) s_nc = 0;
  if constexpr (kUsePDL) asm volatile("griddepcontrol.wait;" ::: "memory");
  if constexpr (kUsePDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  unsigned key[kPer];
  unsigned mx = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kThreads;
    key[j] = 0u;  // padding: below every valid key
    if (i < v) key[j] = make_key<kZeroEq, kOrder>(__ldg(row + i), i, jn);
    mx = key[j] > mx ? key[j] : mx;
  }

  // 1. warp bitonic sort of the thread maxima, descending over lanes
  unsigned s = mx;
#pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const unsigned y = __shfl_xor_sync(0xffffffffu, s, j);
      const bool desc = (lane & k) == 0;
      const bool low = (lane & j) == 0;
      const unsigned hi = s > y ? s : y, lo = s > y ? y : s;
      s = (desc == low) ? hi : lo;
    }
  }
  if (lane < kK) s_top[w * kK + lane] = s;
  __syncthreads();

  // 2. tau: the entry of rank 15 among the 256 (16 descending lists of 16)
  if (tid < kWarps * kK) {
    const unsigned e = s_top[tid];
    int rank = 0;
#pragma unroll
    for (int l = 0; l < kWarps; ++l) {
      const unsigned* L = s_top + l * kK;
      int c = 0;
#pragma unroll
      for (int st = 8; st > 0; st >>= 1)
        if (L[c + st - 1] > e) c += st;
      if (c == kK - 1 && L[kK - 1] > e) c = kK;
      rank += c;
    }
    if (rank == kK - 1) s_tau = e;
  }
  __syncthreads();
  const unsigned tau = s_tau;

  // 3. candidates: every key >= tau (only threads whose max >= tau hold any)
  if (mx >= tau) {
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (key[j] >= tau) s_cand[atomicAdd(&s_nc, 1)] = key[j];
  }
  __syncthreads();

  // 4. rank among the candidates -> output slot
  const int nc = s_nc;
  for (int c = tid; c < nc; c += kThreads) {
    const unsigned e = s_cand[c];
    int rank = 0;
    for (int o = 0; o < nc; ++o) rank += s_cand[o] > e;
    if (rank < kK) {
      const int idx = rank_index<kOrder>(0xffffu - (e & 0xffffu), jn);
      vals[static_cast<long long>(blockIdx.x) * kK + rank] = row[idx];
      ids[static_cast<long long>(blockIdx.x) * kK + rank] = idx;
    }
  }
}

}  // namespace d2topk

template <bool kUsePDL, bool kZeroEq, int kOrder>
struct Topk16 {
  // x: [n, v] bf16 rows at element stride rs (unit column stride); vals [n, 16] bf16, ids [n, 16] int64 contiguous
  static void run(int64_t x, int64_t rs, int64_t n, int64_t v, int64_t vals, int64_t ids, int64_t stream) {
    host::RuntimeCheck(v >= d2topk::kThreads && v <= d2topk::kThreads * d2topk::kPer, "topk16: v out of range");
    if (n <= 0) return;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(n));
    cfg.blockDim = dim3(d2topk::kThreads);
    cfg.stream = reinterpret_cast<cudaStream_t>(stream);
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = kUsePDL ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, d2topk::topk16_kernel<kUsePDL, kZeroEq, kOrder>,
                                             reinterpret_cast<const uint16_t*>(x), static_cast<long long>(rs),
                                             static_cast<int>(v), reinterpret_cast<uint16_t*>(vals),
                                             reinterpret_cast<long long*>(ids));
    host::RuntimeCheck(e == cudaSuccess, "topk16 launch failed: ", cudaGetErrorString(e));
  }
};

}  // namespace sglang
