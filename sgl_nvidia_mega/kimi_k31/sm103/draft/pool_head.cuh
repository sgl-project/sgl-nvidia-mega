// SPDX-License-Identifier: Apache-2.0
// The corrector's block-shared candidate pool from the vocab-sharded logits, without the full gather
// (the algorithm of kimi_k31/draft/pool_reference.py, in one exchange).
//
// SGLang's corrector (domino_utils.corrector_unary_scores) scores a block's draft slots on the full logits:
// score_v = max over the corrected slots of logit[slot, v], the pool = the K ids of largest score, and every
// corrected slot's logit at the pool ids; an uncorrected (unary) slot takes its argmax. Each TP rank holds a
// contiguous vocabulary shard of the BF16 logits. One cluster of `ranks` CTAs per request:
//
//  A. CTA c takes 1/ranks of this rank's columns. key = the order-preserving 16 bits of the BF16 max over the
//     corrected slots (-0 as +0). The rank's top K (K' = min(K, shard) real ones; the rest of the K records are
//     empty) is found by a two-pass 8-bit radix select over the cluster (histograms summed in CTA 0 with DSMEM
//     atomics), ties to the smallest ids. The K records go, in id order, to every rank's box with 64-bit
//     multimem stores. A record is `entries` 64-bit words, word e = (BF16 bits of slot 2e << 48 | slot 2e + 1
//     << 32 | id << 8 | tag), slot C (one past the corrected slots) holding the max's key. A unary slot's
//     argmax over the shard is one word (key << 48 | id << 8 | tag).
//  B. CTA q polls rank q's K records until every word carries this call's tag; the same select over all
//     ranks x K keys gives the global K-th key t. The pool is every key above t plus the ties at t with the
//     smallest global ids (lower ranks first, then smaller ids), so it is exact and deterministic (value desc,
//     id asc) and comes out in ascending id order. CTA q writes rank q's picks at their pool positions.
//
// Exchange (as sm103/dsa/split_merge.cuh): a 64-bit word carries its payload with an 8-bit tag, written by
// one 64-bit multimem store and read by one 64-bit relaxed load, so a reader that sees this call's tag sees
// its payload. Per request a call counter: tag = call % 255 + 1, buffer = call parity. A rank rewrites a
// parity buffer only after it has read every peer's words of the call in between, which every peer wrote
// after it had finished reading that buffer.
//
// Progress with more requests than co-resident clusters (unverified): a cluster spins on its peers' records of
// the same request, so every rank must start the requests' clusters in the same order; CUDA launches a grid's
// clusters in order in practice, which is not a documented guarantee. Tested at batch 1 on 16 ranks and at
// batch 3 on 4 ranks; a larger batch at 16 ranks is unverified.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/ptx.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace sglang {
namespace pool_head {

namespace cg = cooperative_groups;

constexpr uint32_t kThreads = 512;
constexpr uint32_t kWarps = kThreads / 32;
// One CTA per rank: the largest cluster on SM100 / SM103 (non-portable; knowledge/arch/hardware/REFERENCE.md).
constexpr uint32_t kMaxRanks = 16;
// A word's id field; all ones marks an empty record.
constexpr uint32_t kNoId = (1u << 24) - 1;

struct Params {
  const uint16_t* logits;  // this rank's shard, BF16 bits: [requests * rows_per_request, >= width], row stride
  int64_t logits_stride;   // elements
  uint32_t rows_per_request, first_row;  // request b's slot s is row b * rows_per_request + first_row + s
  uint32_t slots, unary;   // S slots, the first `unary` uncorrected
  uint32_t width;          // this rank's columns
  uint32_t vocab_start;    // global id of column 0
  uint32_t pool;           // K
  uint32_t entries;        // words per record: ceil((S - unary + 1) / 2)
  uint32_t max_requests;
  uint32_t rank, ranks;
  uint64_t* box;           // this rank's box (see box_words)
  uint64_t* mc;            // its multicast address
  int64_t* counters;       // [max_requests] calls
  int64_t* candidate_ids;  // [requests, K]
  float* scores;           // [requests, S - unary, K]
  int64_t* unary_picks;    // [requests, unary]
};

// Box: [2 parities][max_requests][ranks][K][entries] record words, then [2][max_requests][ranks][unary] words.
SGL_DEVICE_HOST int64_t record_words(const Params& p) {
  return 2LL * p.max_requests * p.ranks * p.pool * p.entries;
}

// Columns per CTA: this rank's columns split over the cluster, a multiple of 8 (16-byte rows in shared memory).
SGL_DEVICE_HOST uint32_t cta_columns(const Params& p) {
  return ((p.width + p.ranks - 1) / p.ranks + 7) / 8 * 8;
}

// Order-preserving 16-bit key of a BF16 value (larger key = larger value; -0 and +0 equal).
SGL_DEVICE uint32_t key16(uint32_t bits) {
  bits = bits == 0x8000u ? 0u : bits;
  return (bits & 0x8000u) ? (~bits & 0xFFFFu) : (bits | 0x8000u);
}

// Half h (0: bits 48..63, 1: bits 32..47) of a word.
SGL_DEVICE uint32_t half_of(uint64_t word, uint32_t h) {
  return static_cast<uint32_t>(word >> (h ? 32 : 48)) & 0xFFFFu;
}

struct Shared {
  uint32_t local[256];         // this CTA's histogram of the current pass
  uint32_t total[4][256];      // CTA 0: the cluster's histograms (A high, A low, B high, B low)
  uint32_t counts[2][kMaxRanks][2];  // CTA 0: each CTA's (above, ties) in A and in B
  uint32_t view[256];          // a copy of CTA 0's current histogram
  uint32_t scan[kWarps][2];
  uint32_t digit, above;       // the selected digit and the keys above its bin
};

// Exclusive block scan of two counters; returns the CTA totals.
SGL_DEVICE uint2 block_scan2(uint32_t a, uint32_t b, uint32_t& a_before, uint32_t& b_before, Shared& s) {
  const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  uint32_t ia = a, ib = b;
#pragma unroll
  for (uint32_t off = 1; off < 32; off *= 2) {
    const uint32_t ta = __shfl_up_sync(0xffffffffu, ia, off), tb = __shfl_up_sync(0xffffffffu, ib, off);
    if (lane >= off) ia += ta, ib += tb;
  }
  if (lane == 31) s.scan[warp][0] = ia, s.scan[warp][1] = ib;
  __syncthreads();
  uint2 total{0, 0}, before{0, 0};
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    if (w == warp) before = total;
    total.x += s.scan[w][0], total.y += s.scan[w][1];
  }
  a_before = before.x + ia - a;
  b_before = before.y + ib - b;
  __syncthreads();
  return total;
}

// The bin of CTA 0's histogram `pass` holding the k-th largest key (1-based k), and the keys above that bin:
// copied into this CTA, then warp 0 scans it from the top.
SGL_DEVICE void find_bin(const cg::cluster_group& cluster, uint32_t pass, uint32_t k, Shared& s) {
  const uint32_t lane = threadIdx.x % 32;
  const Shared* const root = cluster.map_shared_rank(&s, 0);
  if (threadIdx.x < 256) s.view[threadIdx.x] = root->total[pass][threadIdx.x];
  __syncthreads();
  if (threadIdx.x < 32) {
    // Lane l holds bins 255 - 8 l - j (j < 8): the bins in descending order.
    uint32_t mine = 0;
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) mine += s.view[255 - 8 * lane - j];
    uint32_t inclusive = mine;
#pragma unroll
    for (uint32_t off = 1; off < 32; off *= 2) {
      const uint32_t t = __shfl_up_sync(0xffffffffu, inclusive, off);
      if (lane >= off) inclusive += t;
    }
    uint32_t before = inclusive - mine;
    if (before < k && k <= inclusive) {
#pragma unroll 1
      for (uint32_t j = 0; j < 8; ++j) {
        const uint32_t bin = 255 - 8 * lane - j, n = s.view[bin];
        if (before + n >= k) {
          s.digit = bin, s.above = before;
          break;
        }
        before += n;
      }
    }
  }
  __syncthreads();
}


// The k-th largest of the cluster's keys (1 <= k <= their number): two 8-bit passes. visit(f) calls f(key) for
// each of this CTA's keys (every thread its own). Returns t; `above` = the cluster's keys greater than t.
template <typename Visit>
SGL_DEVICE uint32_t cluster_kth(const cg::cluster_group& cluster, Visit visit, uint32_t k, uint32_t first_pass,
                                Shared& s, uint32_t& above) {
  Shared* const root = cluster.map_shared_rank(&s, 0);
  uint32_t high = 0, high_above = 0;
#pragma unroll 1
  for (uint32_t step = 0; step < 2; ++step) {
    // The top keys share few bins: lanes with the same bin add once (warp-aggregated).
    visit([&](uint32_t key) {
      const uint32_t bin = step == 0 ? key >> 8 : (key >> 8) == high ? key & 255u : 256u;
      const uint32_t same = __match_any_sync(__activemask(), bin);
      if (bin < 256 && (threadIdx.x % 32) == __ffs(same) - 1) atomicAdd(&s.local[bin], __popc(same));
    });
    __syncthreads();
    if (threadIdx.x < 256) {
      const uint32_t n = s.local[threadIdx.x];
      if (n) atomicAdd(&root->total[first_pass + step][threadIdx.x], n);
      s.local[threadIdx.x] = 0;
    }
    cluster.sync();
    find_bin(cluster, first_pass + step, step == 0 ? k : k - high_above, s);
    if (step == 0) {
      high = s.digit, high_above = s.above;
    }
  }
  above = high_above + s.above;
  return high << 8 | s.digit;
}

// After cluster_kth: this CTA's (above, ties) to CTA 0, then every CTA's, and the pool positions of this CTA's
// picks: ties go to lower CTAs first. Returns this CTA's first position and its tie share.
SGL_DEVICE uint2 place(const cg::cluster_group& cluster, uint32_t phase, uint32_t above_cta, uint32_t ties_cta,
                       uint32_t need, Shared& s) {
  Shared* const root = cluster.map_shared_rank(&s, 0);
  const uint32_t me = cluster.block_rank();
  if (threadIdx.x == 0) root->counts[phase][me][0] = above_cta, root->counts[phase][me][1] = ties_cta;
  cluster.sync();
  // The lower CTAs' counts, read from CTA 0 in parallel (one remote load per thread), then summed.
  if (threadIdx.x < 2 * me) s.view[threadIdx.x] = root->counts[phase][threadIdx.x / 2][threadIdx.x % 2];
  __syncthreads();
  uint32_t offset = 0, ties_before = 0;
#pragma unroll 1
  for (uint32_t c = 0; c < me; ++c) {
    const uint32_t a = s.view[2 * c], t = s.view[2 * c + 1];
    const uint32_t share = ties_before >= need ? 0 : min(t, need - ties_before);
    offset += a + share;
    ties_before += t;
  }
  const uint32_t share = ties_before >= need ? 0 : min(ties_cta, need - ties_before);
  __syncthreads();  // s.view is reused
  return {offset, share};
}


__global__ __launch_bounds__(kThreads, 1) void pool_head_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t dynamic[];
  __shared__ Shared s;
  // A dependent launched with PDL (the corrector rollout) may start now: it reads this kernel's outputs only after
  // griddepcontrol.wait, which waits for this grid's completion.
  device::PDLTriggerSecondary<true>();
  const cg::cluster_group cluster = cg::this_cluster();
  const uint32_t me = cluster.block_rank(), b = blockIdx.y, tid = threadIdx.x;
  const uint32_t C = p.slots - p.unary, K = p.pool, E = p.entries;
  const int64_t call = p.counters[b];
  const uint64_t tag = static_cast<uint64_t>(call % 255) + 1;
  const uint32_t parity = static_cast<uint32_t>(call & 1);
  // This request's records of rank q (any rank's box has the same layout).
  const auto records = [&](uint64_t* box, uint32_t q) {
    return box + ((static_cast<int64_t>(parity) * p.max_requests + b) * p.ranks + q) * K * E;
  };
  const auto unary_words = [&](uint64_t* box, uint32_t q) {
    return box + record_words(p) + ((static_cast<int64_t>(parity) * p.max_requests + b) * p.ranks + q) * p.unary;
  };
  // Dynamic shared memory: this CTA's column keys (A), then rank `me`'s records (B), then the unary best words
  // ([unary] this CTA's, then in CTA 0 [ranks][unary] every CTA's).
  const uint32_t per_cta = cta_columns(p);
  uint16_t* const keys = reinterpret_cast<uint16_t*>(dynamic);
  uint16_t* const staged = keys + per_cta;  // [S][per_cta]: this CTA's columns of the request's slot rows
  uint64_t* const polled = reinterpret_cast<uint64_t*>(staged + static_cast<int64_t>(p.slots) * per_cta);
  unsigned long long* const best = reinterpret_cast<unsigned long long*>(polled + static_cast<int64_t>(K) * E);

  if (tid < 256) {
    s.local[tid] = 0;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) s.total[i][tid] = 0;
  }
  for (uint32_t u = tid; u < p.unary; u += kThreads) best[u] = 0;
  cluster.sync();
  unsigned long long* const root_slots =
      reinterpret_cast<unsigned long long*>(cluster.map_shared_rank(reinterpret_cast<void*>(best), 0)) + p.unary;

  // ---- A: this rank's top K of its shard, published ----
  const uint32_t c0 = min(p.width, me * per_cta), c1 = min(p.width, c0 + per_cta), n = c1 - c0;
  const uint32_t m = (n + kThreads - 1) / kThreads;  // contiguous columns per thread
  const uint32_t t0 = min(n, tid * m), t1 = min(n, t0 + m);
  const uint16_t* const rows = p.logits + (static_cast<int64_t>(b) * p.rows_per_request + p.first_row) * p.logits_stride;
  // The CTA's columns of the S rows into shared memory: 16-byte loads when aligned (per_cta is a multiple of 8),
  // all in flight together.
  {
    const bool vec = p.logits_stride % 8 == 0 && reinterpret_cast<uintptr_t>(rows) % 16 == 0;
    const uint32_t groups = per_cta / 8, items = p.slots * groups;
#pragma unroll 4
    for (uint32_t v = tid; v < items; v += kThreads) {
      const uint32_t row = v / groups, g = v % groups, col = 8 * g;
      const uint16_t* const src = rows + row * p.logits_stride + c0 + col;
      uint16_t* const dst = staged + row * per_cta + col;
      if (vec && col + 8 <= n) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (uint32_t j = 0; j < 8; ++j) dst[j] = col + j < n ? src[j] : 0;
      }
    }
  }
  __syncthreads();
  const auto at_slot = [&](uint32_t slot, uint32_t i) -> uint32_t { return staged[slot * per_cta + i]; };
#pragma unroll 1
  for (uint32_t i = t0; i < t1; ++i) {
    uint32_t key = 0;
#pragma unroll 1
    for (uint32_t s_ = p.unary; s_ < p.slots; ++s_) key = max(key, key16(at_slot(s_, i)));
    keys[i] = static_cast<uint16_t>(key);
  }
  // Unary slots: the shard's argmax (value desc, id asc) as (key << 24 | ~id): per CTA, then to CTA 0's slot.
  if (p.unary > 0) {
#pragma unroll 1
    for (uint32_t u = 0; u < p.unary; ++u) {
      unsigned long long mine = 0;
#pragma unroll 1
      for (uint32_t i = t0; i < t1; ++i) {
        const uint32_t id = p.vocab_start + c0 + i;
        mine = max(mine, static_cast<unsigned long long>(key16(at_slot(u, i))) << 24 | (kNoId - id));
      }
#pragma unroll
      for (uint32_t off = 16; off > 0; off /= 2) mine = max(mine, __shfl_xor_sync(0xffffffffu, mine, off));
      if (tid % 32 == 0 && mine) atomicMax(best + u, mine);
    }
    __syncthreads();
    for (uint32_t u = tid; u < p.unary; u += kThreads) root_slots[me * p.unary + u] = best[u];
  }
  __syncthreads();
  const uint32_t real = min(K, p.width);  // records with a column; the rest of the K are empty
  uint32_t above_a;
  const uint32_t ta = cluster_kth(
      cluster, [&](auto f) { for (uint32_t i = t0; i < t1; ++i) f(keys[i]); }, real, 0, s, above_a);
  {
    uint32_t above = 0, ties = 0;
    for (uint32_t i = t0; i < t1; ++i) above += keys[i] > ta, ties += keys[i] == ta;
    uint32_t above_before, ties_before;
    const uint2 totals = block_scan2(above, ties, above_before, ties_before, s);
    const uint2 at = place(cluster, 0, totals.x, totals.y, real - above_a, s);
    // This thread's first position and its tie budget.
    uint32_t pos = at.x + above_before + min(ties_before, at.y);
    uint32_t budget = ties_before >= at.y ? 0 : min(ties, at.y - ties_before);
    uint64_t* const dst = records(p.mc, p.rank);
#pragma unroll 1
    for (uint32_t i = t0; i < t1; ++i) {
      const uint32_t key = keys[i];
      bool take = key > ta;
      if (key == ta && budget > 0) take = true, --budget;
      if (!take) continue;
      const uint64_t id = p.vocab_start + c0 + i;
#pragma unroll 1
      for (uint32_t e = 0; e < E; ++e) {
        uint64_t word = id << 8 | tag;
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
          const uint32_t slot = 2 * e + h;
          const uint32_t bits = slot < C ? at_slot(p.unary + slot, i) : slot == C ? key : 0;
          word |= static_cast<uint64_t>(bits) << (h ? 32 : 48);
        }
        device::ptx::multimem_store_relaxed(dst + static_cast<int64_t>(pos) * E + e, word);
      }
      ++pos;
    }
    // Empty records past a shard narrower than K, and the unary words.
    if (me == 0) {
      for (uint32_t w = real * E + tid; w < K * E; w += kThreads) {
        device::ptx::multimem_store_relaxed(dst + w, static_cast<uint64_t>(kNoId) << 8 | tag);
      }
      for (uint32_t u = tid; u < p.unary; u += kThreads) {
        unsigned long long v = 0;  // every CTA's slot landed before place()'s cluster sync
        for (uint32_t c = 0; c < p.ranks; ++c) v = max(v, best[p.unary + c * p.unary + u]);
        const uint64_t id = kNoId - static_cast<uint32_t>(v & kNoId);
        device::ptx::multimem_store_relaxed(unary_words(p.mc, p.rank) + u, (v >> 24) << 48 | id << 8 | tag);
      }
    }
  }

  // ---- B: rank `me`'s records of every rank, polled; the global top K ----
  {
    // Word w = base + j * kThreads per thread (coalesced), kPoll loads in flight, then the tags checked.
    constexpr uint32_t kPoll = 8;
    const uint64_t* const src = records(p.box, me);
    const uint32_t words = K * E;
#pragma unroll 1
    for (uint32_t base = tid; base < words; base += kPoll * kThreads) {
      uint32_t pending = 0;
#pragma unroll
      for (uint32_t j = 0; j < kPoll; ++j) pending |= (base + j * kThreads < words ? 1u : 0u) << j;
      while (pending) {
        uint64_t v[kPoll];
#pragma unroll
        for (uint32_t j = 0; j < kPoll; ++j) {
          if (pending >> j & 1) v[j] = device::ptx::load_relaxed_sys(src + base + j * kThreads);
        }
#pragma unroll
        for (uint32_t j = 0; j < kPoll; ++j) {
          if ((pending >> j & 1) && (v[j] & 255) == tag) polled[base + j * kThreads] = v[j], pending &= ~(1u << j);
        }
      }
    }
  }
  __syncthreads();
  // This thread's records (contiguous, so the ties keep id order).
  const uint32_t rpt = (K + kThreads - 1) / kThreads, r0 = min(K, tid * rpt), r1 = min(K, r0 + rpt);
  const uint32_t key_word = C / 2, key_half = C % 2;
  const auto key_of = [&](uint32_t r) { return half_of(polled[static_cast<int64_t>(r) * E + key_word], key_half); };
  uint32_t above_b;
  const uint32_t tb = cluster_kth(
      cluster, [&](auto f) { for (uint32_t r = r0; r < r1; ++r) if ((polled[static_cast<int64_t>(r) * E] >> 8 & kNoId) != kNoId) f(key_of(r)); },
      K, 2, s, above_b);
  {
    uint32_t above = 0, ties = 0;
    for (uint32_t r = r0; r < r1; ++r) {
      if ((polled[static_cast<int64_t>(r) * E] >> 8 & kNoId) == kNoId) continue;
      const uint32_t key = key_of(r);
      above += key > tb, ties += key == tb;
    }
    uint32_t above_before, ties_before;
    const uint2 totals = block_scan2(above, ties, above_before, ties_before, s);
    const uint2 at = place(cluster, 1, totals.x, totals.y, K - above_b, s);
    uint32_t pos = at.x + above_before + min(ties_before, at.y);
    uint32_t budget = ties_before >= at.y ? 0 : min(ties, at.y - ties_before);
#pragma unroll 1
    for (uint32_t r = r0; r < r1; ++r) {
      const uint64_t* const rec = polled + static_cast<int64_t>(r) * E;
      if ((rec[0] >> 8 & kNoId) == kNoId) continue;
      const uint32_t key = key_of(r);
      bool take = key > tb;
      if (key == tb && budget > 0) take = true, --budget;
      if (!take) continue;
      p.candidate_ids[static_cast<int64_t>(b) * K + pos] = static_cast<int64_t>(rec[0] >> 8 & kNoId);
#pragma unroll 1
      for (uint32_t slot = 0; slot < C; ++slot) {
        const uint32_t bits = half_of(rec[slot / 2], slot % 2);
        p.scores[(static_cast<int64_t>(b) * C + slot) * K + pos] = __uint_as_float(bits << 16);
      }
      ++pos;
    }
  }
  // Unary picks: CTA 0 polls every rank's word per unary slot.
  if (me == 0 && p.unary > 0) {
    __syncthreads();
    for (uint32_t u = tid; u < p.unary; u += kThreads) best[u] = 0;
    __syncthreads();
    for (uint32_t w = tid; w < p.ranks * p.unary; w += kThreads) {
      const uint32_t q = w / p.unary, u = w % p.unary;
      const uint64_t* const at = unary_words(p.box, q) + u;
      uint64_t v;
      do v = device::ptx::load_relaxed_sys(at);
      while ((v & 255) != tag);
      const uint32_t id = static_cast<uint32_t>(v >> 8) & kNoId;
      atomicMax(best + u, static_cast<unsigned long long>(half_of(v, 0)) << 24 | (kNoId - id));
    }
    __syncthreads();
    for (uint32_t u = tid; u < p.unary; u += kThreads) {
      p.unary_picks[static_cast<int64_t>(b) * p.unary + u] = kNoId - static_cast<uint32_t>(best[u] & kNoId);
    }
  }
  // No CTA may exit while a peer can still read its shared memory (CTA 0's counts).
  cluster.sync();
  if (me == 0 && tid == 0) p.counters[b] = call + 1;
}

}  // namespace pool_head

struct PoolHeadKernel {
  // Dynamic shared memory per CTA: the CTA's columns of the slot rows and their keys, one rank's K records, and
  // the unary words.
  static size_t smem_bytes(int64_t width, int64_t ranks, int64_t pool, int64_t slots, int64_t unary) {
    pool_head::Params p{};
    p.width = static_cast<uint32_t>(width);
    p.ranks = static_cast<uint32_t>(ranks);
    const size_t per_cta = pool_head::cta_columns(p), entries = (slots - unary + 2) / 2;
    return per_cta * 2 * (1 + slots) + static_cast<size_t>(pool) * entries * 8 + (1 + ranks) * unary * 8;
  }

  // Whether a launch with these sizes fits the current device: a cluster of `ranks` CTAs (2..16) whose dynamic
  // plus static shared memory fits one CTA's opt-in limit, ids in 24 bits, and enough records for the pool.
  static bool fits(int64_t width, int64_t vocab_start, int64_t ranks, int64_t pool, int64_t slots, int64_t unary) {
    using namespace host;
    if (ranks < 2 || ranks > pool_head::kMaxRanks || slots - unary < 1 || pool < 1 || pool > width * ranks) return false;
    if (vocab_start + width >= pool_head::kNoId) return false;
    int device = 0, optin = 0;
    RuntimeDeviceCheck(cudaGetDevice(&device));
    RuntimeDeviceCheck(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const auto kernel = pool_head::pool_head_kernel;
    cudaFuncAttributes attributes{};
    RuntimeDeviceCheck(cudaFuncGetAttributes(&attributes, kernel));
    const size_t smem = smem_bytes(width, ranks, pool, slots, unary);
    if (smem + attributes.sharedSizeBytes > static_cast<size_t>(optin)) return false;
    // And the device co-schedules such a cluster.
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(static_cast<uint32_t>(ranks), 1);
    config.blockDim = dim3(pool_head::kThreads);
    config.dynamicSmemBytes = smem;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {static_cast<uint32_t>(ranks), 1, 1};
    config.attrs = &attr;
    config.numAttrs = 1;
    int clusters = 0;
    RuntimeDeviceCheck(cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
    return clusters > 0;
  }

  // Words of the symmetric box for these sizes (int64 elements).
  static int64_t box_words(int64_t max_requests, int64_t ranks, int64_t pool, int64_t slots, int64_t unary) {
    const int64_t entries = (slots - unary + 2) / 2;
    return 2 * max_requests * ranks * (pool * entries + unary);
  }

  static void
  run(tvm::ffi::TensorView logits,
      int64_t rows_per_request,
      int64_t first_row,
      int64_t slots,
      int64_t unary,
      int64_t width,
      int64_t vocab_start,
      tvm::ffi::TensorView box,
      int64_t mc,
      tvm::ffi::TensorView counters,
      int64_t rank,
      int64_t ranks,
      tvm::ffi::TensorView candidate_ids,
      tvm::ffi::TensorView scores,
      tvm::ffi::TensorView unary_picks) {
    using namespace host;
    auto B = SymbolicSize{"requests"}, K = SymbolicSize{"pool"}, C = SymbolicSize{"corrected"};
    auto U = SymbolicSize{"unary"}, M = SymbolicSize{"max_requests"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({-1, -1}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(logits);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(box);
    TensorMatcher({M}).with_dtype<int64_t>().with_device(device).verify(counters);
    TensorMatcher({B, K}).with_dtype<int64_t>().with_device(device).verify(candidate_ids);
    TensorMatcher({B, C, K}).with_dtype<float>().with_device(device).verify(scores);
    // [B, 0] when no slot is unary (no contiguous strides then).
    TensorMatcher({B, U}).with_strides({-1, -1}).with_dtype<int64_t>().with_device(device).verify(unary_picks);
    RuntimeCheck(unary == 0 || (unary_picks.stride(1) == 1 && unary_picks.stride(0) == unary), "pool_head: unary_picks");
    const int64_t requests = B.unwrap(), pool = K.unwrap();
    RuntimeCheck(U.unwrap() == unary && C.unwrap() == slots - unary && slots - unary >= 1, "pool_head: slots");
    RuntimeCheck(requests <= M.unwrap(), "pool_head: ", requests, " requests > ", M.unwrap());
    RuntimeCheck(ranks >= 2 && ranks <= pool_head::kMaxRanks, "pool_head: one CTA per rank, 2..16 ranks");
    RuntimeCheck(pool >= 1 && pool <= width * ranks, "pool_head: pool ", pool);
    // Ids travel in 24 bits; all ones marks an empty record.
    RuntimeCheck(vocab_start + width < pool_head::kNoId, "pool_head: vocabulary past 24-bit ids");
    RuntimeCheck(logits.size(1) >= width && logits.size(0) >= requests * rows_per_request &&
                     first_row + slots <= rows_per_request, "pool_head: logits rows");
    RuntimeCheck(box.size(0) >= box_words(M.unwrap(), ranks, pool, slots, unary), "pool_head: box too small");
    if (requests == 0) return;

    pool_head::Params p{};
    p.logits = static_cast<const uint16_t*>(logits.data_ptr());
    p.logits_stride = logits.stride(0);
    p.rows_per_request = static_cast<uint32_t>(rows_per_request);
    p.first_row = static_cast<uint32_t>(first_row);
    p.slots = static_cast<uint32_t>(slots);
    p.unary = static_cast<uint32_t>(unary);
    p.width = static_cast<uint32_t>(width);
    p.vocab_start = static_cast<uint32_t>(vocab_start);
    p.pool = static_cast<uint32_t>(pool);
    p.entries = static_cast<uint32_t>((slots - unary + 2) / 2);
    p.max_requests = static_cast<uint32_t>(M.unwrap());
    p.rank = static_cast<uint32_t>(rank);
    p.ranks = static_cast<uint32_t>(ranks);
    p.box = static_cast<uint64_t*>(box.data_ptr());
    p.mc = reinterpret_cast<uint64_t*>(mc);
    p.counters = static_cast<int64_t*>(counters.data_ptr());
    p.candidate_ids = static_cast<int64_t*>(candidate_ids.data_ptr());
    p.scores = static_cast<float*>(scores.data_ptr());
    p.unary_picks = static_cast<int64_t*>(unary_picks.data_ptr());

    const size_t smem = smem_bytes(width, ranks, pool, slots, unary);
    const auto kernel = pool_head::pool_head_kernel;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
    LaunchKernel(dim3(static_cast<uint32_t>(ranks), static_cast<uint32_t>(requests)), pool_head::kThreads,
                 device.unwrap(), smem)
        .enable_cluster(dim3(static_cast<uint32_t>(ranks), 1, 1))(kernel, p);
  }
};

}  // namespace sglang
