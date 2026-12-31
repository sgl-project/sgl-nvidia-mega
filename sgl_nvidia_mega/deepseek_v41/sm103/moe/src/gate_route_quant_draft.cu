// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Router top-k + route record + routed-input MXFP8 quant in one cluster launch
// (slot gate_route_quant) for the DeepSeek-V4.1 DSpark draft (128 experts, top-3);
// grid = cluster = rows (1-8), block = 256.
//
// Warp 0 selects top-3 across all 128 experts in registers (4 experts/lane) and
// builds the route record on CTA 0 in registers via __reduce_or_sync / __match_any_sync
// with zero shared-memory scratch, atomics, or block barriers. Warps 1..7 (224 threads)
// quantize the 640 MXFP8 fragments in 3 passes concurrently with warp 0.

#include "gate_route.cuh"

namespace {

using i32 = int;
using i64 = long long;
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;

__device__ __forceinline__ void SelectRowWarp128K3(
    float const* logits, float const (&b_main)[4], float const (&b_alt)[4], bool const alt, bool const valid_row,
    float const scale, float const eps, float& out_w, i32& out_id, i32 (&row_ids)[3], i32 const lane) {
  float act[4];
  u32 key[4];
#pragma unroll
  for (i32 j = 0; j < 4; ++j) {
    i32 const e = lane + 32 * j;
    act[j] = GateScore(logits[e]);
    key[j] = GateKey(act[j], alt ? b_alt[j] : b_main[j]);
  }
  float sel_w[3];
  i32 sel_i[3];
#pragma unroll
  for (i32 k = 0; k < 3; ++k) {
    u32 const best = max(max(key[0], key[1]), max(key[2], key[3]));
    u32 const top = __reduce_max_sync(0xffffffffU, best);
    u32 mine = 0xffffffffU;
#pragma unroll
    for (i32 j = 0; j < 4; ++j) {
      if (key[j] == top) mine = min(mine, static_cast<u32>(lane + 32 * j));
    }
    i32 const id = static_cast<i32>(__reduce_min_sync(0xffffffffU, mine));
    float chosen_act = 0.0f;
    bool hit = false;
#pragma unroll
    for (i32 j = 0; j < 4; ++j) {
      if (lane + 32 * j == id) {
        chosen_act = act[j];
        key[j] = 0U;
        hit = true;
      }
    }
    u32 const owner = __ballot_sync(0xffffffffU, hit);
    sel_w[k] = __shfl_sync(0xffffffffU, chosen_act, __ffs(owner) - 1);
    sel_i[k] = id;
  }
  float const sum = RoutedSum<3>(sel_w);
#pragma unroll
  for (i32 k = 0; k < 3; ++k) row_ids[k] = valid_row ? sel_i[k] : -1;
  float w = 0.0f;
  i32 id = 0;
  if (lane < 3) {
    w = lane == 0 ? sel_w[0] : (lane == 1 ? sel_w[1] : sel_w[2]);
    id = lane == 0 ? sel_i[0] : (lane == 1 ? sel_i[1] : sel_i[2]);
    w = GateWeight(w, sum, eps, scale);
    if (!valid_row) {
      w = 0.0f;
      id = -1;
    }
  }
  out_w = w;
  out_id = id;
}

__device__ __forceinline__ void RouteBuild128Warp0(
    i32 const* ids, i32* __restrict__ permuted, i32* __restrict__ record,
    i32 const rows, i32 const experts, i32 const expert_offset, i32 const lane) {
  i32 const slots = rows * 3;
  i32 const max_ctas = route::MaxCtas(rows, 3, experts);
  i32 const cta_words = route::CtaWords(max_ctas);
  i32 const limit_offset = 4 + cta_words;
  i32 const token_offset = 4 + 2 * cta_words;
  i32 const record_words = token_offset + route::kTile * max_ctas;
  for (i32 word = lane; word < record_words; word += 32) record[word] = 0;
  bool const deal = expert_offset < 0;
  i32 const group = deal ? -1 - expert_offset : 0;
  i32 const row = lane / 3;
  i32 expert = -1;
  if (lane < slots) {
    expert = ids[lane] - (deal ? 0 : expert_offset);
    if (expert < 0 || expert >= experts) expert = -1;
  }
  u32 w0 = (expert >= 0 && expert < 32) ? (1U << expert) : 0U;
  u32 w1 = (expert >= 32 && expert < 64) ? (1U << (expert - 32)) : 0U;
  u32 w2 = (expert >= 64 && expert < 96) ? (1U << (expert - 64)) : 0U;
  u32 w3 = (expert >= 96) ? (1U << (expert - 96)) : 0U;
  w0 = __reduce_or_sync(0xffffffffU, w0);
  w1 = __reduce_or_sync(0xffffffffU, w1);
  w2 = __reduce_or_sync(0xffffffffU, w2);
  w3 = __reduce_or_sync(0xffffffffU, w3);
  i32 const c0 = __popc(w0);
  i32 const c1 = __popc(w1);
  i32 const c2 = __popc(w2);
  i32 const c3 = __popc(w3);
  i32 total_ctas = c0 + c1 + c2 + c3;
  i32 base_cta = 0;
  if (expert >= 0) {
    if (expert < 32) {
      base_cta = __popc(w0 & ((1U << expert) - 1U));
    } else if (expert < 64) {
      base_cta = c0 + __popc(w1 & ((1U << (expert - 32)) - 1U));
    } else if (expert < 96) {
      base_cta = c0 + c1 + __popc(w2 & ((1U << (expert - 64)) - 1U));
    } else {
      base_cta = c0 + c1 + c2 + __popc(w3 & ((1U << (expert - 96)) - 1U));
    }
  }
  if (deal) {
    if (expert >= 0 && (base_cta & 1) != group) expert = -1;
    base_cta = (base_cta + 1 - group) >> 1;
    total_ctas = (total_ctas + 1 - group) >> 1;
  }
  if (lane == 0) {
    record[0] = total_ctas * route::kTile;
    record[1] = total_ctas;
  }
  if (lane >= slots) return;
  if (expert < 0) {
    permuted[lane] = -1;
    return;
  }
  u32 const same_mask = __match_any_sync(__activemask(), expert);
  i32 const count = __popc(same_mask);
  i32 const rank_in_exp = __popc(same_mask & ((1U << lane) - 1U));
  i32 const base_row = base_cta * route::kTile;
  permuted[lane] = base_row + rank_in_exp;
  record[token_offset + base_row + rank_in_exp] = row;
  if (rank_in_exp == 0) {
    record[4 + base_cta] = expert;
    record[limit_offset + base_cta] = min((base_cta + 1) * route::kTile, base_cta * route::kTile + count);
  }
}

}  // namespace

extern "C" __global__ __launch_bounds__(256) void dsv41_gate_route_quant_e128_k3(
    float const* logits, float const* bias, float const* bias_alt, void const* input_ids, i32 const ids64,
    i64 const alt_token_id, i32 const* num_valid, float* __restrict__ weights, i32* __restrict__ ids,
    float const scale, float const eps, i32* __restrict__ permuted, i32* __restrict__ record, i32 const experts,
    i32 const expert_offset, u16 const* x, u8* __restrict__ x_q, u8* __restrict__ x_s) {
#if GATE_ROUTE_RELEASE == 0
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  DSV41_STAMP(0);
  __shared__ i32 row_ids_of[route::kTile * 3];
  __shared__ __align__(8) u64 received;
  i32 const tid = static_cast<i32>(threadIdx.x);
  i32 const lane = tid & 31;
  i32 const warp = tid >> 5;
  i32 const row = static_cast<i32>(blockIdx.x);
  i32 const rows = static_cast<i32>(gridDim.x);
  u32 const rank = ClusterRank();
  u32 const received_address = SharedAddress(&received);
  if (rank == 0 && tid == 0) {
    u32 const bytes = static_cast<u32>((rows - 1) * 3 * 4);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(received_address) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(received_address), "r"(bytes)
                 : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
#ifndef GATE_ROUTE_BIAS_AFTER_WAIT
  float b_main[4];
  float b_alt[4];
  if (warp == 0) {
#pragma unroll
    for (i32 j = 0; j < 4; ++j) {
      b_main[j] = bias[lane + 32 * j];
      b_alt[j] = bias_alt != nullptr ? bias_alt[lane + 32 * j] : b_main[j];
    }
  }
#endif
  asm volatile("griddepcontrol.wait;" ::: "memory");
#if GATE_ROUTE_RELEASE == 1
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  DSV41_STAMP(1);

  if (warp != 0) {
    constexpr i32 kQuantThreads = 224;
    constexpr i32 kPasses = (route_quant::kFragments + kQuantThreads - 1) / kQuantThreads;
    uint4 xv[kPasses];
#pragma unroll
    for (i32 p = 0; p < kPasses; ++p) {
      i32 const f = p * kQuantThreads + tid - 32;
      if (f < route_quant::kFragments) xv[p] = route_quant::Load(x, row, f);
    }
#pragma unroll
    for (i32 p = 0; p < kPasses; ++p) {
      i32 const f = p * kQuantThreads + tid - 32;
      if (f < route_quant::kFragments) route_quant::Store(xv[p], x_q, x_s, row, f);
    }
    asm volatile("barrier.cluster.wait;" ::: "memory");
    return;
  }

#ifdef GATE_ROUTE_BIAS_AFTER_WAIT
  float b_main[4];
  float b_alt[4];
#pragma unroll
  for (i32 j = 0; j < 4; ++j) {
    b_main[j] = bias[lane + 32 * j];
    b_alt[j] = bias_alt != nullptr ? bias_alt[lane + 32 * j] : b_main[j];
  }
#endif
  i32 const valid = num_valid != nullptr ? *num_valid : rows;
  i64 token = 0;
  if (input_ids != nullptr) {
    token = ids64 ? static_cast<i64 const*>(input_ids)[row]
                  : static_cast<i64>(static_cast<i32 const*>(input_ids)[row]);
  }
  bool const valid_row = row < valid;
  bool const alt = input_ids != nullptr && valid_row && token == alt_token_id;
  float w = 0.0f;
  i32 id = -1;
  i32 row_ids[3];
  SelectRowWarp128K3(logits + row * 128, b_main, b_alt, alt, valid_row, scale, eps, w, id, row_ids, lane);
#if GATE_ROUTE_RELEASE == 3
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  DSV41_STAMP(2);
  if (lane < 3) {
    weights[row * 3 + lane] = w;
    ids[row * 3 + lane] = id;
  }

  if (rank != 0) {
    asm volatile("barrier.cluster.wait;" ::: "memory");
    if (lane < 3) {
      u32 const remote = MapToRank(SharedAddress(&row_ids_of[row * 3 + lane]), 0);
      u32 const remote_received = MapToRank(received_address, 0);
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(remote),
                   "r"(id), "r"(remote_received)
                   : "memory");
    }
    DSV41_STAMP(4);
    return;
  }

  if (lane < 3) row_ids_of[lane] = id;
  asm volatile("barrier.cluster.wait;" ::: "memory");
  if (lane == 0) {
    u32 done = 0;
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
  __syncwarp();
  DSV41_STAMP(3);
  RouteBuild128Warp0(row_ids_of, permuted, record, rows, experts, expert_offset, lane);
  DSV41_STAMP(4);
}
