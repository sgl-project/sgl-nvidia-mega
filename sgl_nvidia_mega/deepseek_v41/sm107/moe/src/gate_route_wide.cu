// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
//
// Router top-k + route record at 9-16 rows in one cluster launch (gate_route_wide.cuh)
// for the DeepSeek-V4.1 target (384 experts, top-6): grid = cluster = 8 CTAs of up to 2 rows,
// four warps a row (256 threads).

#include "gate_route_wide.cuh"

extern "C" __global__ __launch_bounds__(256) void dsv41_gate_route_wide(
    const float* logits, const float* bias, const float* bias_alt, const void* input_ids, int ids64,
    long long alt_token_id, const int* num_valid, float* __restrict__ weights, int* __restrict__ ids,
    float scale, float eps, int* __restrict__ permuted, int* __restrict__ record, int rows, int experts,
    int expert_offset) {
  GateRouteWide<384, 6, 8, 2, 4>(logits, bias, bias_alt, input_ids, ids64, alt_token_id, num_valid, weights, ids,
                                 scale, eps, permuted, record, rows, experts, expert_offset);
}
