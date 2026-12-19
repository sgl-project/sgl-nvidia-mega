// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// DRAFT-6 rung 2e: DFlash output convolution ("conv finish") + residual add + RMSNorm in ONE kernel, PDL-chained.
//
// Replaces, at every DFlashGroupedConv.finish_add_norm on the NVIDIA path (dflash.py: norm(finish(h, coef), residual)):
//   1. sglang.kernels.ops.speculative.dflash.dflash_grouped_conv (Triton, side 1): per channel c of group g = c / 16,
//        y[t, c] = bf16( fma((base0[c] + d[t,0,g]), x[t, c], (base1[c] + d[t,1,g]) * x[t-1, c] (0 at block position 0)) )
//      (fp32; this is the contraction the Triton build emits: d6_lab fexact on adversarial data, M 8..520, is bitwise
//      only for kFma = 2; kFma 0 / 1 differ in 2-17 elements; rounded once at the store)
//   2. sglang's JIT RMSNorm in FUSED_ADD mode on y: res = T(y + res); out = norm(res) * w
// The norm half follows SGLang's JIT RMSNorm (elementwise/rmsnorm.cuh, whose RMSNormTile it uses): same
// tile, vector width, reduction tree, rsqrt and output expression, so with the conv expression matching the Triton
// kernel the result is bitwise stock (Q1; checked by d6_lab.py fexact against dflash_grouped_conv + fused_add_rmsnorm).
// kFma selects the contraction of y = c0 * x0 + c1 * x1 (0: no fma, 1: fma on the tap-1 product, 2: fma on the tap-0
// product = what LLVM's fadd(fmul, fmul) combine emits for the Triton expression), so the lab can match the Triton
// compiler bit for bit.
//
// PDL: the norm weight and both base-kernel rows are loaded before griddepcontrol.wait (parameters); x, the deltas and
// the residual after it. kEarly = griddepcontrol.launch_dependents at kernel entry (dependents load their weights while
// this runs; their own wait still waits for this grid), else at the end (stock placement). The output is written to a
// separate buffer: row t + 1's CTA reads x[t], so x cannot be rewritten in place.
#include "elementwise/rmsnorm.cuh"

namespace sglang {

struct FanParams {
  const void* __restrict__ input;     // x [N, D] (the sublayer output)
  const void* __restrict__ delta;     // [N, 2, G] side-1 deltas (unit group stride)
  const void* __restrict__ base;      // [2, D] side-1 base kernel
  const void* __restrict__ weight;    // [D] norm weight
  void* __restrict__ output;          // [N, D] normalized
  void* __restrict__ residual;        // [N, D] in: residual, out: y + residual
  int64_t input_stride;
  int64_t delta_stride;
  int64_t delta_tap_stride;
  int64_t base_stride;
  int64_t output_stride;
  int64_t residual_stride;
  uint32_t num_tokens;
  uint32_t block_size;
  float eps;
};

template <typename Tile, uint32_t kGroupSize, bool kUsePDL, bool kEarly, int kFma>
__global__ __launch_bounds__(Tile::kNumThreads) void d6_fan_kernel(const FanParams __grid_constant__ params) {
  using namespace device;
  using T = typename Tile::T;
  using T2 = packed_t<T>;
  using vec_t = AlignedVector<T2, Tile::kPacks>;
  constexpr uint32_t kPacks = Tile::kPacks;
  constexpr uint32_t kVecElems = Tile::kVecElems;
  constexpr uint32_t kVecsPerThread = Tile::kVecsPerThread;
  constexpr uint32_t kThreadsPerRow = Tile::kThreadsPerRow;
  constexpr uint32_t kWarpsPerRow = Tile::kWarpsPerRow;
  constexpr float kInvDim = 1.0f / static_cast<float>(Tile::kDim);
  constexpr bool kMixedFMA = std::is_same_v<T, bf16_t> && SGL_ARCH_BLACKWELL_OR_GREATER;
  static_assert(std::is_same_v<T, bf16_t>, "bf16 only");
  static_assert(kGroupSize % kVecElems == 0, "a vector must sit inside one channel group");
  if constexpr (kEarly) {
    PDLTriggerSecondary<kUsePDL>();
  }

  const auto tid = threadIdx.x % kThreadsPerRow;
  const auto row_in_cta = threadIdx.x / kThreadsPerRow;
  const auto warp_in_row = tid / kWarpThreads;
  const auto lane_id = tid % kWarpThreads;
  const auto row = blockIdx.x * Tile::kRowsPerCTA + row_in_cta;
  const bool valid = Tile::kRowsPerCTA == 1 || row < params.num_tokens;

  __shared__ float s_partial[Tile::kRowsPerCTA][kWarpsPerRow];

  vec_t weight[kVecsPerThread], b0[kVecsPerThread], b1[kVecsPerThread];
  const auto base1_ptr = pointer::offset<T>(params.base, params.base_stride);
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    if (Tile::in_bound(i, tid)) {
      weight[i].load(params.weight, i * kThreadsPerRow + tid);
      b0[i].load(params.base, i * kThreadsPerRow + tid);
      b1[i].load(base1_ptr, i * kThreadsPerRow + tid);
    } else {
      weight[i].fill(T2{});
      b0[i].fill(T2{});
      b1[i].fill(T2{});
    }
  }

  PDLWaitPrimary<kUsePDL>();

  const uint32_t pos = valid ? (row % params.block_size) : 0;
  const auto x_ptr = assume_global(pointer::offset<T>(params.input, row * params.input_stride));
  const auto xm_ptr = pointer::offset<T>(params.input, (row - (pos >= 1 ? 1 : 0)) * params.input_stride);
  const auto d_ptr = static_cast<const T*>(params.delta) + row * params.delta_stride;
  vec_t x[kVecsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    if (valid && Tile::in_bound(i, tid)) {
      const uint32_t v = i * kThreadsPerRow + tid;
      const uint32_t g = v * kVecElems / kGroupSize;
      const float d0 = static_cast<float>(d_ptr[g]);
      const float d1 = static_cast<float>(d_ptr[params.delta_tap_stride + g]);
      vec_t x0, x1;
      x0.load(x_ptr, v);
      if (pos >= 1) {
        x1.load(xm_ptr, v);
      } else {
        x1.fill(T2{});  // the Triton kernel's masked load (other = 0.0): the tap still runs on +0
      }
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        const auto a = cast<fp32x2_t>(x0[j]);
        const auto s = cast<fp32x2_t>(x1[j]);
        const auto c0 = cast<fp32x2_t>(b0[i][j]);
        const auto c1 = cast<fp32x2_t>(b1[i][j]);
        const float k0x = __fadd_rn(c0.x, d0), k0y = __fadd_rn(c0.y, d0);
        const float k1x = __fadd_rn(c1.x, d1), k1y = __fadd_rn(c1.y, d1);
        float y0, y1;
        if constexpr (kFma == 1) {
          y0 = __fmaf_rn(k1x, s.x, __fmul_rn(k0x, a.x));
          y1 = __fmaf_rn(k1y, s.y, __fmul_rn(k0y, a.y));
        } else if constexpr (kFma == 2) {
          y0 = __fmaf_rn(k0x, a.x, __fmul_rn(k1x, s.x));
          y1 = __fmaf_rn(k0y, a.y, __fmul_rn(k1y, s.y));
        } else {
          y0 = __fadd_rn(__fmul_rn(k0x, a.x), __fmul_rn(k1x, s.x));
          y1 = __fadd_rn(__fmul_rn(k0y, a.y), __fmul_rn(k1y, s.y));
        }
        x[i][j] = cast<T2>(fp32x2_t{y0, y1});
      }
    } else {
      x[i].fill(T2{});
    }
  }

  // ---- from here: the stock FUSED_ADD RMSNorm body (SGLang elementwise/rmsnorm.cuh), output to `output` ----
  {
    const auto residual_ptr = assume_global(pointer::offset<T>(params.residual, row * params.residual_stride));
    vec_t res[kVecsPerThread];
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerThread; ++i) {
      if (valid && Tile::in_bound(i, tid)) {
        res[i].load(residual_ptr, i * kThreadsPerRow + tid);
      } else {
        res[i].fill(T2{});
      }
    }
#pragma unroll
    for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
      for (uint32_t j = 0; j < kPacks; ++j) {
        x[i][j] = ReductionTrait<ReductionOp::SUM, T2>::reduce(x[i][j], res[i][j]);
      }
      if (valid && Tile::in_bound(i, tid)) {
        x[i].store(residual_ptr, i * kThreadsPerRow + tid);
      }
    }
  }

  float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      if constexpr (kMixedFMA) {
        const auto& e = unpack(x[i][j]);
        acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
        acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
      } else {
        const auto v = cast<fp32x2_t>(x[i][j]);
        acc0 = fmaf(v.x, v.x, acc0);
        acc1 = fmaf(v.y, v.y, acc1);
      }
    }
  }
  constexpr uint32_t kReduceLanes = std::min(kThreadsPerRow, kWarpThreads);
  float sum = warp::reduce_sum<kReduceLanes>(acc0 + acc1);
  if constexpr (kWarpsPerRow > 1) {
    if (lane_id == 0) s_partial[row_in_cta][warp_in_row] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kWarpsPerRow; ++w) {
      sum += s_partial[row_in_cta][w];
    }
  }
  const float r = math::rsqrt(sum * kInvDim + params.eps);
  const float factor = r;
  const auto scaled = [&](uint32_t i, uint32_t j) -> fp32x2_t {
    if constexpr (kMixedFMA) {
      const auto& e = unpack(x[i][j]);
      const auto& g = unpack(weight[i][j]);
      return fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * factor, math::fma_f32_bf16(e[1], g[1], -0.0f) * factor};
    } else {
      const auto v = cast<fp32x2_t>(x[i][j]);
      const auto w = cast<fp32x2_t>(weight[i][j]);
      return fp32x2_t{v.x * w.x * factor, v.y * w.y * factor};
    }
  };
  const auto output_ptr = assume_global(pointer::offset<T>(params.output, row * params.output_stride));
#pragma unroll
  for (uint32_t i = 0; i < kVecsPerThread; ++i) {
    vec_t out;
#pragma unroll
    for (uint32_t j = 0; j < kPacks; ++j) {
      out[j] = cast<T2>(scaled(i, j));
    }
    if (valid && Tile::in_bound(i, tid)) {
      out.store(output_ptr, i * kThreadsPerRow + tid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <
    typename T,
    int64_t kDim,
    uint32_t kGroupSize,
    bool kUsePDL,
    bool kEarly,
    int kFma,
    uint32_t kVecBytes,
    uint32_t kThreadsPerRow,
    uint32_t kRowsPerCTA>
struct FanKernel {
  static_assert(kVecBytes <= device::kMaxVecBytes, "vector width exceeds this arch");
  using Tile = RMSNormTile<T, kDim, kVecBytes, kThreadsPerRow, kRowsPerCTA>;
  static constexpr auto kernel = d6_fan_kernel<Tile, kGroupSize, kUsePDL, kEarly, kFma>;

  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView delta,
      const tvm::ffi::TensorView base,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView output,
      const int64_t block_size,
      const float eps) {
    using namespace host;
    constexpr int64_t D = kDim;
    constexpr int64_t G = kDim / kGroupSize;
    auto N = SymbolicSize{"num_tokens"};
    auto device_sym = SymbolicDevice{};
    device_sym.set_options<kDLGPU>();
    TensorMatcher({N, D}).with_strides({-1, 1}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes)
        .verify(input);
    TensorMatcher({N, D}).with_strides({-1, 1}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes)
        .verify(residual);
    TensorMatcher({N, D}).with_strides({-1, 1}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes)
        .verify(output);
    TensorMatcher({N, 2, G}).with_strides({-1, -1, 1}).with_dtype<T>().with_device(device_sym).verify(delta);
    TensorMatcher({2, D}).with_strides({-1, 1}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes)
        .verify(base);
    TensorMatcher({D}).with_dtype<T>().with_device(device_sym).ensure_alignment(kVecBytes).verify(weight);
    CHECK_HOST(block_size >= 1) << "block_size";

    FanParams params{};
    params.input = input.data_ptr();
    params.delta = delta.data_ptr();
    params.base = base.data_ptr();
    params.weight = weight.data_ptr();
    params.output = output.data_ptr();
    params.residual = residual.data_ptr();
    params.input_stride = input.stride(0);
    params.delta_stride = delta.stride(0);
    params.delta_tap_stride = delta.stride(1);
    params.base_stride = base.stride(0);
    params.output_stride = output.stride(0);
    params.residual_stride = residual.stride(0);
    params.block_size = static_cast<uint32_t>(block_size);
    params.eps = eps;
    const auto num_tokens = static_cast<uint32_t>(N.unwrap());
    if (num_tokens == 0) return;
    params.num_tokens = num_tokens;
    const auto num_blocks = div_ceil(num_tokens, kRowsPerCTA);
    LaunchKernel(num_blocks, Tile::kNumThreads, device_sym.unwrap())  //
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang
