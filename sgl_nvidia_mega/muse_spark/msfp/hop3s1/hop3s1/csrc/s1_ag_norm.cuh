// HOP-3 S1 / AG-norm row-kernel variants (JIT, lab + plugin). Derived from SGLang 1119 (6b374a55)
// kernels/jit/csrc/muse_spark/all_gather_norm_residual.cuh, muse_spark_all_gather_norm_residual_row_kernel
// (Apache-2.0). The per-element statements and both reduction trees are the served kernel's, so every
// variant is bitwise the served kVT-thread kernel (Q1). What changes:
//
//  * kVT virtual threads on kNT real threads (kVirt = kVT / kNT). Real thread t runs the served statements of
//    virtual threads t + k * kNT (k < kVirt). Each virtual thread keeps its own sum-of-squares chain; each real
//    warp reduces chain k with the served butterfly into smem[warp + k * kNT / 32] (= that virtual warp's slot);
//    the final butterfly over the kVT / 32 warp sums is the served one. kVT = 1024 is the served db16 p2 width.
//    kNT = 512 with kMinBlocks = 2 is the M153-304 one-row-per-CTA form (AG-norm fix), and the form that fits
//    beside a co-resident post GEMM CTA (S1).
//  * kSkipPush: this rank's slice is already in every rank's Lamport buffer (S1: the post GEMM epilogue
//    multimem-stores it), so the push pass is gone.
//  * kEarly: 0 = served order (PDL wait at entry, then phase / push / trigger).
//            1 = trigger + relaxed phase read at entry, no wait; the CTA waits (griddepcontrol.wait) once, after its
//                first row's gathered vectors all arrived, before it reads `stream` or stores anything.
//            2 = as 1, but `stream` is loaded before the wait (it is produced >= 2 kernels upstream; the post GEMM
//                triggers only after its own griddepcontrol.wait, so that producer has completed).
//            3 = as 2 with no wait at all (lab only: prices the wait).
//    kEarly > 0 needs kSkipPush (the push reads the GEMM output) and a producer that triggers after its own wait.
//  * kWMode: 0 = weights loaded where used; 1 = register prefetch (served p2); 2 = one cp.async.bulk per weight
//    vector into dynamic smem at entry (post_w | pre_w | alpha | beta, 12 * H bytes), freeing the registers.
#include "all_gather_norm_residual.cuh"

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>

namespace sglang {

namespace hop3_s1 {

using muse_ag_norm::kVec;
using muse_ag_norm::Lamport;

// The phase bit without a PDL wait: a gpu-scope relaxed load of the counter's high half.
SGL_DEVICE uint32_t phase_relaxed(const void* counter) {
  uint32_t hi;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(hi) : "l"(static_cast<const uint8_t*>(counter) + 4) : "memory");
  return hi & 1u;
}

// Stale-only Lamport poll of kN gathered vectors of one row, then the slot reset (values as take_gathered).
template <int kN, uint32_t kNLocal>
SGL_DEVICE void poll_take(bf16_t* gathered, uint32_t num_rows, uint32_t row, const int (&cols)[kN], uint4 (&raw)[kN]) {
  bf16_t* src[kN];
  bool pending[kN];
#pragma unroll
  for (int i = 0; i < kN; ++i) {
    const uint32_t c = static_cast<uint32_t>(cols[i]);
    src[i] = gathered + ((c / kNLocal) * num_rows + row) * kNLocal + c % kNLocal;
    pending[i] = true;
  }
  bool any;
  do {
    any = false;
#pragma unroll
    for (int i = 0; i < kN; ++i) {
      if (pending[i]) {
        device::ptx::ld_relaxed_16B(raw[i], src[i], 0);
        pending[i] = Lamport::has_pos_zero(&raw[i]);
        any |= pending[i];
      }
    }
  } while (any);
  device::AlignedVector<uint32_t, 4> zero;
  zero.fill(0);
#pragma unroll
  for (int i = 0; i < kN; ++i)
    zero.store(src[i]);
}

// cta::reduce_sum<kNT * kVirt> on virtual threads: per-virtual-warp butterflies into that warp's slot, one sync,
// then the served butterfly over the kVirt * kNT / 32 slots.
template <int kNT, int kVirt>
SGL_DEVICE float vreduce_sum(const float (&v)[kVirt], float* smem) {
  constexpr int kNWarps = kNT / device::kWarpThreads;
  constexpr int kVWarps = kNWarps * kVirt;
  static_assert(kVWarps <= device::kWarpThreads);
  if constexpr (kVWarps == 1) {
    return device::warp::reduce_sum(v[0]);
  } else {
    const uint32_t lane = threadIdx.x % device::kWarpThreads;
    const uint32_t warp = threadIdx.x / device::kWarpThreads;
#pragma unroll
    for (int k = 0; k < kVirt; ++k) {
      const float s = device::warp::reduce_sum(v[k]);
      if (lane == 0) smem[warp + kNWarps * k] = s;
    }
    __syncthreads();
    return device::warp::reduce_sum(lane < kVWarps ? smem[lane] : 0.0f);
  }
}

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kVT,
    int kNT,
    int kMinBlocks,
    bool kUsePDL,
    bool kSkipPush,
    int kEarly,
    int kWMode,
    bool kPostNormIsInputScale,
    bool kPostWeight,
    bool kGate>
__global__ void __launch_bounds__(kNT, kMinBlocks) s1_row_kernel(const __grid_constant__ muse_ag_norm::Params params) {
  using namespace device;
  using namespace device::norm_residual;

  constexpr int kVirt = kVT / kNT;
  constexpr int kPacks = kHidden / (kVT * kVec);
  constexpr int kVWarps = kVT / kWarpThreads;
  constexpr int kPreSlots = kWMode == 1 ? kPacks : 1;
  constexpr int kItems = kVirt * kPacks;
  constexpr uint32_t kNLocal = static_cast<uint32_t>(kHidden) / kWorld;
  static_assert(kVT % kNT == 0 && kNT % kWarpThreads == 0);
  static_assert(kHidden % (kVT * kVec) == 0);
  static_assert(kNLocal % kVec == 0, "a vector must never cross a rank block");
  static_assert(kSkipPush || kEarly == 0, "the push reads the GEMM output: it needs the PDL wait first");
  static_assert(kEarly == 0 || kUsePDL, "early modes are PDL modes");
  static_assert(kWMode >= 0 && kWMode <= 2);

  using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
  using F32Vec = AlignedVector<fp32x2_t, kFPairs>;

  const auto& norm = params.norm;
  const auto post_weight = static_cast<const bf16_t*>(norm.post_weight);
  const auto pre_weight = static_cast<const bf16_t*>(norm.pre_weight);
  const auto alpha_ptr = static_cast<const fp32_t*>(norm.alpha);
  const auto beta_ptr = static_cast<const fp32_t*>(norm.beta);

  __shared__ float smem[kVWarps == 1 ? 1 : 2 * kVWarps];
  __shared__ alignas(8) uint64_t wbar;
  extern __shared__ __align__(128) uint8_t dsmem[];
  const auto s_post = reinterpret_cast<const bf16_t*>(dsmem);
  const auto s_pre = s_post + kHidden;
  const auto s_alpha = reinterpret_cast<const fp32_t*>(s_pre + kHidden);
  const auto s_beta = s_alpha + kHidden;

  const bool channel_wise = kGate && norm.gate_channel_wise;
  const bool has_pre_weight = norm.has_pre_weight;
  const bool pre_bf16 = norm.pre_norm_bf16;

  if constexpr (kWMode == 2) {
    // Layer constants: safe before any PDL wait (the served kernel reads them early too).
    if (threadIdx.x == 0) {
      ptx::mbar_init(&wbar, 1);
      ptx::fence_barrier_init();
      uint32_t bytes = 0;
      if constexpr (kPostWeight) bytes += kHidden * 2;
      if (has_pre_weight) bytes += kHidden * 2;
      if (channel_wise) bytes += kHidden * 8;
      ptx::mbar_arrive_expect_tx(&wbar, bytes);
      auto d = dsmem;
      if constexpr (kPostWeight) ptx::cp_async_bulk_g2s(d, post_weight, kHidden * 2, &wbar);
      if (has_pre_weight) ptx::cp_async_bulk_g2s(d + kHidden * 2, pre_weight, kHidden * 2, &wbar);
      if (channel_wise) {
        ptx::cp_async_bulk_g2s(d + kHidden * 4, alpha_ptr, kHidden * 4, &wbar);
        ptx::cp_async_bulk_g2s(d + kHidden * 8, beta_ptr, kHidden * 4, &wbar);
      }
    }
    __syncthreads();
  }

  uint32_t phase;
  if constexpr (kEarly == 0) {
    PDLWaitPrimary<kUsePDL>();
    phase = params.counter->load();
  } else {
    phase = phase_relaxed(params.counter);
  }
  const uint32_t half_off = phase * params.half_bytes;
  if constexpr (!kSkipPush) {
    muse_ag_norm::push_local_slice<kNLocal, kNT>(params, half_off);
  }
  PDLTriggerSecondary<kUsePDL>();

  bool waited = kEarly == 0 || kEarly == 3;
  bool weights_ready = kWMode != 2;
  const auto gathered = reinterpret_cast<bf16_t*>(params.ws_local + half_off);
  for (uint32_t row = blockIdx.x; row < params.num_rows; row += gridDim.x) {
    const int64_t base = static_cast<int64_t>(row) * kHidden;
    const auto stream = static_cast<const fp32_t*>(norm.stream) + base;
    const auto out = static_cast<bf16_t*>(norm.output) + base;
    const auto new_stream = static_cast<fp32_t*>(norm.new_stream) + base;

    fp32x2_t vals[kVirt][kPacks][kPairs];
    fp32x2_t post_w[(kPostWeight && kWMode != 2) ? kVirt : 1][kPacks][kPairs];
    F32Vec stream_v[kVirt][kPacks][kFParts];
    F32Vec alpha_pf[kVirt][kPreSlots][kFParts], beta_pf[kVirt][kPreSlots][kFParts];
    BF16Vec pre_w_pf[kVirt][kPreSlots];
    uint4 raw[kItems];
    int cols[kItems];

#pragma unroll
    for (int k = 0; k < kVirt; ++k) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int idx = threadIdx.x + k * kNT + p * kVT;
        cols[k * kPacks + p] = idx * kVec;
        if (kEarly != 1 || waited) {
#pragma unroll
          for (int j = 0; j < kFParts; ++j)
            stream_v[k][p][j].load(stream, idx * kFParts + j);
        }
        if constexpr (kWMode == 1) {
          if (has_pre_weight) pre_w_pf[k][p].load(pre_weight, idx);
          if constexpr (kGate) {
            if (channel_wise) {
#pragma unroll
              for (int j = 0; j < kFParts; ++j) {
                alpha_pf[k][p][j].load(alpha_ptr, idx * kFParts + j);
                beta_pf[k][p][j].load(beta_ptr, idx * kFParts + j);
              }
            }
          }
        }
        if constexpr (kPostWeight && kWMode != 2) {
          BF16Vec weight_v;
          weight_v.load(post_weight, idx);
#pragma unroll
          for (int q = 0; q < kPairs; ++q)
            post_w[k][p][q] = cast<fp32x2_t>(weight_v[q]);
        }
      }
    }

    poll_take<kItems, kNLocal>(gathered, params.num_rows, row, cols, raw);

    if (!waited) {
      PDLWaitPrimary<kUsePDL>();
      waited = true;
      if constexpr (kEarly == 1) {
#pragma unroll
        for (int k = 0; k < kVirt; ++k) {
#pragma unroll
          for (int p = 0; p < kPacks; ++p) {
            const int idx = threadIdx.x + k * kNT + p * kVT;
#pragma unroll
            for (int j = 0; j < kFParts; ++j)
              stream_v[k][p][j].load(stream, idx * kFParts + j);
          }
        }
      }
    }
    if constexpr (kWMode == 2) {
      if (!weights_ready) {
        ptx::mbar_wait_parity(&wbar, 0);
        weights_ready = true;
      }
    }

    float sum_sq[kVirt];
#pragma unroll
    for (int k = 0; k < kVirt; ++k) {
      sum_sq[k] = 0.0f;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int idx = threadIdx.x + k * kNT + p * kVT;
        const auto& branch_v = *reinterpret_cast<const BF16Vec*>(&raw[k * kPacks + p]);
        BF16Vec sw;
        if constexpr (kPostWeight && kWMode == 2) sw = *reinterpret_cast<const BF16Vec*>(s_post + idx * kVec);
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          auto v = cast<fp32x2_t>(branch_v[q]);
          if constexpr (kPostNormIsInputScale && kPostWeight) {
            fp32x2_t w;
            if constexpr (kWMode == 2) {
              w = cast<fp32x2_t>(sw[q]);
            } else {
              w = post_w[k][p][q];
            }
            v = muse_ag_norm::mul_pair(v, w);
            v = round_bf16(v);
          }
          vals[k][p][q] = v;
          sum_sq[k] = fmaf(v.x, v.x, sum_sq[k]);
          sum_sq[k] = fmaf(v.y, v.y, sum_sq[k]);
        }
      }
    }

    const float sum_all = vreduce_sum<kNT, kVirt>(sum_sq, smem);
    const float post_rstd = math::rsqrt(sum_all / kHidden + norm.post_eps);

    fp32x2_t gate_a = {1.0f, 1.0f};
    fp32x2_t gate_b = {1.0f, 1.0f};
    if constexpr (kGate) {
      if (!channel_wise) {
        gate_a.x = gate_a.y = *alpha_ptr;
        gate_b.x = gate_b.y = *beta_ptr;
      }
    }

    float pre_sum_sq[kVirt];
#pragma unroll
    for (int k = 0; k < kVirt; ++k) {
      pre_sum_sq[k] = 0.0f;
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int idx = threadIdx.x + k * kNT + p * kVT;
        F32Vec alpha_v[kFParts], beta_v[kFParts];
        if constexpr (kGate) {
          if (channel_wise) {
#pragma unroll
            for (int j = 0; j < kFParts; ++j) {
              if constexpr (kWMode == 1) {
                alpha_v[j] = alpha_pf[k][p][j];
                beta_v[j] = beta_pf[k][p][j];
              } else if constexpr (kWMode == 2) {
                alpha_v[j] = *reinterpret_cast<const F32Vec*>(s_alpha + (idx * kFParts + j) * kFVec);
                beta_v[j] = *reinterpret_cast<const F32Vec*>(s_beta + (idx * kFParts + j) * kFVec);
              } else {
                alpha_v[j].load(alpha_ptr, idx * kFParts + j);
                beta_v[j].load(beta_ptr, idx * kFParts + j);
              }
            }
          }
        }
        F32Vec new_stream_v[kFParts];
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          const int h = q / kFPairs;
          const int l = q % kFPairs;
          fp32x2_t normed_b = vals[k][p][q];
          normed_b = muse_ag_norm::mul_pair(normed_b, {post_rstd, post_rstd});
          if constexpr (!kPostNormIsInputScale && kPostWeight) {
            fp32x2_t w;
            if constexpr (kWMode == 2) {
              w = cast<fp32x2_t>((*reinterpret_cast<const BF16Vec*>(s_post + idx * kVec))[q]);
            } else {
              w = post_w[k][p][q];
            }
            normed_b = muse_ag_norm::mul_pair(normed_b, w);
          }
          normed_b = round_bf16(normed_b);
          const fp32x2_t s = stream_v[k][p][h][l];
          fp32x2_t new_s;
          if constexpr (kGate) {
            const fp32x2_t ga = channel_wise ? alpha_v[h][l] : gate_a;
            const fp32x2_t gb = channel_wise ? beta_v[h][l] : gate_b;
            new_s.x = ga.x * s.x + gb.x * normed_b.x;
            new_s.y = ga.y * s.y + gb.y * normed_b.y;
          } else {
            new_s.x = s.x + normed_b.x;
            new_s.y = s.y + normed_b.y;
          }
          new_stream_v[h][l] = new_s;
          const fp32x2_t pre_v = pre_bf16 ? round_bf16(new_s) : new_s;
          vals[k][p][q] = pre_v;
          pre_sum_sq[k] = fmaf(pre_v.x, pre_v.x, pre_sum_sq[k]);
          pre_sum_sq[k] = fmaf(pre_v.y, pre_v.y, pre_sum_sq[k]);
        }
#pragma unroll
        for (int j = 0; j < kFParts; ++j)
          new_stream_v[j].store(new_stream, idx * kFParts + j);
      }
    }

    const float pre_all = vreduce_sum<kNT, kVirt>(pre_sum_sq, kVWarps == 1 ? smem : smem + kVWarps);
    const float pre_rstd = math::rsqrt(pre_all / kHidden + norm.pre_eps);

#pragma unroll
    for (int k = 0; k < kVirt; ++k) {
#pragma unroll
      for (int p = 0; p < kPacks; ++p) {
        const int idx = threadIdx.x + k * kNT + p * kVT;
        BF16Vec weight_v;
        if (has_pre_weight) {
          if constexpr (kWMode == 1) {
            weight_v = pre_w_pf[k][p];
          } else if constexpr (kWMode == 2) {
            weight_v = *reinterpret_cast<const BF16Vec*>(s_pre + idx * kVec);
          } else {
            weight_v.load(pre_weight, idx);
          }
        }
        BF16Vec out_v;
#pragma unroll
        for (int q = 0; q < kPairs; ++q) {
          fp32x2_t v = vals[k][p][q];
          v = muse_ag_norm::mul_pair(v, {pre_rstd, pre_rstd});
          if (has_pre_weight) {
            const auto wf = cast<fp32x2_t>(weight_v[q]);
            v = muse_ag_norm::mul_pair(v, wf);
          }
          if (pre_bf16) v = round_bf16(v);
          out_v[q] = cast<bf16x2_t>(v);
        }
        out_v.store(out, idx);
      }
    }
  }

  if constexpr (kWMode == 2) {
    // A CTA with no row still owns an in-flight bulk copy into its smem: drain it before exit.
    if (!weights_ready) ptx::mbar_wait_parity(&wbar, 0);
  }
  if (!waited) PDLWaitPrimary<kUsePDL>();
  __syncthreads();
  if (threadIdx.x == 0) params.counter->commit();
}

}  // namespace hop3_s1

template <
    int64_t kHidden,
    uint32_t kWorld,
    int kVT,
    int kNT,
    int kMinBlocks,
    bool kUsePDL,
    bool kSkipPush,
    int kEarly,
    int kWMode,
    bool kPostNormIsInputScale,
    bool kHasPostWeight,
    bool kHasGate>
struct Hop3S1AgNorm {
  static constexpr int64_t kNLocal = kHidden / kWorld;
  static constexpr uint32_t kDynSmem = kWMode == 2 ? static_cast<uint32_t>(kHidden * 12) : 0u;

  static void
  run(host::distributed::CommunicatorRef ref,
      const tvm::ffi::TensorView local,
      const tvm::ffi::TensorView stream,
      const tvm::ffi::TensorView output,
      const tvm::ffi::TensorView new_stream,
      const tvm::ffi::Optional<tvm::ffi::TensorView> post_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> pre_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> alpha,
      const tvm::ffi::Optional<tvm::ffi::TensorView> beta,
      double post_eps,
      double pre_eps,
      int64_t grid_cap) {
    using namespace host;
    const auto& push = ref.get()->get_push_obj();

    auto M = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"gate_dim"};
    auto device_ = SymbolicDevice{};
    H.set_value(kHidden);
    device_.set_options<kDLGPU>();

    TensorMatcher({M, kNLocal}).with_dtype<bf16_t>().with_device(device_).verify(local);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(stream);
    TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device_).verify(output);
    TensorMatcher({M, H}).with_dtype<fp32_t>().with_device(device_).verify(new_stream);
    if (post_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(post_weight.value());
    }
    if (pre_weight.has_value()) {
      TensorMatcher({H}).with_dtype<bf16_t>().with_device(device_).verify(pre_weight.value());
    }
    const bool gate = alpha.has_value();
    RuntimeCheck(gate == beta.has_value(), "alpha and beta must both be present or both absent");
    RuntimeCheck(post_weight.has_value() == kHasPostWeight, "post_weight presence must match kHasPostWeight");
    RuntimeCheck(gate == kHasGate, "alpha/beta presence must match kHasGate");
    bool gate_channel_wise = false;
    if (gate) {
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(alpha.value());
      TensorMatcher({G}).with_dtype<fp32_t>().with_device(device_).verify(beta.value());
      const auto n = G.unwrap();
      RuntimeCheck(n == 1 || n == kHidden, "alpha/beta must have 1 or hidden_size elements");
      gate_channel_wise = (n == kHidden);
    }

    const auto num_rows = static_cast<uint32_t>(M.unwrap());
    RuntimeCheck(num_rows >= 1, "fused all-gather norm requires M >= 1");
    RuntimeCheck(push.world_size == kWorld, "the kernel is compiled for TP", kWorld);
    RuntimeCheck(push.mc_workspace != nullptr, "requires a multicast-capable push plane");
    RuntimeCheck(
        int64_t(num_rows) * kHidden * 2 <= int64_t(push.slot_bytes), "gathered rows exceed the push slot size");
    const uint32_t cap = grid_cap > 0 ? static_cast<uint32_t>(grid_cap) : push.default_blocks;
    const uint32_t grid = std::min<uint32_t>(num_rows, cap);

    const auto params = muse_ag_norm::Params{
        .ws_local = push.workspaces[push.rank],
        .ws_mc = push.mc_workspace,
        .counter = push.counter,
        .half_bytes = static_cast<uint32_t>(push.slot_bytes * push.world_size),
        .rank = push.rank,
        .num_rows = num_rows,
        .local = static_cast<const bf16_t*>(local.data_ptr()),
        .norm =
            NormResidualParams{
                .branch = nullptr,
                .stream = stream.data_ptr(),
                .output = output.data_ptr(),
                .new_stream = new_stream.data_ptr(),
                .router_out = nullptr,
                .post_weight = post_weight.has_value() ? post_weight.value().data_ptr() : nullptr,
                .pre_weight = pre_weight.has_value() ? pre_weight.value().data_ptr() : nullptr,
                .alpha = gate ? alpha.value().data_ptr() : nullptr,
                .beta = gate ? beta.value().data_ptr() : nullptr,
                .post_eps = static_cast<float>(post_eps),
                .pre_eps = static_cast<float>(pre_eps),
                .num_rows = static_cast<int>(num_rows),
                .gate_channel_wise = gate_channel_wise,
                .has_pre_weight = pre_weight.has_value(),
                .pre_norm_bf16 = false,
            },
    };
    constexpr auto kernel = hop3_s1::s1_row_kernel<
        kHidden,
        kWorld,
        kVT,
        kNT,
        kMinBlocks,
        kUsePDL,
        kSkipPush,
        kEarly,
        kWMode,
        kPostNormIsInputScale,
        kHasPostWeight,
        kHasGate>;
    if constexpr (kDynSmem > 0) {
      [[maybe_unused]] static const bool smem_configured = [] {
        RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmem));
        return true;
      }();
    }
    LaunchKernel(grid, kNT, device_.unwrap(), kDynSmem).config({.use_pdl = kUsePDL})(kernel, params);
  }
};

}  // namespace sglang
