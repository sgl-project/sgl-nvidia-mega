// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// DRAFT-2 d2bnd: one kernel per DFlash draft layer boundary at TP16 (w16): the all-reduce of the row-parallel bf16
// partial (attention o_proj / MLP down_proj), the output side of the grouped two-tap block convolution
// (DFlashGroupedConv.finish), the residual add and the RMSNorm of the next sublayer (JIT fused_add_rmsnorm).
//
// Exchange: the Lamport two-shot workspace and phase protocol of SGLang's CustomAllReduceV2
//   (``MegakernelBinding.lamport_two_shot_view()``): ws[r] (symmetric, per rank): phase p in {0,1}: RS region [W][CH] then AG region [W][CH]; -0 bf16 sentinel
//   (0x8000 halves = empty); phase = bit 32 of the shared 64-bit epoch counter, read after the PDL wait; every
//   block commits once at the end (block 0 adds 2^32 - (G - 1), the others 1). Every slot this kernel writes is read
//   and reset to empty in the same epoch, so it composes with the all-reduce's own calls on the same workspace.
// Layout: M = 8 R rows (R request blocks of 8 tokens), H = 8192. Rank q owns columns [512 q, 512 q + 512) of every
//   row (64 16-B vectors per row).
//   A. RS push: my partial's vector (row, chunk q, vv) -> rank q, RS slot [me], index row * 64 + vv.
//   B. RS reduce (block-transpose wait, warp s polls source s, the w16 one-source-per-warp rule): fp32 sum in rank
//      order from 0, one bf16 round, -0 -> +0 (bit-identical to the two-shot all-reduce's output), then AG push of the result to
//      every rank (itself included): "cur" index row * 64 + vv and, unless row is the last of its block, "prev" index
//      (M + row + 1) * 64 + vv (the conv's row t - 1 operand for the consumer of row t + 1).
//   C. one row per CTA, the stock rmsnorm decode tile (512 threads, thread i <-> elements [16 i, 16 i + 16), warp s
//      <-> columns of rank s): warp s drains source s (cur and prev), then per element the conv as the stock Triton
//      kernel computes it, y = bf16(fma(base1 + d1, x[t-1], (base0 + d0) * x[t])), the packed bf16 residual add
//      h = bf16(y + res), residual = h, and the norm with the stock kernel's exact reduction (per-thread two fma
//      chains over its 8 packs, warp butterfly, sequential sum of the 16 warp partials, rsqrt) and output product.
// Numerics: AR identical to the served two-shot all-reduce; conv / residual / norm reproduce the stock kernels'
// float operations (lab: bitwise vs dflash_grouped_conv + JIT fused_add_rmsnorm).
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cuda_runtime.h>

#include <cstdint>

namespace sglang {

namespace d2bnd {

constexpr int kW = 16;
constexpr int kH = 8192;
constexpr int kThreads = 32 * kW;              // 512: warp s <-> source s; = the stock decode rmsnorm CTA at H 8192
constexpr int kChunkVecs = kH / kW / 8;        // 64 vectors of 8 bf16 per row per rank
constexpr int kRowVecs = kH / 8;               // 1024
constexpr unsigned kMaxPolls = 1u << 30;

struct Ptrs {
  unsigned long long p[kW];
};

struct Params {
  Ptrs ws;
  long long ch;
  unsigned long long* ctr;
  const uint4* partial;      // [M, H] bf16, this rank's row-parallel partial
  const uint16_t* delta;     // output-side coefficients: (row, tap, group) at delta[row * drs + tap * dts + group]
  long long drs, dts;
  const uint16_t* base;      // [taps, H] bf16 (base_kernel[1]), tap stride bts
  long long bts;
  uint16_t* residual;        // [M, H] bf16, updated in place
  const uint16_t* weight;    // [H] bf16 norm weight
  uint16_t* out;             // [M, H] bf16 normalized rows
  float eps;
  int rank;
  int m;
};

__device__ __noinline__ void poll_bound_exceeded() { __trap(); }

template <bool kUsePDL>
__device__ __forceinline__ void pdl_wait() {
  if constexpr (kUsePDL) asm volatile("griddepcontrol.wait;" ::: "memory");
}
template <bool kUsePDL>
__device__ __forceinline__ void pdl_trigger() {
  if constexpr (kUsePDL) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void st_rlx_v4(void* a, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 ld_rlx_v4(const void* a) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(a)
               : "memory");
  return v;
}
__device__ __forceinline__ void st_v4(void* a, uint4 v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 clear_negzero(uint4 v) {
  unsigned* w = reinterpret_cast<unsigned*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned lo = w[i] & 0xffffu, hi = w[i] >> 16;
    if (lo == 0x8000u) lo = 0;
    if (hi == 0x8000u) hi = 0;
    w[i] = lo | (hi << 16);
  }
  return v;
}
__device__ __forceinline__ bool has_negzero(uint4 v) {
  const unsigned* w = reinterpret_cast<const unsigned*>(&v);
  bool r = false;
#pragma unroll
  for (int i = 0; i < 4; ++i) r |= ((w[i] & 0xffffu) == 0x8000u) | ((w[i] >> 16) == 0x8000u);
  return r;
}
__device__ __forceinline__ void red_add_gpu_u64(unsigned long long* a, unsigned long long v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(a), "l"(v) : "memory");
}
// The two-shot all-reduce's commit: the upper word advances by exactly 1 once every block of the launch has committed
__device__ __forceinline__ void epoch_commit(unsigned long long* c) {
  if (threadIdx.x == 0) red_add_gpu_u64(c, blockIdx.x == 0 ? (1ull << 32) - (gridDim.x - 1) : 1ull);
}
__device__ __forceinline__ float bf_bits(unsigned b16) { return __uint_as_float(b16 << 16); }

template <bool kUsePDL, bool kEarlyTrigger, int kConvMode>
__global__ void __launch_bounds__(kThreads) d2bnd_kernel(const __grid_constant__ Params p) {
  using namespace device;
  using T2 = packed_t<bf16_t>;
  using vec_t = AlignedVector<T2, 8>;  // 32 B: the stock rmsnorm thread tile (kVecBytes 32, 1 vector per thread)
  constexpr float kInvDim = 1.0f / static_cast<float>(kH);
  const int tid = threadIdx.x, q = tid >> 5, lane = tid & 31;

  // static operands (never written by any kernel) before the grid dependency wait
  vec_t w, b0, b1;
  w.load(p.weight, tid);
  b0.load(p.base, tid);
  b1.load(p.base + p.bts, tid);
  pdl_wait<kUsePDL>();
  if constexpr (kEarlyTrigger) pdl_trigger<kUsePDL>();

  const unsigned phase = static_cast<unsigned>(*p.ctr >> 32) & 1u;
  const long long rs_off = static_cast<long long>(phase) * 2 * kW * p.ch;
  const long long ag_off = rs_off + static_cast<long long>(kW) * p.ch;
  unsigned char* mine = reinterpret_cast<unsigned char*>(p.ws.p[p.rank]);
  const int m = p.m;
  const uint4 empty = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);

  // C operands of this CTA's first row (outputs of earlier kernels, complete after the wait): issued before the
  // exchange so their latency is off the critical path after the last all-gather arrival
  vec_t res_first;
  unsigned short d0_first = 0, d1_first = 0;
  if (static_cast<int>(blockIdx.x) < m) {
    res_first.load(p.residual + static_cast<long>(blockIdx.x) * kH, tid);
    d0_first = p.delta[static_cast<long long>(blockIdx.x) * p.drs + tid];
    d1_first = p.delta[static_cast<long long>(blockIdx.x) * p.drs + p.dts + tid];
  }

  // A. reduce-scatter push (the two-shot all-reduce's round-robin thread order)
  {
    const long nvec = static_cast<long>(m) * kRowVecs;
    const long nth = static_cast<long>(gridDim.x) * kThreads;
    const long t0 = (static_cast<long>(blockIdx.x) + static_cast<long>(gridDim.x) * q) * 32 + lane;
    for (long v = t0; v < nvec; v += nth) {
      const int row = static_cast<int>(v >> 10), cv = static_cast<int>(v & 1023), dst = cv >> 6;
      if (dst == p.rank) continue;
      st_rlx_v4(reinterpret_cast<unsigned char*>(p.ws.p[dst]) + rs_off + static_cast<long long>(p.rank) * p.ch +
                    (static_cast<long>(row) * kChunkVecs + (cv & 63)) * 16,
                clear_negzero(p.partial[v]));
    }
  }

  // B. owner reduce of my column chunk: units of 32 vectors, warp s polls source s
  __shared__ uint4 sm[kW][32];
  __shared__ uint4 so[32];
  const int nunit = m * kChunkVecs / 32;
  for (int u = blockIdx.x; u < nunit; u += gridDim.x) {
    const int j = u * 32 + lane;
    const int row = j >> 6, vv = j & 63;
    uint4 x;
    if (q == p.rank) {
      x = clear_negzero(p.partial[static_cast<long>(row) * kRowVecs + p.rank * kChunkVecs + vv]);
    } else {
      unsigned char* s = mine + rs_off + static_cast<long long>(q) * p.ch + static_cast<long>(j) * 16;
      unsigned polls = 0;
      do {
        x = ld_rlx_v4(s);
        if (++polls == kMaxPolls) [[unlikely]] poll_bound_exceeded();
      } while (has_negzero(x));
      st_v4(s, empty);
    }
    sm[q][lane] = x;
    __syncthreads();
    if (q == 0) {
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int s2 = 0; s2 < kW; ++s2) {
        const uint4 xs = sm[s2][lane];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&xs);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += __bfloat162float(b[i]);
      }
      uint4 o;
      __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
      for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(acc[i]);
      so[lane] = clear_negzero(o);
    }
    __syncthreads();
    const uint4 o = so[lane];
    unsigned char* dstp = reinterpret_cast<unsigned char*>(p.ws.p[q]) + ag_off + static_cast<long long>(p.rank) * p.ch;
    st_rlx_v4(dstp + static_cast<long>(j) * 16, o);
    if ((row & 7) != 7) st_rlx_v4(dstp + (static_cast<long>(m + row + 1) * kChunkVecs + vv) * 16, o);
  }

  // C. one row per CTA: drain (warp s <- source s), conv, residual add, RMSNorm
  __shared__ float s_partial[kW];
  for (int row = blockIdx.x; row < m; row += gridDim.x) {
    const int pos = row & 7;
    unsigned char* src = mine + ag_off + static_cast<long long>(q) * p.ch;
    unsigned char* ac = src + (static_cast<long>(row) * kChunkVecs + 2 * lane) * 16;
    unsigned char* ap = src + (static_cast<long>(m + row) * kChunkVecs + 2 * lane) * 16;
    uint4 c0 = ld_rlx_v4(ac), c1 = ld_rlx_v4(ac + 16);
    uint4 p0 = make_uint4(0u, 0u, 0u, 0u), p1 = p0;
    if (pos) {
      p0 = ld_rlx_v4(ap);
      p1 = ld_rlx_v4(ap + 16);
    }
    unsigned polls = 0;
    while (true) {
      bool busy = false;
      if (has_negzero(c0)) { c0 = ld_rlx_v4(ac); busy = true; }
      if (has_negzero(c1)) { c1 = ld_rlx_v4(ac + 16); busy = true; }
      if (pos) {
        if (has_negzero(p0)) { p0 = ld_rlx_v4(ap); busy = true; }
        if (has_negzero(p1)) { p1 = ld_rlx_v4(ap + 16); busy = true; }
      }
      if (!busy) break;
      if (++polls == kMaxPolls) [[unlikely]] poll_bound_exceeded();
    }
    st_v4(ac, empty);
    st_v4(ac + 16, empty);
    if (pos) {
      st_v4(ap, empty);
      st_v4(ap + 16, empty);
    }

    vec_t res;
    float d0, d1;
    if (row == static_cast<int>(blockIdx.x)) {
      res = res_first;
      d0 = bf_bits(d0_first);
      d1 = bf_bits(d1_first);
    } else {
      res.load(p.residual + static_cast<long>(row) * kH, tid);
      d0 = bf_bits(p.delta[static_cast<long long>(row) * p.drs + tid]);
      d1 = bf_bits(p.delta[static_cast<long long>(row) * p.drs + p.dts + tid]);
    }
    // elements e of this thread: x (cur), xp (prev row), base taps; as raw bf16 bits
    unsigned xb[8], pb[8];
    xb[0] = c0.x; xb[1] = c0.y; xb[2] = c0.z; xb[3] = c0.w; xb[4] = c1.x; xb[5] = c1.y; xb[6] = c1.z; xb[7] = c1.w;
    pb[0] = p0.x; pb[1] = p0.y; pb[2] = p0.z; pb[3] = p0.w; pb[4] = p1.x; pb[5] = p1.y; pb[6] = p1.z; pb[7] = p1.w;
    vec_t h;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const unsigned bb0 = *reinterpret_cast<const unsigned*>(&b0[jp]);
      const unsigned bb1 = *reinterpret_cast<const unsigned*>(&b1[jp]);
      unsigned yb = 0;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int sh = 16 * k;
        const float xt = bf_bits((xb[jp] >> sh) & 0xffffu);
        const float xq = bf_bits((pb[jp] >> sh) & 0xffffu);
        const float k0 = __fadd_rn(bf_bits((bb0 >> sh) & 0xffffu), d0);
        const float k1 = __fadd_rn(bf_bits((bb1 >> sh) & 0xffffu), d1);
        float o;
        // the stock Triton expression is out = c0 * x; out = out + c1 * shifted; which product LLVM contracts into the
        // FMA (if any) is pinned against the stock kernel in the lab (lab_bnd.py --conv-mode)
        if constexpr (kConvMode == 0) {
          o = __fmaf_rn(k1, xq, __fmul_rn(k0, xt));
        } else if constexpr (kConvMode == 1) {
          o = __fadd_rn(__fmul_rn(k0, xt), __fmul_rn(k1, xq));
        } else {
          o = __fmaf_rn(k0, xt, __fmul_rn(k1, xq));
        }
        yb |= static_cast<unsigned>(__bfloat16_as_ushort(__float2bfloat16_rn(o))) << sh;
      }
      T2 y = *reinterpret_cast<const T2*>(&yb);
      h[jp] = ReductionTrait<ReductionOp::SUM, T2>::reduce(y, res[jp]);
    }
    h.store(p.residual + static_cast<long>(row) * kH, tid);

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const auto& e = unpack(h[jp]);
      acc0 = math::fma_f32_bf16(e[0], e[0], acc0);
      acc1 = math::fma_f32_bf16(e[1], e[1], acc1);
    }
    float sum = warp::reduce_sum<32>(acc0 + acc1);
    if (lane == 0) s_partial[q] = sum;
    __syncthreads();
    sum = 0.0f;
#pragma unroll
    for (int s2 = 0; s2 < kW; ++s2) sum += s_partial[s2];
    const float r = math::rsqrt(sum * kInvDim + p.eps);
    vec_t ov;
#pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
      const auto& e = unpack(h[jp]);
      const auto& g = unpack(w[jp]);
      ov[jp] = cast<T2>(fp32x2_t{math::fma_f32_bf16(e[0], g[0], -0.0f) * r, math::fma_f32_bf16(e[1], g[1], -0.0f) * r});
    }
    ov.store(p.out + static_cast<long>(row) * kH, tid);
    __syncthreads();  // s_partial reuse by the next row of this CTA
  }

  if constexpr (!kEarlyTrigger) pdl_trigger<kUsePDL>();
  __syncthreads();
  epoch_commit(p.ctr);
}

}  // namespace d2bnd

template <bool kUsePDL, bool kEarlyTrigger, int kConvMode>
struct D2Bnd {
  // ptrs: CPU int64 [16] workspace base pointers (the view's peer_ptrs). All other pointers are raw device addresses.
  static void
  run(tvm::ffi::TensorView ptrs, int64_t ch, int64_t ctr, int64_t partial, int64_t delta, int64_t drs, int64_t dts,
      int64_t base, int64_t bts, int64_t residual, int64_t weight, int64_t out, double eps, int64_t rank, int64_t m,
      int64_t grid, int64_t stream) {
    d2bnd::Params p{};
    const int64_t* pp = static_cast<const int64_t*>(ptrs.data_ptr());
    for (int i = 0; i < d2bnd::kW; ++i) p.ws.p[i] = static_cast<unsigned long long>(pp[i]);
    p.ch = ch;
    p.ctr = reinterpret_cast<unsigned long long*>(ctr);
    p.partial = reinterpret_cast<const uint4*>(partial);
    p.delta = reinterpret_cast<const uint16_t*>(delta);
    p.drs = drs;
    p.dts = dts;
    p.base = reinterpret_cast<const uint16_t*>(base);
    p.bts = bts;
    p.residual = reinterpret_cast<uint16_t*>(residual);
    p.weight = reinterpret_cast<const uint16_t*>(weight);
    p.out = reinterpret_cast<uint16_t*>(out);
    p.eps = static_cast<float>(eps);
    p.rank = static_cast<int>(rank);
    p.m = static_cast<int>(m);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(static_cast<unsigned>(grid));
    cfg.blockDim = dim3(d2bnd::kThreads);
    cfg.stream = reinterpret_cast<cudaStream_t>(stream);
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = kUsePDL ? 1 : 0;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, d2bnd::d2bnd_kernel<kUsePDL, kEarlyTrigger, kConvMode>, p);
    host::RuntimeCheck(e == cudaSuccess, "d2bnd launch failed: ", cudaGetErrorString(e));
  }
  // co-resident CTAs per SM of this kernel (the grid must be fully resident: every CTA polls peers' pushes)
  static int64_t occupancy() {
    int o = 0;
    const cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &o, d2bnd::d2bnd_kernel<kUsePDL, kEarlyTrigger, kConvMode>, d2bnd::kThreads, 0);
    host::RuntimeCheck(e == cudaSuccess, "d2bnd occupancy: ", cudaGetErrorString(e));
    return o;
  }
};

}  // namespace sglang
