// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Slot engram_tail: an Engram layer's attention input in one launch at 1-8 rows, in place
// of the exchange's collect (exchange.cu), SGLang's Triton gate (_engram_gate_kernel) and
// the attention boundary's combine + RMSNorm + MXFP8 quant (_hc_combine_norm_mxfp8_kernel),
// bit for bit. Launched as hop B's programmatic dependent:
//
//   before griddepcontrol.wait: the layer's WKV rows from this rank's mailbox (tagged words
//     the Engram stream published long before; the words carry their own epoch tag, so the
//     poll needs no stream order; every load of a thread in flight at once), each stream's
//     key . key, the q * k weights, the norm weights; the last CTA advances the mailbox
//     epoch as the collect does;
//   after it (hop B's streams are written): each stream's x . x and (x * w) . key, the gate,
//     the gated stream (the new residual), then the combine with the carried pre-mix,
//     RMSNorm and MXFP8 (FlashInfer's swizzled 128x4 scales, padding rows zeroed).
//
// Grid (4, rows) in clusters of the 4 CTAs of a row; CTA s gates stream s and then
// writes the s-th quarter (1280 columns) of the row's attention input, as the stock
// combine's part s does. 256 threads. The CTAs share only their gates: each pushes its
// gate into the four CTAs' shared memory between two cluster barriers (the first arrival
// is at the start, so its wait is free), loads all four streams of its row with its own
// and recomputes the other streams' gated columns as their CTAs round them, so no CTA
// reads a peer's memory and none waits for its peers at the end.
//
// Bitwise: every reduction runs in the Triton kernels' order, as Triton 3.9 lowers them for
// sm_107 (the layouts and PTX of SGLang's kernels at these shapes):
//  - the gate (4 warps, sizePerThread 8): thread tau holds columns r * 1024 + tau * 8 + j
//    (r < 8; r >= 5 is masked padding, read as 0), in-thread a balanced tree over the 32
//    element pairs (f32x2, rep-major), then .x + .y, a warp butterfly 16..1, and the four
//    warps as (W0 + W2) + (W1 + W3); unfused FP32 (add.rn / mul.rn), / D as
//    div.approx(1, D) * sum, rsqrt / sqrt approx ftz, exp as ex2.approx(-s * log2 e),
//    1 / (1 + e) as div.full. Warps 0-3 emulate its threads for x . x (and key . key), warps
//    4-7 for (x * w) . key.
//  - the combine (8 warps, sizePerThread 8): thread theta holds columns r * 2048 + theta * 8
//    + j (r < 4); the stream sum is an FMA chain from 0, rounded to BF16; the squares' tree
//    contracts each leaf pair as fma(v0, v0, v1 * v1), then the balanced tree, .x + .y, the
//    butterfly and the eight warps as ((W0 + W4) + (W2 + W6)) + ((W1 + W5) + (W3 + W7));
//    rsqrt(fma(div.approx(1, D), sum, eps)); y = (inv_rms * v) * w; the MXFP8 epilogue's
//    UE8M0 scale and saturating E4M3 conversion.
// The build checks the bits against the stock kernels at every width it serves.
//
// The mailbox (exchange.cu): payload[stage 2][row max_rows][column n] u32 words
// (tag << 16) | BF16 bits, control[0] epoch, control[1] arrivals. A wait past timeout_ns
// stores to address 0 and traps (the plugin's fail-stop).
#include <cuda_bf16.h>

using u16 = unsigned short;
using u32 = unsigned int;
using u64 = unsigned long long;
using i64 = long long;

namespace {

constexpr int kThreads = 256;
constexpr int kHidden = 5120;
constexpr int kHc = 4;
constexpr int kN = (kHc + 1) * kHidden;  // a row's WKV columns: four keys, then the value
// the gate's stock layout: 4 warps, 8 columns a thread, reps of 1024 (5 real of 8)
constexpr int kGateStride = 1024;
constexpr int kGateReps = 8;
constexpr int kGateRealReps = kHidden / kGateStride;
// the combine's stock layout: 8 warps, 8 columns a thread, reps of 2048 (the third half real)
constexpr int kCombStride = 2048;
constexpr int kCombReps = 4;
constexpr int kCombRealReps = (kHidden + kCombStride - 1) / kCombStride;  // 3
constexpr int kGroups = kHidden / 32;      // UE8M0 scales a row
constexpr int kSlice = kHidden / kHc;      // the columns a CTA writes (the stock part)
constexpr int kScaleTileBytes = (kGroups + 3) / 4 * 512;  // one 128-row tile of scales
constexpr float kNegLog2e = -1.44269502162933349609375f;  // 0xBFB8AA3B

static_assert(kGateRealReps * kGateStride == kHidden, "the gate's real reps");
static_assert(kSlice % 256 == 0, "a slice is whole warps of a rep");

// ---- the Triton kernels' PTX operations ----
__device__ __forceinline__ float rsqrt_approx_ftz(float a) {
  float r;
  asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float sqrt_approx_ftz(float a) {
  float r;
  asm volatile("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float ex2_approx(float a) {
  float r;
  asm volatile("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm volatile("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
// 1 / 5120 as Triton spells "/ D" (tt.approx_divf of two constants), operands in registers
__device__ __forceinline__ float inv_hidden() {
  float r;
  asm volatile(
      "{\n\t.reg .b32 a, b;\n\tmov.b32 a, 0f45A00000;\n\tmov.b32 b, 0f3F800000;\n\t"
      "div.approx.f32 %0, b, a;\n\t}"
      : "=f"(r));
  return r;
}

__device__ __forceinline__ float2 add2(float2 a, float2 b) {
  return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

// A balanced pairwise tree over v[0..N) in index order (Triton's in-thread reduction).
template <int N>
__device__ __forceinline__ float tree_sum(float2 (&v)[N]) {
#pragma unroll
  for (int width = N; width > 1; width /= 2) {
#pragma unroll
    for (int k = 0; k < width / 2; ++k) v[k] = add2(v[2 * k], v[2 * k + 1]);
  }
  return __fadd_rn(v[0].x, v[0].y);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2)
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, offset));
  return v;
}

__device__ __forceinline__ float bf16_lo(u32 w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(u32 w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ u32 bf16_bits(float v) {
  return static_cast<u32>(__bfloat16_as_ushort(__float2bfloat16_rn(v)));
}
__device__ __forceinline__ float bf16_round(float v) {
  return __uint_as_float(bf16_bits(v) << 16);
}
__device__ __forceinline__ float word(const uint4& v, int i) {
  const u32 w = i < 4 ? (i < 2 ? v.x : v.y) : (i < 6 ? v.z : v.w);
  return (i & 1) ? bf16_hi(w) : bf16_lo(w);
}

// ---- the mailbox (exchange.cu) ----
__device__ __forceinline__ uint4 load_words(const u32* address) {
  uint4 value;
  asm volatile("ld.global.relaxed.sys.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address)
               : "memory");
  return value;
}
__device__ __forceinline__ u64 global_timer() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __noinline__ void fault_at_null() {
  asm volatile(
      "{\n\t.reg .u64 a;\n\tmov.u64 a, 0;\n\tst.volatile.global.u32 [a], 0;\n\ttrap;\n\t}" ::: "memory");
}
__device__ __forceinline__ u32 epoch_tag(u32 epoch) { return (1U + epoch % 65535U) << 16; }
__device__ __forceinline__ bool tagged(const uint4& w, u32 tag) {
  return (w.x & 0xFFFF0000U) == tag && (w.y & 0xFFFF0000U) == tag &&
         (w.z & 0xFFFF0000U) == tag && (w.w & 0xFFFF0000U) == tag;
}
// re-polls words a first load found untagged (the Engram stream is late)
__device__ __noinline__ uint4 wait_words(const u32* address, u32 tag, i64 timeout_ns) {
  const u64 start = global_timer();
  u32 spins = 0;
  uint4 w;
  do {
    w = load_words(address);
    if ((++spins & 1023U) == 0 && global_timer() - start > static_cast<u64>(timeout_ns)) {
      fault_at_null();
    }
  } while (!tagged(w, tag));
  return w;
}
// eight tagged words -> eight BF16 values, packed two a word
__device__ __forceinline__ uint4 untag(const uint4& a, const uint4& b) {
  return make_uint4((a.x & 0xFFFFU) | (a.y << 16), (a.z & 0xFFFFU) | (a.w << 16),
                    (b.x & 0xFFFFU) | (b.y << 16), (b.z & 0xFFFFU) | (b.w << 16));
}

// ---- the cluster ----
__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ u32 cluster_rank() {
  u32 r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
// stores ``value`` at ``local``'s place in the shared memory of the cluster's CTA ``rank``
__device__ __forceinline__ void store_peer(const void* local, u32 rank, float value) {
  const u32 address = static_cast<u32>(__cvta_generic_to_shared(local));
  u32 remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(address), "r"(rank));
  asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(remote), "f"(value) : "memory");
}

// FlashInfer's swizzled 128x4 scale offset of (row, group), rows < 128
__device__ __forceinline__ int scale_offset(int row, int group) {
  return (row / 128) * kScaleTileBytes + (group / 4) * 512 +
         ((row % 32) * 4 + (row / 32) % 4) * 4 + (group % 4);
}

}  // namespace

// payload: this layer's mailbox payload in this rank's arena (both stages); control: its
// [epoch, arrivals]; streams [rows, 4, 5120] BF16 (hop B's output); weight [4, 5120] FP32
// (q_weight * k_weight); pre [rows, 4] FP32; norm_weight [5120] BF16. Writes gated
// [rows, 4, 5120] BF16, y [rows, 5120] BF16, q [rows, 5120] E4M3 and sf (128 x 160 UE8M0
// scales, swizzled, the padding rows zero). streams and pre are the PDL primary's (read
// after the wait, through the coherent path).
extern "C" __global__ void __launch_bounds__(kThreads, 1)
dsv41_engram_tail(const u32* __restrict__ payload, u32* __restrict__ control, int max_rows,
                  i64 timeout_ns, const __nv_bfloat16* streams,
                  const float* __restrict__ weight, const float* pre,
                  const __nv_bfloat16* __restrict__ norm_weight,
                  __nv_bfloat16* __restrict__ gated, __nv_bfloat16* __restrict__ y_out,
                  unsigned char* __restrict__ q_out, unsigned char* __restrict__ sf_out,
                  float gate_eps, float clamp, float inv_sqrt_d, float norm_eps, int rows,
                  int early_trigger) {
  __shared__ __align__(16) u16 s_key[kHidden];
  __shared__ __align__(16) u16 s_value[kHidden];
  __shared__ float s_gate[3][4];  // key . key, x . x, (x * w) . key: one sum a warp
  __shared__ float s_gates[kHc];  // the row's four gates, each pushed by its CTA
  __shared__ float s_rms[8];
  __shared__ u32 s_epoch;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int stream = static_cast<int>(cluster_rank());
  const int token = blockIdx.y;
  if (early_trigger) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // this CTA runs: its peers may store into its shared memory once they waited for this
  cluster_arrive_relaxed();

  // ---------------- before the wait: the mailbox, key . key, the weights ----------------
  if (tid == 0) s_epoch = *reinterpret_cast<const volatile u32*>(control);
  __syncthreads();
  const u32 epoch = s_epoch;
  const u32 tag = epoch_tag(epoch);
  const u32* row_words =
      payload + static_cast<i64>(epoch & 1U) * max_rows * kN + static_cast<i64>(token) * kN;
  // warps 0-3 (group 0): the stream's key, key . key, then x . x;
  // warps 4-7 (group 1): the shared value and the weights, then (x * w) . key
  const int group = tid >> 7;
  const int tau = tid & 127;
  const u32* source = row_words + (group == 0 ? stream * kHidden : kHc * kHidden);
  u16* landing = group == 0 ? s_key : s_value;
  float w[kGateRealReps][8];
  if (group == 1) {
    const float* ws = weight + static_cast<i64>(stream) * kHidden;
#pragma unroll
    for (int r = 0; r < kGateRealReps; ++r) {
      const int col = r * kGateStride + tau * 8;
      const float4 lo = __ldg(reinterpret_cast<const float4*>(ws + col));
      const float4 hi = __ldg(reinterpret_cast<const float4*>(ws + col + 4));
      w[r][0] = lo.x, w[r][1] = lo.y, w[r][2] = lo.z, w[r][3] = lo.w;
      w[r][4] = hi.x, w[r][5] = hi.y, w[r][6] = hi.z, w[r][7] = hi.w;
    }
  }
  // the attention norm's weights of this CTA's quarter (a slice is under a rep, so a
  // thread has at most one of its columns)
  const int slice_lo = stream * kSlice, slice_hi = slice_lo + kSlice;
  uint4 norm_raw = make_uint4(0U, 0U, 0U, 0U);
#pragma unroll
  for (int r = 0; r < kCombReps; ++r) {
    const int col = r * kCombStride + tid * 8;
    if (col >= slice_lo && col < slice_hi) {
      norm_raw = __ldg(reinterpret_cast<const uint4*>(norm_weight + col));
    }
  }
  // every load of the thread's words in flight at once; only words found untagged (the
  // Engram stream late) are polled again
  uint4 words[2 * kGateRealReps];
#pragma unroll
  for (int r = 0; r < kGateRealReps; ++r) {
    const int col = r * kGateStride + tau * 8;
    words[2 * r] = load_words(source + col);
    words[2 * r + 1] = load_words(source + col + 4);
  }
  uint4 own[kGateRealReps];  // group 0: the key, 8 BF16 a rep
#pragma unroll
  for (int r = 0; r < kGateRealReps; ++r) {
    const int col = r * kGateStride + tau * 8;
    if (!tagged(words[2 * r], tag)) words[2 * r] = wait_words(source + col, tag, timeout_ns);
    if (!tagged(words[2 * r + 1], tag)) {
      words[2 * r + 1] = wait_words(source + col + 4, tag, timeout_ns);
    }
    own[r] = untag(words[2 * r], words[2 * r + 1]);
    *reinterpret_cast<uint4*>(landing + col) = own[r];
  }
  __syncthreads();
  // every word of this CTA is read: the last CTA advances the epoch (as the collect does)
  if (tid == 0) {
    __threadfence();
    const u32 ctas = gridDim.x * gridDim.y;
    const u32 previous = atomicAdd(control + 1, 1U);
    if (previous == ctas - 1) {
      control[1] = 0U;
      __threadfence();
      atomicExch(control, epoch + 1U);
    }
  }
  if (group == 0) {
    float2 leaves[kGateReps * 4];
#pragma unroll
    for (int r = 0; r < kGateReps; ++r) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (r < kGateRealReps) {
          const float k0 = word(own[r], 2 * p), k1 = word(own[r], 2 * p + 1);
          leaves[r * 4 + p] = make_float2(__fmul_rn(k0, k0), __fmul_rn(k1, k1));
        } else {
          leaves[r * 4 + p] = make_float2(0.0f, 0.0f);
        }
      }
    }
    const float kk = warp_sum(tree_sum(leaves));
    if (lane == 0) s_gate[0][warp] = kk;
  } else {
#pragma unroll
    for (int r = 0; r < kGateRealReps; ++r)
      own[r] = *reinterpret_cast<const uint4*>(s_key + r * kGateStride + tau * 8);
  }

  // ---------------- after the wait: the gate ----------------
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const __nv_bfloat16* row_streams = streams + static_cast<i64>(token) * kHc * kHidden;
  const __nv_bfloat16* xs = row_streams + stream * kHidden;
  uint4 x[kGateRealReps];  // this stream, in the gate's layout
#pragma unroll
  for (int r = 0; r < kGateRealReps; ++r)
    x[r] = *reinterpret_cast<const uint4*>(xs + r * kGateStride + tau * 8);
  // every stream of the row in the combine's layout (thread theta: columns r * 2048 +
  // theta * 8), loaded with the gate's: the CTAs share their gates, not gated streams
  const int theta = tid;
  uint4 xc[kCombRealReps][kHc];
#pragma unroll
  for (int r = 0; r < kCombRealReps; ++r) {
    const int col = r * kCombStride + theta * 8;
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
      xc[r][c] = col < kHidden
                     ? *reinterpret_cast<const uint4*>(row_streams + c * kHidden + col)
                     : make_uint4(0U, 0U, 0U, 0U);
    }
  }
  float pre_mix[kHc];
#pragma unroll
  for (int c = 0; c < kHc; ++c) pre_mix[c] = pre[token * kHc + c];
  {
    float2 leaves[kGateReps * 4];
#pragma unroll
    for (int r = 0; r < kGateReps; ++r) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        if (r < kGateRealReps) {
          const float x0 = word(x[r], 2 * p), x1 = word(x[r], 2 * p + 1);
          if (group == 0) {
            leaves[r * 4 + p] = make_float2(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
          } else {
            const float k0 = word(own[r], 2 * p), k1 = word(own[r], 2 * p + 1);
            leaves[r * 4 + p] = make_float2(__fmul_rn(__fmul_rn(w[r][2 * p], x0), k0),
                                            __fmul_rn(__fmul_rn(w[r][2 * p + 1], x1), k1));
          }
        } else {
          leaves[r * 4 + p] = make_float2(0.0f, 0.0f);
        }
      }
    }
    const float sum = warp_sum(tree_sum(leaves));
    if (lane == 0) s_gate[1 + group][warp & 3] = sum;
  }
  __syncthreads();
  float gate;
  {
    const float inv_d = inv_hidden();
    const float kk = __fadd_rn(__fadd_rn(s_gate[0][0], s_gate[0][2]),
                               __fadd_rn(s_gate[0][1], s_gate[0][3]));
    const float xx = __fadd_rn(__fadd_rn(s_gate[1][0], s_gate[1][2]),
                               __fadd_rn(s_gate[1][1], s_gate[1][3]));
    const float dot = __fadd_rn(__fadd_rn(s_gate[2][0], s_gate[2][2]),
                                __fadd_rn(s_gate[2][1], s_gate[2][3]));
    const float rstd = __fmul_rn(rsqrt_approx_ftz(__fadd_rn(__fmul_rn(inv_d, xx), gate_eps)),
                                 rsqrt_approx_ftz(__fadd_rn(__fmul_rn(inv_d, kk), gate_eps)));
    const float d = __fmul_rn(__fmul_rn(rstd, dot), inv_sqrt_d);
    const float s = copysignf(sqrt_approx_ftz(fmaxf(fabsf(d), clamp)), d);
    gate = div_full(1.0f, __fadd_rn(ex2_approx(__fmul_rn(s, kNegLog2e)), 1.0f));
  }
  // every peer runs (the arrival at its start): push this stream's gate to all four CTAs
  cluster_wait();
  if (tid < kHc) store_peer(&s_gates[stream], static_cast<u32>(tid), gate);
  cluster_arrive_release();
  // the gated stream (BF16, x + gate * value unfused) into the new residual: group 0 the
  // low four columns of each of its eights, group 1 the high four
  {
    __nv_bfloat16* out = gated + (static_cast<i64>(token) * kHc + stream) * kHidden;
#pragma unroll
    for (int r = 0; r < kGateRealReps; ++r) {
      const int col = r * kGateStride + tau * 8 + group * 4;
      const uint2 v = *reinterpret_cast<const uint2*>(s_value + col);
      u32 o[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const u32 vw = h ? v.y : v.x;
        const u32 xw = group ? (h ? x[r].w : x[r].z) : (h ? x[r].y : x[r].x);
        o[h] = bf16_bits(__fadd_rn(bf16_lo(xw), __fmul_rn(gate, bf16_lo(vw)))) |
               (bf16_bits(__fadd_rn(bf16_hi(xw), __fmul_rn(gate, bf16_hi(vw)))) << 16);
      }
      *reinterpret_cast<uint2*>(out + col) = make_uint2(o[0], o[1]);
    }
  }
  cluster_wait();  // the row's four gates are here; no CTA touches a peer's memory again

  // ---------------- the combine, RMSNorm and MXFP8 of this CTA's quarter ----------------
  float2 v[kCombReps * 4];
  {
    float gates[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) gates[c] = s_gates[c];
#pragma unroll
    for (int r = 0; r < kCombReps; ++r) {
      const int col = r * kCombStride + theta * 8;
      if (r < kCombRealReps && col < kHidden) {
        const uint4 value = *reinterpret_cast<const uint4*>(s_value + col);
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float v0 = word(value, 2 * p), v1 = word(value, 2 * p + 1);
          float a = 0.0f, b = 0.0f;
#pragma unroll
          for (int c = 0; c < kHc; ++c) {
            // stream c's gated columns, as its CTA rounds them
            const float g0 = bf16_round(__fadd_rn(word(xc[r][c], 2 * p), __fmul_rn(gates[c], v0)));
            const float g1 =
                bf16_round(__fadd_rn(word(xc[r][c], 2 * p + 1), __fmul_rn(gates[c], v1)));
            a = __fmaf_rn(pre_mix[c], g0, a);
            b = __fmaf_rn(pre_mix[c], g1, b);
          }
          v[r * 4 + p] = make_float2(bf16_round(a), bf16_round(b));
        }
      } else {
#pragma unroll
        for (int p = 0; p < 4; ++p) v[r * 4 + p] = make_float2(0.0f, 0.0f);
      }
    }
  }
  float inv_rms;
  {
    float2 leaves[kCombReps * 2];
#pragma unroll
    for (int m = 0; m < kCombReps * 2; ++m) {
      const float2 a = v[2 * m], b = v[2 * m + 1];
      leaves[m] = make_float2(__fmaf_rn(a.x, a.x, __fmul_rn(b.x, b.x)),
                              __fmaf_rn(a.y, a.y, __fmul_rn(b.y, b.y)));
    }
    const float sum = warp_sum(tree_sum(leaves));
    if (lane == 0) s_rms[warp] = sum;
    __syncthreads();
    const float total =
        __fadd_rn(__fadd_rn(__fadd_rn(s_rms[0], s_rms[4]), __fadd_rn(s_rms[2], s_rms[6])),
                  __fadd_rn(__fadd_rn(s_rms[1], s_rms[5]), __fadd_rn(s_rms[3], s_rms[7])));
    inv_rms = rsqrt_approx_ftz(__fmaf_rn(inv_hidden(), total, norm_eps));
  }
#pragma unroll
  for (int r = 0; r < kCombReps; ++r) {
    const int col = r * kCombStride + theta * 8;
    // a slice is whole warps of a rep, so the four lanes of a scale group agree
    if (col >= slice_lo && col < slice_hi) {
      const uint4 wraw = norm_raw;
      float yv[8];
      u32 yw[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = __fmul_rn(__fmul_rn(inv_rms, v[r * 4 + p].x), word(wraw, 2 * p));
        const float b = __fmul_rn(__fmul_rn(inv_rms, v[r * 4 + p].y), word(wraw, 2 * p + 1));
        yw[p] = bf16_bits(a) | (bf16_bits(b) << 16);
        yv[2 * p] = bf16_lo(yw[p]);
        yv[2 * p + 1] = bf16_hi(yw[p]);
      }
      *reinterpret_cast<uint4*>(y_out + static_cast<i64>(token) * kHidden + col) =
          make_uint4(yw[0], yw[1], yw[2], yw[3]);
      float amax = 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(yv[e]));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      // FlashInfer's positive-rounding UE8M0 of amax / 448, subnormals included
      const float normalized = __fmul_rn(amax, 0x1.24924ap-9f);  // fp32(1 / 448), 0x3B124925
      const u32 bits = __float_as_uint(normalized);
      const int exponent = static_cast<int>((bits >> 23) & 255U);
      const u32 mantissa = bits & 0x7FFFFFU;
      const int bump = (mantissa != 0U) && !((exponent == 0) && (mantissa <= 0x400000U));
      const int sf = normalized <= 0.0f ? 0 : min(exponent + bump, 254);
      const float scale = sf == 0 ? 0.0f : __uint_as_float(static_cast<u32>(254 - sf) << 23);
      u32 qw[2] = {0U, 0U};
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = fminf(fmaxf(__fmul_rn(yv[2 * p], scale), -448.0f), 448.0f);
        const float b = fminf(fmaxf(__fmul_rn(yv[2 * p + 1], scale), -448.0f), 448.0f);
        u16 pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(pair) : "f"(b), "f"(a));
        qw[p / 2] |= static_cast<u32>(pair) << (16 * (p % 2));
      }
      *reinterpret_cast<uint2*>(q_out + static_cast<i64>(token) * kHidden + col) =
          make_uint2(qw[0], qw[1]);
      if ((theta & 3) == 0) {
        const int g = col / 32;
        sf_out[scale_offset(token, g)] = static_cast<unsigned char>(sf);
      }
    }
  }
  // the padding rows' scales are zero, as FlashInfer's quantize leaves them: one word
  // (four groups of a row) a store, spread over the grid
  {
    const int padded = (rows + 127) / 128 * 128;
    const int words = (padded - rows) * (kGroups / 4);
    const int threads = static_cast<int>(gridDim.x * gridDim.y) * kThreads;
    for (int i = (token * kHc + stream) * kThreads + tid; i < words; i += threads) {
      const int row = rows + i / (kGroups / 4);
      const int g = (i % (kGroups / 4)) * 4;
      *reinterpret_cast<u32*>(sf_out + scale_offset(row, g)) = 0U;
    }
  }
}
