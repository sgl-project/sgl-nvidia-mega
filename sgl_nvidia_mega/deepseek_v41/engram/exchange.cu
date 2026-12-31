// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Derived from muLLM v0.4.1 (NVIDIA Corporation, Apache-2.0): its DeepSeek-V4.1 Engram
// kernels' TP all-gather of the Engram projection's shards (the publish kernel, and the
// mailbox read and epoch advance of the gate-collect kernel). Changes: the world, the shard
// width and the row count are arguments; the collect writes the gathered BF16 rows
// out for SGLang's own gate instead of running a fused gate; every wait has a
// deadline (the plugin's fail-stop); one arena region per Engram layer.
//
// Slot engram_publish: the Engram prefetch's WKV rows reach every rank without a
// collective. Per Engram layer, inside a symmetric-memory buffer on every rank:
//   payload[stage 2][row max_rows][column n]  u32 words (tag << 16) | BF16 bits
//   control[0] epoch, control[1] arrivals     this rank's own words
// A word is valid for epoch e when its high half is the tag 1 + e % 65535 (an empty
// arena is all zero, which no tag matches), so every BF16 bit pattern travels as is.
// Epoch e uses stage e % 2; a rank cannot publish epoch e + 2 before every rank has
// consumed epoch e, since its epoch e + 1 collect waits for all ranks' e + 1 shards.
//
//   dsv41_engram_publish (the Engram side stream, after the rank's WKV columns): stores
//     the rank's columns [rows, n / world] as tagged words into every rank's mailbox
//     (itself included). It only stores; it never waits.
//   dsv41_engram_collect (the main stream, at the layer's gate): reads [rows, n] from
//     this rank's mailbox, waiting until every word carries this call's tag, and writes
//     the BF16 bits out. Its last CTA advances this rank's epoch for the next call.
//
// A kernel that spins on its peers off the main chain can join a cross-rank cycle, so
// the only waiting kernel is the collect, on the main stream, in the same order on
// every rank. Both kernels read the epoch from this rank's control word; the collect
// advances it only after every collect CTA has read every word, which needs every
// publish CTA of this rank to have stored (so to have read the epoch) first, and the
// next publish on the arena is in the next step. A wait past timeout_ns stores to
// address 0 and traps, so a rank whose peer stopped faults instead of hanging.
#include <cuda/std/cstdint>
#include <cuda_bf16.h>

using cuda::std::int32_t;
using cuda::std::int64_t;
using cuda::std::uint32_t;
using cuda::std::uint64_t;
using cuda::std::uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kHidden = 5120;
constexpr int32_t kHc = 4;
constexpr int32_t kKvSlices = kHc + 1;
constexpr int32_t kEngramWidth = kKvSlices * kHidden;
constexpr int32_t kScaleTiles = kHidden / 128;
constexpr int32_t kFusedThreadsC4 = 320;
constexpr int32_t kFusedThreadsC8 = 160;

__device__ __forceinline__ void StoreWords(u64 const base, i64 const word, uint4 const value) {
  asm volatile("st.global.relaxed.sys.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(
                   reinterpret_cast<u32*>(base) + word),
               "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w)
               : "memory");
}

__device__ __forceinline__ uint4 LoadWords(u32 const* const address) {
  uint4 value;
  asm volatile("ld.global.relaxed.sys.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
               : "l"(address)
               : "memory");
  return value;
}

__device__ __forceinline__ u64 GlobalTimer() {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// A missed wait deadline: store to address 0x0, then trap (the plugin's fail-stop).
__device__ __noinline__ void FaultAtNull() {
  asm volatile(
      "{\n\t.reg .u64 a;\n\tmov.u64 a, 0;\n\tst.volatile.global.u32 [a], 0;\n\ttrap;\n\t}" ::: "memory");
}

__device__ __forceinline__ u32 ReadEpoch(u32 const* const control) {
  __shared__ u32 s_epoch;
  if (threadIdx.x == 0U) s_epoch = *reinterpret_cast<u32 const volatile*>(control);
  __syncthreads();
  return s_epoch;
}

__device__ __forceinline__ u32 EpochTag(u32 const epoch) {
  return (1U + epoch % 65535U) << 16;
}

__device__ __forceinline__ bool Tagged(uint4 const w, u32 const tag) {
  return (w.x & 0xFFFF0000U) == tag && (w.y & 0xFFFF0000U) == tag &&
         (w.z & 0xFFFF0000U) == tag && (w.w & 0xFFFF0000U) == tag;
}

__device__ __forceinline__ uint4 PollWords(u32 const* const address, u32 const tag,
                                           i64 const timeout_ns) {
  uint4 w = LoadWords(address);
  if (!Tagged(w, tag)) {
    u64 const start = GlobalTimer();
    u32 spins = 0U;
    do {
      w = LoadWords(address);
      if ((++spins & 1023U) == 0U && GlobalTimer() - start > static_cast<u64>(timeout_ns)) {
        FaultAtNull();
      }
    } while (!Tagged(w, tag));
  }
  return w;
}

__device__ __forceinline__ void GridDependencyWait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void LaunchDependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

__device__ __forceinline__ uint32_t SmemAddr(void const* const p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t ClusterRank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void ClusterArriveRelaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}

__device__ __forceinline__ void ClusterWait() {
  asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t RemoteAddr(void const* const local, uint32_t const rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(SmemAddr(local)), "r"(rank));
  return r;
}

__device__ __forceinline__ void MbarInit(uint64_t* const bar, uint32_t const count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(SmemAddr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void MbarArriveExpectTx(uint64_t* const bar, uint32_t const bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(SmemAddr(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void MbarWaitCluster(uint64_t* const bar, uint32_t const phase) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(SmemAddr(bar)),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void StAsync4(uint32_t const addr, uint4 const v, uint32_t const bar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];"
      ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar)
      : "memory");
}

__device__ __forceinline__ void StAsyncF32(uint32_t const addr, float const v, uint32_t const bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
               ::"r"(addr), "f"(v), "r"(bar)
               : "memory");
}

__device__ __forceinline__ float Bf16BitsToF32(uint32_t const bits16) {
  return __uint_as_float(bits16 << 16);
}

__device__ __forceinline__ uint32_t PackBf16Pair(float const a, float const b) {
  __nv_bfloat162 const p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t const*>(&p);
}

__device__ __forceinline__ uint32_t AbsMax2(uint2 const v) {
  uint32_t a0, a1, m;
  asm("and.b32 %0, %1, 0x7FFF7FFF;" : "=r"(a0) : "r"(v.x));
  asm("and.b32 %0, %1, 0x7FFF7FFF;" : "=r"(a1) : "r"(v.y));
  asm("max.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(a0), "r"(a1));
  return m;
}

__device__ __forceinline__ float HalvesMax(uint32_t const x) {
  float r;
  asm("{\n"
      ".reg .b32 lo, hi;\n"
      ".reg .f32 f0, f1;\n"
      "and.b32 lo, %1, 0xFFFF;\n"
      "shr.b32 hi, %1, 16;\n"
      "shl.b32 lo, lo, 16;\n"
      "shl.b32 hi, hi, 16;\n"
      "mov.b32 f0, lo;\n"
      "mov.b32 f1, hi;\n"
      "max.f32 %0, f0, f1;\n"
      "}\n"
      : "=f"(r)
      : "r"(x));
  return r;
}

__device__ __forceinline__ float MaxF32(float const a, float const b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float MulRn(float const a, float const b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ uint32_t Ue8m0(float const value) {
  uint32_t r;
  asm("{\n"
      ".reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;\n"
      ".reg .u32 bits, exp_biased, mantissa, bump, result;\n"
      "setp.le.f32 p_zero, %1, 0f00000000;\n"
      "mov.b32 bits, %1;\n"
      "shr.b32 exp_biased, bits, 23;\n"
      "and.b32 exp_biased, exp_biased, 255;\n"
      "and.b32 mantissa, bits, 0x7FFFFF;\n"
      "setp.ne.u32 p_has_mant, mantissa, 0;\n"
      "selp.u32 bump, 1, 0, p_has_mant;\n"
      "setp.eq.u32 p_exp_zero, exp_biased, 0;\n"
      "setp.le.u32 p_tiny_sub, mantissa, 0x400000;\n"
      "and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;\n"
      "@p_tiny_sub mov.u32 bump, 0;\n"
      "add.u32 result, exp_biased, bump;\n"
      "setp.gt.u32 p_ovf, result, 254;\n"
      "selp.u32 result, 254, result, p_ovf;\n"
      "selp.u32 %0, 0, result, p_zero;\n"
      "}\n"
      : "=r"(r)
      : "f"(value));
  return r;
}

__device__ __forceinline__ float InvScale(uint32_t const ue8m0) {
  float r;
  asm("{\n"
      ".reg .s32 new_exp;\n"
      ".reg .b32 float_bits;\n"
      ".reg .pred p_zero;\n"
      "setp.eq.u32 p_zero, %1, 0;\n"
      "sub.s32 new_exp, 254, %1;\n"
      "max.s32 new_exp, new_exp, 0;\n"
      "shl.b32 float_bits, new_exp, 23;\n"
      "mov.b32 %0, float_bits;\n"
      "@p_zero mov.b32 %0, 0;\n"
      "}\n"
      : "=f"(r)
      : "r"(ue8m0));
  return r;
}

__device__ __forceinline__ uint32_t Fp8Pair(uint32_t const bf2, float const inv) {
  uint32_t r;
  asm("{\n"
      ".reg .b32 lo, hi;\n"
      ".reg .f32 f0, f1;\n"
      ".reg .b16 fp8_pair;\n"
      "and.b32 lo, %1, 0xFFFF;\n"
      "shr.b32 hi, %1, 16;\n"
      "shl.b32 lo, lo, 16;\n"
      "shl.b32 hi, hi, 16;\n"
      "mov.b32 f0, lo;\n"
      "mov.b32 f1, hi;\n"
      "mul.f32 f0, f0, %2;\n"
      "mul.f32 f1, f1, %2;\n"
      "min.f32 f0, f0, 0f43E00000;\n"
      "max.f32 f0, f0, 0fC3E00000;\n"
      "min.f32 f1, f1, 0f43E00000;\n"
      "max.f32 f1, f1, 0fC3E00000;\n"
      "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;\n"
      "cvt.u32.u16 %0, fp8_pair;\n"
      "}\n"
      : "=r"(r)
      : "r"(bf2), "f"(inv));
  return r;
}

__device__ __forceinline__ float WarpReduceSum(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFU, v, 1));
  return v;
}

__device__ __forceinline__ void LoadBf16AsF32(__nv_bfloat16 const* const ptr, float (&dst)[4]) {
  uint2 const raw = *reinterpret_cast<uint2 const*>(ptr);
  dst[0] = Bf16BitsToF32(raw.x & 0xFFFFU);
  dst[1] = Bf16BitsToF32(raw.x >> 16);
  dst[2] = Bf16BitsToF32(raw.y & 0xFFFFU);
  dst[3] = Bf16BitsToF32(raw.y >> 16);
}

__device__ __forceinline__ void LoadWeightAsF32(void const* const base, int64_t const offset,
                                                bool const is_fp32, float (&dst)[4]) {
  if (is_fp32) {
    float4 const v = *reinterpret_cast<float4 const*>(reinterpret_cast<float const*>(base) + offset);
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
  } else {
    LoadBf16AsF32(reinterpret_cast<__nv_bfloat16 const*>(base) + offset, dst);
  }
}

__device__ __forceinline__ u32 LoadAcquireGpuU32(u32 const* const address) {
  u32 v;
  asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(address) : "memory");
  return v;
}

__device__ __forceinline__ void StoreReleaseGpuU32(u32* const address, u32 const value) {
  asm volatile("st.global.release.gpu.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
}

__device__ __forceinline__ u32 AtomicAddAcqRelGpuU32(u32* const address, u32 const value) {
  u32 old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(address), "r"(value)
               : "memory");
  return old;
}

template <int32_t kCluster, int32_t kWarps>
struct FusedSmem {
  float gates[kHc];
  float inv_rms;
  float warp_sums[12][kWarps];
  float warp_sq[kWarps];
  alignas(16) float cta_gate[12];
  alignas(16) float peer_gate[kCluster][12];
  alignas(16) float peer_rms[kCluster];
  alignas(8) uint64_t bar_gate;
  alignas(8) uint64_t bar_rms;
};

template <int32_t kCluster, int32_t kBlockThreads, bool kEarlyTrigger>
__device__ __forceinline__ void CollectGateCombineNormMxfp8Impl(
    u64 const* const __restrict__ peers, i64 const payload_offset, i64 const control_offset,
    int32_t const rank, int32_t const rows, int32_t const max_rows,
    __nv_bfloat16 const* const __restrict__ x_in, float const* const __restrict__ pre_in,
    void const* const __restrict__ q_weight, void const* const __restrict__ k_weight,
    int32_t const qk_fp32_mask, __nv_bfloat16 const* const __restrict__ norm_weight,
    float const gate_eps, float const clamp_value, float const norm_eps, float const inv_sqrt_d,
    __nv_bfloat16* const __restrict__ o_out, __nv_bfloat16* const __restrict__ y_out,
    uint8_t* const __restrict__ q_out, uint8_t* const __restrict__ s_out, i64 const timeout_ns) {
  constexpr int32_t kColsPerThread = 4;
  static_assert(kCluster * kBlockThreads * kColsPerThread == kHidden);
  constexpr int32_t kWarps = kBlockThreads / 32;
  __shared__ FusedSmem<kCluster, kWarps> smem;

  uint32_t const tid = threadIdx.x;
  uint32_t const warp_id = tid >> 5;
  uint32_t const lane = tid & 31U;
  int32_t const row = static_cast<int32_t>(blockIdx.x) / kCluster;
  uint32_t const c_rank = ClusterRank();
  int32_t const col = static_cast<int32_t>(c_rank) * (kBlockThreads * kColsPerThread) +
                      static_cast<int32_t>(tid) * kColsPerThread;

  u32* const control =
      reinterpret_cast<u32*>(peers[rank] + static_cast<u64>(control_offset));
  u32 const epoch = LoadAcquireGpuU32(control);
  if (tid == 0U) {
    MbarInit(&smem.bar_gate, 1U);
    MbarInit(&smem.bar_rms, 1U);
  }
  __syncthreads();
  ClusterArriveRelaxed();

  // Pre-wait phase: overlap preceding MoEHop tail with padding-scale zeroing,
  // parallel mailbox reads, and static weight loads.
  int32_t const pad_rows = 32 - rows;
  int32_t const pad_total = kScaleTiles * pad_rows;
  int32_t const grid_threads = static_cast<int32_t>(gridDim.x) * kBlockThreads;
  for (int32_t idx = static_cast<int32_t>(blockIdx.x) * kBlockThreads + static_cast<int32_t>(tid);
       idx < pad_total; idx += grid_threads) {
    int32_t const tile = idx / pad_rows;
    int32_t const r32 = rows + (idx % pad_rows);
    *reinterpret_cast<uint4*>(s_out + tile * 512 + r32 * 16) = make_uint4(0U, 0U, 0U, 0U);
  }

  u32 const tag = EpochTag(epoch);
  u32 const* const payload =
      reinterpret_cast<u32 const*>(peers[rank] + static_cast<u64>(payload_offset)) +
      static_cast<i64>(epoch & 1U) * max_rows * kEngramWidth +
      static_cast<i64>(row) * kEngramWidth;

  // Issue all 5 mailbox slice loads and static weight loads in flight together.
  uint4 raw_kv[kKvSlices];
#pragma unroll
  for (int32_t s = 0; s < kKvSlices; ++s) {
    raw_kv[s] = LoadWords(payload + s * kHidden + col);
  }

  bool const q_fp32 = (qk_fp32_mask & 1) != 0;
  bool const k_fp32 = (qk_fp32_mask & 2) != 0;
  float qkw[kHc][4];
#pragma unroll
  for (int32_t hc = 0; hc < kHc; ++hc) {
    float qw[4];
    float kw[4];
    int64_t const w_off = static_cast<int64_t>(hc) * kHidden + col;
    LoadWeightAsF32(q_weight, w_off, q_fp32, qw);
    LoadWeightAsF32(k_weight, w_off, k_fp32, kw);
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      qkw[hc][j] = __fmul_rn(qw[j], kw[j]);
    }
  }
  float w_norm[4];
  LoadBf16AsF32(norm_weight + col, w_norm);

  if (!(Tagged(raw_kv[0], tag) && Tagged(raw_kv[1], tag) && Tagged(raw_kv[2], tag) &&
        Tagged(raw_kv[3], tag) && Tagged(raw_kv[4], tag))) {
#pragma unroll
    for (int32_t s = 0; s < kKvSlices; ++s) {
      if (!Tagged(raw_kv[s], tag)) {
        raw_kv[s] = PollWords(payload + s * kHidden + col, tag, timeout_ns);
      }
    }
  }

  float wkey[kHc][4];
  float local_kk[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t hc = 0; hc < kHc; ++hc) {
    uint4 const w = raw_kv[hc];
    float const kf[4] = {
        Bf16BitsToF32(w.x & 0xFFFFU),
        Bf16BitsToF32(w.y & 0xFFFFU),
        Bf16BitsToF32(w.z & 0xFFFFU),
        Bf16BitsToF32(w.w & 0xFFFFU),
    };
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      local_kk[hc] = __fadd_rn(local_kk[hc], __fmul_rn(kf[j], kf[j]));
      wkey[hc][j] = __fmul_rn(qkw[hc][j], kf[j]);
    }
  }

  uint4 const v_word = raw_kv[kHc];
  float const val_f[4] = {
      Bf16BitsToF32(v_word.x & 0xFFFFU),
      Bf16BitsToF32(v_word.y & 0xFFFFU),
      Bf16BitsToF32(v_word.z & 0xFFFFU),
      Bf16BitsToF32(v_word.w & 0xFFFFU),
  };

  // Wait for preceding MoEHop to finish writing x_in and pre_in, then release wqkv_a.
  GridDependencyWait();
  if constexpr (kEarlyTrigger) {
    LaunchDependents();
  }

  float4 const pre4 = *reinterpret_cast<float4 const*>(pre_in + row * kHc);
  float const pre_vals[kHc] = {pre4.x, pre4.y, pre4.z, pre4.w};

  // Keep x_in packed as BF16 in registers to halve register pressure across barriers.
  uint2 x_raw[kHc];
  float local_xx[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  float local_xwk[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t hc = 0; hc < kHc; ++hc) {
    __nv_bfloat16 const* const xp =
        x_in + (static_cast<int64_t>(row) * kHc + hc) * kHidden + col;
    x_raw[hc] = *reinterpret_cast<uint2 const*>(xp);
    float const xf[4] = {
        Bf16BitsToF32(x_raw[hc].x & 0xFFFFU),
        Bf16BitsToF32(x_raw[hc].x >> 16),
        Bf16BitsToF32(x_raw[hc].y & 0xFFFFU),
        Bf16BitsToF32(x_raw[hc].y >> 16),
    };
#pragma unroll
    for (int32_t j = 0; j < 4; ++j) {
      local_xx[hc] = __fadd_rn(local_xx[hc], __fmul_rn(xf[j], xf[j]));
      local_xwk[hc] = __fadd_rn(local_xwk[hc], __fmul_rn(xf[j], wkey[hc][j]));
    }
  }

#pragma unroll
  for (int32_t hc = 0; hc < kHc; ++hc) {
    float const w_xx = WarpReduceSum(local_xx[hc]);
    float const w_kk = WarpReduceSum(local_kk[hc]);
    float const w_xwk = WarpReduceSum(local_xwk[hc]);
    if (lane == 0U) {
      smem.warp_sums[hc][warp_id] = w_xx;
      smem.warp_sums[kHc + hc][warp_id] = w_kk;
      smem.warp_sums[2 * kHc + hc][warp_id] = w_xwk;
    }
  }
  __syncthreads();
  ClusterWait();

  if (warp_id == 0U) {
    if (lane < 12U) {
      float sum = 0.0f;
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        sum = __fadd_rn(sum, smem.warp_sums[lane][w]);
      }
      smem.cta_gate[lane] = sum;
    }
    if (lane == 0U) {
      MbarArriveExpectTx(&smem.bar_gate, static_cast<uint32_t>(kCluster) * 48U);
    }
    __syncwarp();
    if (lane < static_cast<uint32_t>(kCluster)) {
      uint4 const v0 = *reinterpret_cast<uint4 const*>(&smem.cta_gate[0]);
      uint4 const v1 = *reinterpret_cast<uint4 const*>(&smem.cta_gate[4]);
      uint4 const v2 = *reinterpret_cast<uint4 const*>(&smem.cta_gate[8]);
      uint32_t const dst_bar = RemoteAddr(&smem.bar_gate, lane);
      StAsync4(RemoteAddr(&smem.peer_gate[c_rank][0], lane), v0, dst_bar);
      StAsync4(RemoteAddr(&smem.peer_gate[c_rank][4], lane), v1, dst_bar);
      StAsync4(RemoteAddr(&smem.peer_gate[c_rank][8], lane), v2, dst_bar);
    }
    if (lane == 0U) {
      MbarWaitCluster(&smem.bar_gate, 0U);
    }
    __syncwarp();
    if (lane < static_cast<uint32_t>(kHc)) {
      float sum_xx = 0.0f;
      float sum_kk = 0.0f;
      float sum_xwk = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < kCluster; ++r) {
        sum_xx = __fadd_rn(sum_xx, smem.peer_gate[r][lane]);
        sum_kk = __fadd_rn(sum_kk, smem.peer_gate[r][kHc + lane]);
        sum_xwk = __fadd_rn(sum_xwk, smem.peer_gate[r][2 * kHc + lane]);
      }
      float const rstd = __fmul_rn(
          rsqrtf(__fadd_rn(__fdiv_rn(sum_xx, static_cast<float>(kHidden)), gate_eps)),
          rsqrtf(__fadd_rn(__fdiv_rn(sum_kk, static_cast<float>(kHidden)), gate_eps)));
      float const dot = __fmul_rn(__fmul_rn(sum_xwk, rstd), inv_sqrt_d);
      float const mag = sqrtf(fmaxf(fabsf(dot), clamp_value));
      float const signed_mag = copysignf(mag, dot);
      smem.gates[lane] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-signed_mag)));
    }
  }
  __syncthreads();

  float comb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int32_t hc = 0; hc < kHc; ++hc) {
    float const g = smem.gates[hc];
    float const p = pre_vals[hc];
    float const o0 = __fadd_rn(Bf16BitsToF32(x_raw[hc].x & 0xFFFFU), __fmul_rn(g, val_f[0]));
    float const o1 = __fadd_rn(Bf16BitsToF32(x_raw[hc].x >> 16), __fmul_rn(g, val_f[1]));
    float const o2 = __fadd_rn(Bf16BitsToF32(x_raw[hc].y & 0xFFFFU), __fmul_rn(g, val_f[2]));
    float const o3 = __fadd_rn(Bf16BitsToF32(x_raw[hc].y >> 16), __fmul_rn(g, val_f[3]));
    uint2 const packed = make_uint2(PackBf16Pair(o0, o1), PackBf16Pair(o2, o3));
    *reinterpret_cast<uint2*>(
        o_out + (static_cast<int64_t>(row) * kHc + hc) * kHidden + col) = packed;
    comb[0] = __fadd_rn(comb[0], __fmul_rn(Bf16BitsToF32(packed.x & 0xFFFFU), p));
    comb[1] = __fadd_rn(comb[1], __fmul_rn(Bf16BitsToF32(packed.x >> 16), p));
    comb[2] = __fadd_rn(comb[2], __fmul_rn(Bf16BitsToF32(packed.y & 0xFFFFU), p));
    comb[3] = __fadd_rn(comb[3], __fmul_rn(Bf16BitsToF32(packed.y >> 16), p));
  }

  float comb_f[4];
  float local_sq = 0.0f;
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    comb_f[j] = __bfloat162float(__float2bfloat16(comb[j]));
    local_sq = __fadd_rn(local_sq, __fmul_rn(comb_f[j], comb_f[j]));
  }

  float const w_sq = WarpReduceSum(local_sq);
  if (lane == 0U) {
    smem.warp_sq[warp_id] = w_sq;
  }
  __syncthreads();

  // Every thread in this CTA has consumed all mailbox loads before this barrier;
  // advance the mailbox epoch now while computing RMSNorm + MXFP8 stores.
  if (tid == 0U) {
    u32 const ctas = gridDim.x;
    u32 const previous = AtomicAddAcqRelGpuU32(control + 1, 1U);
    if (previous == ctas - 1U) {
      control[1] = 0U;
      StoreReleaseGpuU32(control, epoch + 1U);
    }
  }

  if (warp_id == 0U) {
    float cta_sq = 0.0f;
    if (lane == 0U) {
#pragma unroll
      for (int32_t w = 0; w < kWarps; ++w) {
        cta_sq = __fadd_rn(cta_sq, smem.warp_sq[w]);
      }
      MbarArriveExpectTx(&smem.bar_rms, static_cast<uint32_t>(kCluster) * 4U);
    }
    cta_sq = __shfl_sync(0xFFFFFFFFU, cta_sq, 0);
    if (lane < static_cast<uint32_t>(kCluster)) {
      StAsyncF32(RemoteAddr(&smem.peer_rms[c_rank], lane), cta_sq,
                 RemoteAddr(&smem.bar_rms, lane));
    }
    if (lane == 0U) {
      MbarWaitCluster(&smem.bar_rms, 0U);
      float total_sq = 0.0f;
#pragma unroll
      for (int32_t r = 0; r < kCluster; ++r) {
        total_sq = __fadd_rn(total_sq, smem.peer_rms[r]);
      }
      smem.inv_rms =
          rsqrtf(__fadd_rn(__fdiv_rn(total_sq, static_cast<float>(kHidden)), norm_eps));
    }
  }
  __syncthreads();

  float const inv_rms = smem.inv_rms;
  float y_f[4];
#pragma unroll
  for (int32_t j = 0; j < 4; ++j) {
    y_f[j] = __fmul_rn(__fmul_rn(comb_f[j], inv_rms), w_norm[j]);
  }

  uint2 const y_u2 = make_uint2(PackBf16Pair(y_f[0], y_f[1]), PackBf16Pair(y_f[2], y_f[3]));
  *reinterpret_cast<uint2*>(y_out + static_cast<int64_t>(row) * kHidden + col) = y_u2;
  float amax = HalvesMax(AbsMax2(y_u2));
  amax = MaxF32(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 1));
  amax = MaxF32(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 2));
  amax = MaxF32(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, 4));
  uint32_t const sf = Ue8m0(MulRn(amax, __uint_as_float(0x3B124925U)));
  float const inv = InvScale(sf);
  uint32_t const p01 = Fp8Pair(y_u2.x, inv) & 0xFFFFU;
  uint32_t const p23 = Fp8Pair(y_u2.y, inv) & 0xFFFFU;
  *reinterpret_cast<uint32_t*>(q_out + static_cast<int64_t>(row) * kHidden + col) =
      p01 | (p23 << 16);
  uint32_t const s0 = __shfl_sync(0xFFFFFFFFU, sf, 0);
  uint32_t const s1 = __shfl_sync(0xFFFFFFFFU, sf, 8);
  uint32_t const s2 = __shfl_sync(0xFFFFFFFFU, sf, 16);
  uint32_t const s3 = __shfl_sync(0xFFFFFFFFU, sf, 24);
  if (lane == 0U) {
    int32_t const tile_idx = col >> 7;
    uint32_t const s4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    *reinterpret_cast<uint4*>(s_out + tile_idx * 512 + row * 16) = make_uint4(s4, 0U, 0U, 0U);
  }
}

}  // namespace

// kv_local [rows, cols] BF16 (contiguous; cols = n / world, a multiple of 4); peers: the
// world ranks' arena bases (device array); payload / control: byte offsets of this
// layer's region inside every arena.
extern "C" __global__ void __launch_bounds__(kThreads)
dsv41_engram_publish(const __nv_bfloat16* __restrict__ kv_local,
                     const u64* __restrict__ peers, i64 payload_offset,
                     i64 control_offset, int rank, int world, int rows, int n,
                     int max_rows) {
  const u32* const control = reinterpret_cast<const u32*>(
      peers[rank] + static_cast<u64>(control_offset));
  const u32 epoch = ReadEpoch(control);
  const u32 tag = EpochTag(epoch);
  const int cols = n / world;
  const i64 stage = static_cast<i64>(epoch & 1U) * max_rows * n;
  const int groups = rows * (cols / 4);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int group = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); group < groups;
       group += stride) {
    const int row = group / (cols / 4);
    const int column = (group % (cols / 4)) * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(
        kv_local + static_cast<i64>(row) * cols + column);
    const uint4 words = make_uint4(tag | (raw.x & 0xFFFFU), tag | (raw.x >> 16),
                                   tag | (raw.y & 0xFFFFU), tag | (raw.y >> 16));
    const i64 word =
        stage + static_cast<i64>(row) * n + static_cast<i64>(rank) * cols + column;
    for (int peer = 0; peer < world; ++peer) {
      StoreWords(peers[peer] + static_cast<u64>(payload_offset), word, words);
    }
  }
}

// out [rows, n] BF16 (contiguous): every rank's columns from this rank's mailbox.
extern "C" __global__ void __launch_bounds__(kThreads)
dsv41_engram_collect(const u64* __restrict__ peers, i64 payload_offset,
                     i64 control_offset, int rank, int rows, int n, int max_rows,
                     __nv_bfloat16* __restrict__ out, i64 timeout_ns) {
  u32* const control =
      reinterpret_cast<u32*>(peers[rank] + static_cast<u64>(control_offset));
  const u32 epoch = ReadEpoch(control);
  const u32 tag = EpochTag(epoch);
  const u32* const payload =
      reinterpret_cast<const u32*>(peers[rank] + static_cast<u64>(payload_offset)) +
      static_cast<i64>(epoch & 1U) * max_rows * n;
  const int groups = rows * (n / 4);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int group = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); group < groups;
       group += stride) {
    const i64 word = static_cast<i64>(group) * 4;
    uint4 w = LoadWords(payload + word);
    if (!Tagged(w, tag)) {
      const u64 start = GlobalTimer();
      u32 spins = 0;
      do {
        w = LoadWords(payload + word);
        if ((++spins & 1023U) == 0 && GlobalTimer() - start > static_cast<u64>(timeout_ns)) {
          FaultAtNull();
        }
      } while (!Tagged(w, tag));
    }
    const uint2 bits = make_uint2((w.x & 0xFFFFU) | (w.y << 16), (w.z & 0xFFFFU) | (w.w << 16));
    *reinterpret_cast<uint2*>(out + word) = bits;
  }
  // Advance the epoch once every CTA has read its words of this stage; the next publish
  // on this arena is in the next step (stream ordered after this grid).
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const u32 ctas = gridDim.x;
    const u32 previous = atomicAdd(control + 1, 1U);
    if (previous == ctas - 1) {
      control[1] = 0U;
      __threadfence();
      atomicExch(control, epoch + 1U);
    }
  }
}

extern "C" __global__ void __launch_bounds__(kFusedThreadsC4)
dsv41_engram_collect_gate_norm_mxfp8_c4(
    u64 const* const __restrict__ peers, i64 const payload_offset, i64 const control_offset,
    int32_t const rank, int32_t const rows, int32_t const max_rows,
    __nv_bfloat16 const* const __restrict__ x_in, float const* const __restrict__ pre_in,
    void const* const __restrict__ q_weight, void const* const __restrict__ k_weight,
    int32_t const qk_fp32_mask, __nv_bfloat16 const* const __restrict__ norm_weight,
    float const gate_eps, float const clamp_value, float const norm_eps, float const inv_sqrt_d,
    __nv_bfloat16* const __restrict__ o_out, __nv_bfloat16* const __restrict__ y_out,
    uint8_t* const __restrict__ q_out, uint8_t* const __restrict__ s_out, i64 const timeout_ns) {
  CollectGateCombineNormMxfp8Impl<4, kFusedThreadsC4, true>(
      peers, payload_offset, control_offset, rank, rows, max_rows, x_in, pre_in, q_weight,
      k_weight, qk_fp32_mask, norm_weight, gate_eps, clamp_value, norm_eps, inv_sqrt_d, o_out,
      y_out, q_out, s_out, timeout_ns);
}

extern "C" __global__ void __launch_bounds__(kFusedThreadsC8)
dsv41_engram_collect_gate_norm_mxfp8_c8(
    u64 const* const __restrict__ peers, i64 const payload_offset, i64 const control_offset,
    int32_t const rank, int32_t const rows, int32_t const max_rows,
    __nv_bfloat16 const* const __restrict__ x_in, float const* const __restrict__ pre_in,
    void const* const __restrict__ q_weight, void const* const __restrict__ k_weight,
    int32_t const qk_fp32_mask, __nv_bfloat16 const* const __restrict__ norm_weight,
    float const gate_eps, float const clamp_value, float const norm_eps, float const inv_sqrt_d,
    __nv_bfloat16* const __restrict__ o_out, __nv_bfloat16* const __restrict__ y_out,
    uint8_t* const __restrict__ q_out, uint8_t* const __restrict__ s_out, i64 const timeout_ns) {
  CollectGateCombineNormMxfp8Impl<8, kFusedThreadsC8, true>(
      peers, payload_offset, control_offset, rank, rows, max_rows, x_in, pre_in, q_weight,
      k_weight, qk_fp32_mask, norm_weight, gate_eps, clamp_value, norm_eps, inv_sqrt_d, o_out,
      y_out, q_out, s_out, timeout_ns);
}
