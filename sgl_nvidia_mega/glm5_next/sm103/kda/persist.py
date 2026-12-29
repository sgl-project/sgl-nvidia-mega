# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Persistent KDA half-layer kernel for the GLM-5.3-Flash ReplaySSM verify at batch 1 (opt-in).

One launch replaces the served verify chain of a KDA layer
    fused_qkvbfg_a_proj GEMM -> KdaClusterSplit (with the folded gate projection: f_b, conv, recurrence, rings, g_b, gated norm) -> o_proj GEMM
for B_req = 1 and T = draft tokens in {5, 6}, local heads 16 (TP4) or 32 (TP2):

    y[T, 4096] = o_proj( gated_norm( KDA_verify( conv( qkvbfg(x) ) ) ) )

with the same side effects as the served kernel: the ReplaySSM rings (raw k, raw v after conv+SiLU in BF16,
log-decay gate and sigmoid beta in FP32) at the request's ring row and the per-token conv windows at the
scratch row; the committed SSM state and conv state are only read.

Grid = #SM CTAs (1 per SM, all co-resident; 320 threads), fine-grained flags only (no grid barrier):
  stream CTAs [0, NS): one TMA ring of 16 x 1024 BF16 sub-items carries this CTA's qkvbfg tiles (full K) and then
      its o_proj m-tiles, so the o_proj weights land in SMEM while the core runs. The first STAGES sub-items are
      loaded before griddepcontrol.wait. Tile epilogue: BF16 round of the GEMM output (as the separate GEMM's
      BF16 output), causal conv(4) + SiLU (q, k, v), sigmoid (beta), raw f_a / g_a; ring + conv-window writes;
      Lamport-tagged FP32 P rows [o0 o1 o2 tag][o3 o4 o5 tag] (the NaN tag carries the generation).
  core CTAs [NS, NS + NCORE): NH / NCORE heads each. f_b and g_b on tensor cores (BF16 round of the projection
      as F.linear's output), the safe gate decay = exp(lb * sigmoid(exp(A_log) * (f + dt_bias))), L2 norm of
      q, k, then the chunked closed form of the T-token gated delta rule; gated RMSNorm; On in BF16.
      o_proj starts when every head is done.

Numerics: BF16 weights/activations, FP32 accumulation and FP32 state, every reduction in a fixed order
(deterministic); the same formulas and BF16 rounding points as the separate-kernel path, so outputs differ
from it only by accumulation order (GEMM split, the chunked form of the recurrence).
"""

from __future__ import annotations

import ctypes
import functools
import logging
import os
from typing import Optional

import torch

# What this module reads from SGLang, checked by test/unit/test_contract.py.
SGLANG_READS = {
    "srt/runtime_context.py": (
        "get_context",
        "get_spec",
        "is_config_namespace_published",
    ),
    "srt/arg_groups/fields/spec.py": ("speculative_num_draft_tokens",),
}

logger = logging.getLogger(__name__)

KDA_PERSIST_ENV = "SGLANG_NVIDIA_MEGA_KDA_PERSIST"
# Opt-in bit-exact build options, appended in this order to the per-head default build (see check_build_options):
#   BATCHED_K_POLL          PB: batched tagged polls, static AB indexing, S_AB barrier
#   GATE_OFF_CRITICAL_PATH  GOFF: the output gate on warps 8-9, off the recurrence's critical path
#   ACQUIRE_EXIT_TICKET     EXITF2: generation bump at entry by the last-ticket CTA, acquire load + relaxed ticket RMW
KDA_PERSIST_BUILD_OPTION_ENVS = (
    ("SGLANG_NVIDIA_MEGA_KDA_PERSIST_BATCHED_K_POLL", "PB"),
    ("SGLANG_NVIDIA_MEGA_KDA_PERSIST_GATE_OFF_CRITICAL_PATH", "GOFF"),
    ("SGLANG_NVIDIA_MEGA_KDA_PERSIST_ACQUIRE_EXIT_TICKET", "EXITF2"),
)

DK, DV, HID = 128, 128, 4096
KC = 1024
NKC = HID // KC
THREADS = 320
SUPPORTED_HEADS = (8, 16, 32)
SUPPORTED_TOKENS = (5, 6)

SOURCE = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned short u16;
#ifndef NH
#define NH 16
#endif
#if defined(EXITF2) && !defined(EXITF)
#define EXITF
#endif
#ifndef TT
#define TT 6
#endif
#ifdef PAIR
#define NCORE (2 * NH)      /* PAIR: a 2-CTA cluster per head (V rows, AB entries and norm tokens split) */
#elif defined(C32)
#define NCORE 32
#elif NH == 8
#define NCORE 8            /* TP8, one head per core CTA */
#else
#define NCORE 16
#endif
#ifdef PAIR
#define HPC 1
#define HDONE (2 * NH)      /* heads-done units per launch (each pair CTA adds 1) */
#define CORE_H0(b) (((b) - NS) >> 1)
#else
#define HPC (NH / NCORE)
#define HDONE NH
#define CORE_H0(b) (((b) - NS) * HPC)
#endif
#define HID 4096
#define DV 128
#define DK 128
#define DD (NH * 128)
#define NQKV (3 * DD + NH + 256)
#define KC 1024
#define NKC (HID / KC)
#define NKO (DD / KC)
#if NQKV % 16
/* NH = 8 (TP8): NQKV = 3336 is not a multiple of 16: the last tile is half rows past the weight (clamped loads,
   no epilogue); beta / f_a / g_a share tiles (the epilogue is per row). */
#define NTILE ((NQKV + 15) / 16)
#define ROW_OK(r) ((r) < NQKV)
#define SRC_ROW(r) ((r) < NQKV ? (r) : NQKV - 1)
#else
#define NTILE (NQKV / 16)
#define ROW_OK(r) true
#define SRC_ROW(r) (r)
#endif
#define ROWB (KC * 2 + 16)
#define STB (16 * ROWB)
#ifndef STAGES
#define STAGES 4
#endif
#define ROW_BETA (3 * DD)
#define ROW_FA (3 * DD + NH)
#define ROW_GA (3 * DD + NH + 128)
#define MT (HID / 16)
#define WRS 136
#define XRS (HID + 8)
#define NAB (TT * TT)        /* TT(TT-1)/2 A_ts (s<t) + TT(TT+1)/2 B_ts (s<=t) */
#define NABH ((NAB + 1) / 2)

static __device__ __forceinline__ u32 smem_u32(const void* p) {
  u64 a; asm("cvta.to.shared.u64 %0, %1;" : "=l"(a) : "l"((u64)p)); return (u32)a;
}
static __device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
static __device__ __forceinline__ void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ void st_release(int* p, int v) {
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ void spin_ge(const int* p, int target) {
  while (ld_acquire(p) < target) { __nanosleep(32); }
}
// Tear fix: ptxas narrows a v4 tagged load to scalar loads when lanes are dead (e.g. T=5 drops .x/.z),
// so the tag no longer guards the data. Fold every lane into the tag test through a runtime zero ptxas cannot
// fold (dynamic smem < 2 GB), which keeps the load one 16-B LDG.128; values are unchanged.
static __device__ __forceinline__ u32 rt_zero() { u32 v; asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(v)); return v >> 31; }
static __device__ __forceinline__ u32 tagw(const float4 v, u32 z0) {
  return __float_as_uint(v.w) ^ ((__float_as_uint(v.x) | __float_as_uint(v.y) | __float_as_uint(v.z)) & z0);
}
static __device__ __forceinline__ float4 ld_tag4(const float* p, u32 tag) {
  float4 v; const u32 z0 = rt_zero();
  do { asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory"); }
  while (tagw(v, z0) != tag);
  return v;
}
static __device__ __forceinline__ float ld_tag1(const float* p, int t, u32 tag) {
  const float4 a = ld_tag4(p + (t >= 3 ? 4 : 0), tag); const int c = t % 3; return c == 0 ? a.x : (c == 1 ? a.y : a.z);
}
#define PTAG (0x7fc00000u | ((u32)(gen + 1) & 0x3fffffu))
#define LDP2(A, B, p) do { const float4 _a = ld_tag4((p), PTAG), _b = ld_tag4((p) + 4, PTAG); \
    A = make_float4(_a.x, _a.y, _a.z, _b.x); B = make_float4(_b.y, _b.z, 0.f, 0.f); } while (0)
#define LDP1(p, t) ld_tag1((p), (t), PTAG)
static __device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float(((u32)h) << 16); }
static __device__ __forceinline__ u16 f2bf(float f) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
static __device__ __forceinline__ float bfr(float f) { return bf2f(f2bf(f)); }
static __device__ __forceinline__ u32 pack2(float lo, float hi) { return (u32)f2bf(lo) | ((u32)f2bf(hi) << 16); }
// sigmoid as the served kernel (fast exp, refined reciprocal, div.rn fallback for extreme denominators)
static __device__ __forceinline__ float sigm(float x) {
  const float den = 1.f + __expf(-x);
  float r;
  asm("{ .reg .f32 rr,er,ne; .reg .b32 bits; .reg .pred regular;\n"
      "mov.b32 bits,%1; add.u32 bits,bits,0x01800000; and.b32 bits,bits,0x7f800000;\n"
      "setp.gt.u32 regular,bits,0x01ffffff; rcp.approx.ftz.f32 rr,%1;\n"
      "fma.rn.f32 er,%1,rr,0fbf800000; neg.f32 ne,er; fma.rn.f32 %0,rr,ne,rr;\n"
      "@!regular div.rn.f32 %0,0f3f800000,%1; }" : "=f"(r) : "f"(den));
  return r;
}
static __device__ __forceinline__ float rsqrt_fast(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
static __device__ __forceinline__ void wait_parity(u32 bar, u32 par) {
  u32 done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(par) : "memory");
}
#define MMA(c, a0, a1, a2, a3, b0, b1) \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" \
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1))
#define LDM4(a0, a1, a2, a3, addr) \
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr))
#define SYNC() asm volatile("bar.sync 1, 256;" ::: "memory")
static __device__ __forceinline__ void ffma2(float& d0, float& d1, float a0, float a1, float b0, float b1) {
  asm("{ .reg .b64 ra, rb, rd; mov.b64 ra, {%2, %3}; mov.b64 rb, {%4, %5}; mov.b64 rd, {%0, %1}; fma.rn.f32x2 rd, ra, rb, rd; mov.b64 {%0, %1}, rd; }"
      : "+f"(d0), "+f"(d1) : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
}
// ---- PB / GOFF / LON / PAIR helpers ----
static __device__ __forceinline__ float4 ldr4(const float* p) {
  float4 v;
  asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
static __device__ __forceinline__ u32 ldr_u32(const u32* p) {
  u32 v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
// PB: K tagged float4 rows polled together (all loads in flight at once, then only the stale ones re-read)
template <int K>
static __device__ __forceinline__ void poll4(float4 (&v)[K], const float* const (&p)[K], u32 tag) {
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = ldr4(p[k]);
  const u32 z0 = rt_zero();
  for (;;) {
    bool ok = true;
#pragma unroll
    for (int k = 0; k < K; ++k) ok = ok && (tagw(v[k], z0) == tag);
    if (ok) return;
#pragma unroll
    for (int k = 0; k < K; ++k) if (tagw(v[k], z0) != tag) v[k] = ldr4(p[k]);
  }
}
static __device__ __forceinline__ float comp3(const float4 v, int c) { return c == 0 ? v.x : (c == 1 ? v.y : v.z); }
// LON: BF16 sentinel of an On slot not written yet this generation (cvt.rn never yields 0xFFFF)
#define ON_SENT 0xFFFFu
static __device__ __forceinline__ bool on_ok(u32 v) { return (v & 0xFFFFu) != ON_SENT && (v >> 16) != ON_SENT; }
#ifdef PAIR
static __device__ __forceinline__ u32 cl_rank() { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
static __device__ __forceinline__ u32 mapa_u32(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
static __device__ __forceinline__ void st_async_f32(u32 raddr, float v, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(raddr), "r"(__float_as_uint(v)), "r"(rbar) : "memory");
}
static __device__ __forceinline__ void wait_cl(u32 bar) {
  u32 done = 0;
  while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(bar), "r"(0u) : "memory");
}
/* permuted chunked-form operand layout: channel e = 4*e4 + c4 -> ((e4*2 + (c4&1))*6 + t)*2 + (c4>>1), so the thread
   owning the even (x,z) or odd (y,w) accumulator chain of float4 group e4 reads [t, t+1] x [lo, hi] in one LDS.128 */
#define PIDX(e, t) (((((e) >> 2) * 2 + ((e) & 1)) * 6 + (t)) * 2 + (((e) >> 1) & 1))
#endif


// order index -> 16-row tile id: f_a, g_a, then k,q per head, then beta, then v chunk-major
#define T_FA (ROW_FA / 16)
#define T_GA (ROW_GA / 16)
#define T_BETA (ROW_BETA / 16)
#define NBT (NH / 16)
static __device__ __forceinline__ int tile_of(int o) {
#if NH % 16
  /* NH = 8: beta + f_a + g_a rows [3*DD, NQKV) first (they share tiles), then k,q per head, then v chunk-major */
  if (o < NTILE - T_BETA) return T_BETA + o;
  o -= NTILE - T_BETA;
  if (o < NH * 16) { int h = o >> 4, r = o & 15; return r < 8 ? (DD / 16) + h * 8 + r : h * 8 + (r - 8); }
  o -= NH * 16;
  { int c = o / NH, h = o % NH; return (2 * DD) / 16 + h * 8 + c; }
#endif
  if (o < 8) return T_FA + o;
  o -= 8;
  if (o < 8) return T_GA + o;
  o -= 8;
  if (o < NH * 16) { int h = o >> 4, r = o & 15; return r < 8 ? (DD / 16) + h * 8 + r : h * 8 + (r - 8); }
  o -= NH * 16;
  if (o < NBT) return T_BETA + o;
  o -= NBT;
  { int c = o / NH, h = o % NH; return (2 * DD) / 16 + h * 8 + c; }
}

struct Args {
  const u16* W;        // [NQKV, HID] bf16 fused qkvbfg weight
  const u16* X;        // [TT, HID] bf16
  const u16* Wfb;      // [DD, 128] bf16
  const u16* Wgb;      // [DD, 128] bf16
  const float* convw;  // [3*DD, 4] fp32
  const u16* cst;      // conv state (channel-first view [S, 3*DD, 3]) bf16
  i64 cs_slot, cs_ch, cs_t;
  const float* alog;   // [NH]
  const float* dtb;    // [DD]
  const float* normw;  // [128] fp32
  const float* state;  // [S, NH, DV, DK] fp32 (inner contiguous)
  i64 st_slot;
  const u16* Wo;       // [HID, DD] bf16
  const int* slots;    // [1] committed state slot
  const int* srows;    // [1] scratch row (conv window)
  const int* rrows;    // [1] ring row
  u16* cwin; i64 cw_row, cw_t, cw_ch, cw_i;     // conv window view [rows, Q, 3*DD, 3] bf16
  u16* rawv; i64 rv_row, rv_h, rv_t;            // [S_ring, NH, L, 128] bf16
  u16* rawk; i64 rk_row, rk_h, rk_t;
  float* ringg; i64 rg_row, rg_h, rg_t;         // [S_ring, NH, L, 128] fp32
  float* ringb; i64 rb_row, rb_h, rb_t;         // [S_ring, NH, L] fp32
  float lower_bound, eps;
  float* P;            // [NQKV, 8] fp32 scratch
  u16* On;             // [TT, DD] bf16 scratch (LON: [3][6][DD], buffer gen % 3, sentinel-cleared one ahead)
  u16* Y;              // [TT, HID] bf16 out
  int* ctl;            // [0] gen, [1] done, [32] heads done
  int NS;
};

extern "C" __global__ void __launch_bounds__(320, 1) kda_persist(const Args a) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int NS = a.NS;
  int* ctl = a.ctl;
#ifdef PAIR
  // PAIR: launched in clusters of 2. One ticket per cluster (ctl[4], modulo the cluster count): the first NH
  // clusters to arrive become the core pairs of heads 0..NH-1, the rest stream (stream bid = 2*(c-NH) + rank).
  // s_mb: [0] AB entries from the partner, [1] O rows for this CTA's norm tokens from the partner.
  __shared__ int s_ticket;
  __shared__ __align__(8) u64 s_mb[2];
  const u32 crank = cl_rank();
  if (tid == 0) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(s_mb)) : "memory");
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(s_mb + 1)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (crank == 0) {
      const int t = (int)atomicInc((unsigned*)(ctl + 4), gridDim.x / 2 - 1);
      s_ticket = t;
      asm volatile("st.shared::cluster.s32 [%0], %1;" :: "r"(mapa_u32(smem_u32(&s_ticket), 1u)), "r"(t) : "memory");
    }
  }
  __syncwarp();
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  const int bid = s_ticket < NH ? NS + 2 * s_ticket + (int)crank : 2 * (s_ticket - NH) + (int)crank;
#elif !defined(NOTICKET)
  // Roles by arrival order, not blockIdx: when a co-running kernel (the AR+mHC cluster kernel, 221 regs x 256
  // threads) holds part of the SMs, the CTAs that become resident first take the core roles (their weight preload
  // runs under the boundary), and the rest stream. ctl[2] counts modulo gridDim.x, so it needs no reset.
  __shared__ int s_ticket;
#ifdef EXITF
#ifdef DYNT
#error "EXITF drops the exit-time reset of the DYNT claim counter ctl[3]"
#endif
  // EXITF: thread 0 reads the generation, then takes its ticket with an acq_rel RMW (the read is ordered before
  // it). The CTA that takes the last ticket (gridDim.x - 1) therefore knows that every CTA of this launch has read the
  // generation, and bumps it right away; nothing else in the launch reads ctl[0] again. This replaces the exit-time
  // fence + exit counter + reset + release chain on the last CTA (~1-2 us of serialized L2 round trips at the grid
  // tail, before the dependent kernel's griddepcontrol.wait can release). The next launch of this layer comes after
  // this grid completed (an AR+mHC boundary with its own griddepcontrol.wait sits between), so no fence is needed.
  __shared__ int s_gen;
  if (tid == 0) {
    unsigned t;
#ifdef EXITF2
    // EXITF2: an acquire load orders the ticket RMW after the generation read without the acq_rel RMW's fence
    // (EXITF's acq_rel cost every CTA ~0.3-0.7 us at entry, on the late CTAs' critical path)
    int g0;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(g0) : "l"(ctl) : "memory");
    t = atomicInc((unsigned*)(ctl + 2), gridDim.x - 1);
#else
    const int g0 = *(volatile int*)ctl;
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(t) : "l"(ctl + 2), "r"(gridDim.x - 1) : "memory");
#endif
    s_gen = g0; s_ticket = (int)t;
    if ((int)t == (int)gridDim.x - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(ctl), "r"(g0 + 1) : "memory");
  }
#else
  if (tid == 0) s_ticket = (int)atomicInc((unsigned*)(ctl + 2), gridDim.x - 1);
#endif
  __syncthreads();
  const int ncore_ctas = (int)gridDim.x - NS;
  const int bid = s_ticket < ncore_ctas ? NS + s_ticket : s_ticket - ncore_ctas;
#else
  const int bid = blockIdx.x;
#endif
  float* P = a.P;
#if defined(EXITF) && !defined(PAIR) && !defined(NOTICKET)
  const int gen = s_gen;
#else
  const int gen = *(volatile int*)ctl;
#endif
  const int g = lane >> 2, q = lane & 3;

  if (bid < NS) {
    // ======================= stream CTA =======================
    float* red = (float*)(smem + STAGES * STB);                  // [2][8 warps][16][8]
    u16* xs = (u16*)(smem + STAGES * STB + 2 * 8 * 16 * 8 * 4);  // [TT][XRS]
    u64* full = (u64*)(smem + STAGES * STB + 2 * 8 * 16 * 8 * 4 + TT * XRS * 2);
    u64* empty = full + STAGES;
    u64* xbar = empty + STAGES;                                 // [NKC]
    u64* obar = xbar + NKC;
    float* ps = (float*)(obar + 2);                             // [16][8] tile sums for the epilogue
    const int nto = bid < MT ? (MT - bid + NS - 1) / NS : 0;
#ifdef DYNT
    // qkvbfg tiles are claimed from ctl[3] (in tile_of priority order) by the producer, so the CTAs resident first
    // take more of them; tq[jt & 7] = (jt << 16) | tile, tile 0xffff ends the tile phase (an empty ring slot).
    volatile int* tq = (volatile int*)(ps + 16 * 8);
    const int ntl = 0x7fffffff;
#else
    const int ntl = (NTILE - bid + NS - 1) / NS;
    const int my = ntl * NKC, tot = my + nto * NKO;
#endif
    if (tid == 0) {
      for (int b = 0; b < STAGES; ++b) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(full + b)) : "memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 8;" :: "r"(smem_u32(empty + b)) : "memory");
      }
      for (int kc = 0; kc < NKC; ++kc) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(xbar + kc)) : "memory");
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(obar)) : "memory");
#ifdef DYNT
      for (int i = 0; i < 8; ++i) tq[i] = -1;
#endif
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
      // ---- producer: lanes 0..15 each copy one 2 KB row of a 16 x 1024 sub-item ----
#ifdef DYNT
      int jt = 0, kc = 0, tcur = 0, jo = 0;
      bool xdone = false, tiles = true;
      for (int j = 0;; ++j) {
        const int b = j % STAGES;
        if (!tiles && jo >= nto * NKO) break;
        if (j >= STAGES) wait_parity(smem_u32(empty + b), (u32)(((j / STAGES) - 1) & 1));
        const u32 fb = smem_u32(full + b);
        if (tiles && kc == 0) {
          int o = 0;
          if (lane == 0) o = atomicAdd(ctl + 3, 1);
          o = __shfl_sync(0xffffffffu, o, 0);
          if (o >= NTILE) {
            tiles = false;
            if (jt > 0 && !xdone) {  // fewer sub-items than STAGES: X was not requested yet
              xdone = true;
              asm volatile("griddepcontrol.wait;" ::: "memory");
              if (lane < NKC) {
                const u32 xb = smem_u32(xbar + lane);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
                for (int r = 0; r < TT; ++r)
                  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                               :: "r"(smem_u32(xs + r * XRS + lane * KC)), "l"((u64)(a.X + (u64)r * HID + lane * KC)), "r"((u32)(KC * 2)), "r"(xb) : "memory");
              }
            }
            if (lane == 0) { tq[jt & 7] = (jt << 16) | 0xffff; asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(fb) : "memory"); }
            __syncwarp();
            continue;
          }
          tcur = tile_of(o);
          if (lane == 0) tq[jt & 7] = (jt << 16) | tcur;
        }
        const u16* src;
        if (tiles) src = a.W + (u64)SRC_ROW(tcur * 16 + lane) * HID + kc * KC;
        else { const int task = bid + (jo / NKO) * NS; src = a.Wo + (u64)(task * 16 + lane) * DD + (jo % NKO) * KC; ++jo; }
        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"((u32)(16 * KC * 2)) : "memory");
        __syncwarp();
        if (lane < 16)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(smem_u32(smem + b * STB + lane * ROWB)), "l"((u64)src), "r"((u32)(KC * 2)), "r"(fb) : "memory");
        if (tiles && ++kc == NKC) { kc = 0; ++jt; }
        if (!xdone && tiles && j == STAGES - 1) {
          xdone = true;
          asm volatile("griddepcontrol.wait;" ::: "memory");
          if (lane < NKC) {
            const u32 xb = smem_u32(xbar + lane);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
            for (int r = 0; r < TT; ++r)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           :: "r"(smem_u32(xs + r * XRS + lane * KC)), "l"((u64)(a.X + (u64)r * HID + lane * KC)), "r"((u32)(KC * 2)), "r"(xb) : "memory");
          }
        }
      }
#else
      for (int j = 0; j < tot; ++j) {
        const int b = j % STAGES;
        if (j >= STAGES) wait_parity(smem_u32(empty + b), (u32)(((j / STAGES) - 1) & 1));
        const u16* src;
        if (j < my) { const int t = tile_of(bid + (j / NKC) * NS); src = a.W + (u64)SRC_ROW(t * 16 + lane) * HID + (j % NKC) * KC; }
        else { const int jo = j - my, task = bid + (jo / NKO) * NS; src = a.Wo + (u64)(task * 16 + lane) * DD + (jo % NKO) * KC; }
        const u32 fb = smem_u32(full + b);
        if (lane == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "r"((u32)(16 * KC * 2)) : "memory");
        __syncwarp();
        if (lane < 16)
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                       :: "r"(smem_u32(smem + b * STB + lane * ROWB)), "l"((u64)src), "r"((u32)(KC * 2)), "r"(fb) : "memory");
        if (j == (STAGES < tot ? STAGES : tot) - 1) {
          asm volatile("griddepcontrol.wait;" ::: "memory");
          if (lane < NKC) {
            const u32 xb = smem_u32(xbar + lane);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(xb), "r"((u32)(TT * KC * 2)) : "memory");
            for (int r = 0; r < TT; ++r)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           :: "r"(smem_u32(xs + r * XRS + lane * KC)), "l"((u64)(a.X + (u64)r * HID + lane * KC)), "r"((u32)(KC * 2)), "r"(xb) : "memory");
          }
        }
      }
#endif
      return;
    }
    // padded request (slot < 0): rings / conv windows untouched, output 0 (as the served kernel)
    int slot = -1, srow = -1, rrow = -1;
#define READ_ROWS() do { slot = __ldcg(a.slots); srow = __ldcg(a.srows); rrow = __ldcg(a.rrows); } while (0)
    // tile epilogue for one 16-row tile (rows t16*16 + r): BF16 round, conv(4)+SiLU / sigmoid / raw,
    // ring + conv-window side effects, tagged P store. `sum6` = this lane's row's TT token sums.
#define EPI_ROW(ROW, SUMS, CW, CH) do { \
      const int row_ = (ROW); float raw_[6], out_[6]; if (!ROW_OK(row_)) break; \
      _Pragma("unroll") for (int k = 0; k < 6; ++k) { raw_[k] = k < TT ? bfr(SUMS[k]) : 0.f; out_[k] = 0.f; } \
      if (row_ < 3 * DD) { \
        const float seq_[9] = {CH[0], CH[1], CH[2], raw_[0], raw_[1], raw_[2], raw_[3], raw_[4], raw_[5]}; \
        _Pragma("unroll") for (int t = 0; t < TT; ++t) { \
          float y = __fmaf_rn(seq_[t], CW[0], seq_[t + 1] * CW[1]); \
          y = __fmaf_rn(seq_[t + 2], CW[2], y); y = __fmaf_rn(seq_[t + 3], CW[3], y); \
          out_[t] = y * sigm(y); \
        } \
        if (!padded) { \
          u16* cwp = a.cwin + srow * a.cw_row + (i64)row_ * a.cw_ch; \
          _Pragma("unroll") for (int t = 0; t < TT; ++t) \
            _Pragma("unroll") for (int i = 0; i < 3; ++i) cwp[t * a.cw_t + i * a.cw_i] = f2bf(seq_[t + i + 1]); \
          if (row_ >= DD) { \
            const int sec_ = row_ >= 2 * DD, ch_ = row_ - (sec_ ? 2 * DD : DD), h_ = ch_ >> 7, c_ = ch_ & 127; \
            u16* rp = sec_ ? a.rawv + rrow * a.rv_row + h_ * a.rv_h + c_ : a.rawk + rrow * a.rk_row + h_ * a.rk_h + c_; \
            const i64 rt = sec_ ? a.rv_t : a.rk_t; \
            _Pragma("unroll") for (int t = 0; t < TT; ++t) rp[t * rt] = f2bf(out_[t]); \
          } \
        } \
      } else if (row_ < ROW_FA) { \
        _Pragma("unroll") for (int t = 0; t < TT; ++t) out_[t] = sigm(raw_[t]); \
        if (!padded) { float* bp = a.ringb + rrow * a.rb_row + (row_ - ROW_BETA) * a.rb_h; \
          _Pragma("unroll") for (int t = 0; t < TT; ++t) bp[t * a.rb_t] = out_[t]; } \
      } else { \
        _Pragma("unroll") for (int t = 0; t < TT; ++t) out_[t] = raw_[t]; \
      } \
      float4* pr = (float4*)(P + (u64)row_ * 8); \
      pr[0] = make_float4(out_[0], out_[1], out_[2], __uint_as_float(PTAG)); pr[1] = make_float4(out_[3], out_[4], out_[5], __uint_as_float(PTAG)); \
    } while (0)
#define EPI_CONST(T_, CW, CH) do { const int _row = (T_) * 16 + (lane & 15); \
      CW[0] = CW[1] = CW[2] = CW[3] = 0.f; CH[0] = CH[1] = CH[2] = 0.f; \
      if (_row < 3 * DD) { const float4 _w = __ldg((const float4*)(a.convw + _row * 4)); CW[0] = _w.x; CW[1] = _w.y; CW[2] = _w.z; CW[3] = _w.w; \
        if (!padded) { const u16* _c = a.cst + slot * a.cs_slot + (i64)_row * a.cs_ch; \
          CH[0] = bf2f(__ldcg(_c)); CH[1] = bf2f(__ldcg(_c + a.cs_t)); CH[2] = bf2f(__ldcg(_c + 2 * a.cs_t)); } } } while (0)
    if (warp == 9) {
#ifdef ASYNCEPI
      // ---- epilogue warp: per tile, 8-warp reduction + epilogue; barrier 3/5: partials ready, 4/6: red freed ----
      asm volatile("griddepcontrol.wait;" ::: "memory");
      READ_ROWS();
      const bool padded = slot < 0 || srow < 0 || rrow < 0;
      for (int jt = 0; jt < ntl; ++jt) {
#ifdef DYNT
        int e;
        do { e = tq[jt & 7]; } while ((e >> 16) != jt);
        if ((e & 0xffff) == 0xffff) break;
        const int t = e & 0xffff;
#else
        const int t = tile_of(bid + jt * NS);
#endif
        float cw[4], chs[3];
        EPI_CONST(t, cw, chs);
        if (jt & 1) asm volatile("bar.sync 5, 288;" ::: "memory"); else asm volatile("bar.sync 3, 288;" ::: "memory");
        const float* rb = red + (jt & 1) * (8 * 16 * 8);
        {
          const int r = lane >> 1, k0 = (lane & 1) * 4;
          float s4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            const float4 v = *(const float4*)(rb + (w * 16 + r) * 8 + k0);
            s4[0] += v.x; s4[1] += v.y; s4[2] += v.z; s4[3] += v.w;
          }
          *(float4*)(ps + r * 8 + k0) = make_float4(s4[0], s4[1], s4[2], s4[3]);
        }
        __syncwarp();
#ifdef DYNT
        // the tile count is unknown here: free red for tile jt+2 unconditionally (trailing arrivals are unmatched)
        if (jt & 1) asm volatile("bar.arrive 6, 288;" ::: "memory"); else asm volatile("bar.arrive 4, 288;" ::: "memory");
#else
        if (jt < ntl - 2) { if (jt & 1) asm volatile("bar.arrive 6, 288;" ::: "memory"); else asm volatile("bar.arrive 4, 288;" ::: "memory"); }
#endif
        if (lane < 16) {
          const float* sp = ps + lane * 8;
          EPI_ROW(t * 16 + lane, sp, cw, chs);
        }
        __syncwarp();
#ifdef DYNT
#else
#endif
      }
#endif
      return;
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#ifndef ASYNCEPI
    READ_ROWS();
    const bool padded = slot < 0 || srow < 0 || rrow < 0;
#endif
    u32 b0[NKC][8], b1[NKC][8];
#define XLOAD(KK) do { wait_parity(smem_u32(xbar + (KK)), 0u); _Pragma("unroll") for (int s = 0; s < 8; ++s) { \
      if (g < TT) { const u32* xr = (const u32*)(xs + g * XRS + (KK) * KC + warp * 128 + 16 * s); b0[KK][s] = xr[q]; b1[KK][s] = xr[4 + q]; } \
      else { b0[KK][s] = 0u; b1[KK][s] = 0u; } } } while (0)
#ifndef ASYNCEPI
    float cw[4], chs[3];
#ifndef DYNT
    EPI_CONST(tile_of(bid), cw, chs);
#endif
#endif
    u32 xo0[NKO][8], xo1[NKO][8];
    float c[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef DYNT
    int my = 0x7fffffff, tot = 0x7fffffff, ntl_d = 0, tcur = 0;
#else
    const int ntl_d = ntl;
#endif
    for (int j = 0; j < tot; ++j) {
      const int b = j % STAGES;
      wait_parity(smem_u32(full + b), (u32)((j / STAGES) & 1));
      const u32 abase = smem_u32(smem + b * STB + (lane & 15) * ROWB + (warp * 128 + (lane >> 4) * 8) * 2);
      if (j < my) {
        const int jt = j / NKC, kc = j % NKC;
#ifdef DYNT
        if (kc == 0) {
          const int e = tq[jt & 7];
          if ((e & 0xffff) == 0xffff) {  // end of the tile phase: an empty slot
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
            my = j + 1; tot = my + nto * NKO; ntl_d = jt;
            continue;
          }
          tcur = e & 0xffff;
#ifndef ASYNCEPI
          if (tid < 16) EPI_CONST(tcur, cw, chs);
#endif
        }
#endif
#define MMA_KC(KK) _Pragma("unroll") for (int s = 0; s < 8; ++s) { u32 a0, a1, a2, a3; LDM4(a0, a1, a2, a3, abase + 32 * s); \
          MMA(c, a0, a1, a2, a3, b0[KK][s], b1[KK][s]); }
        if (jt == 0) {
          switch (kc) { case 0: XLOAD(0); MMA_KC(0) break; case 1: XLOAD(1); MMA_KC(1) break;
                        case 2: XLOAD(2); MMA_KC(2) break; default: XLOAD(3); MMA_KC(3) break; }
        } else {
          switch (kc) { case 0: MMA_KC(0) break; case 1: MMA_KC(1) break; case 2: MMA_KC(2) break; default: MMA_KC(3) break; }
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
        if (kc == NKC - 1) {
#ifdef ASYNCEPI
          if (jt >= 2) { if (jt & 1) asm volatile("bar.sync 6, 288;" ::: "memory"); else asm volatile("bar.sync 4, 288;" ::: "memory"); }
          {
            float* rb = red + (jt & 1) * (8 * 16 * 8);
            rb[(warp * 16 + g) * 8 + 2 * q] = c[0]; rb[(warp * 16 + g) * 8 + 2 * q + 1] = c[1];
            rb[(warp * 16 + g + 8) * 8 + 2 * q] = c[2]; rb[(warp * 16 + g + 8) * 8 + 2 * q + 1] = c[3];
            c[0] = c[1] = c[2] = c[3] = 0.f;
            if (jt & 1) asm volatile("bar.arrive 5, 288;" ::: "memory"); else asm volatile("bar.arrive 3, 288;" ::: "memory");
          }
#else
          float* rb = red + (jt & 1) * (8 * 16 * 8);
          rb[(warp * 16 + g) * 8 + 2 * q] = c[0]; rb[(warp * 16 + g) * 8 + 2 * q + 1] = c[1];
          rb[(warp * 16 + g + 8) * 8 + 2 * q] = c[2]; rb[(warp * 16 + g + 8) * 8 + 2 * q + 1] = c[3];
          c[0] = c[1] = c[2] = c[3] = 0.f;
          SYNC();
          if (tid < 128) {
#ifdef DYNT
            const int t = tcur;
#else
            const int t = tile_of(bid + jt * NS);
#endif
            const int r = tid >> 3, tk = tid & 7;
            float s = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += rb[(w * 16 + r) * 8 + tk];
            ps[r * 8 + tk] = s;
            asm volatile("bar.sync 2, 128;" ::: "memory");
            if (tid < 16) {
              const float* sp = ps + tid * 8;
              EPI_ROW(t * 16 + tid, sp, cw, chs);
            }
          }
#ifndef DYNT
          if (jt + 1 < ntl && tid < 16) EPI_CONST(tile_of(bid + (jt + 1) * NS), cw, chs);
#else
#endif
#endif
        }
      } else {
        // ---- o_proj sub-item: task ti, K chunk kco; warp w covers head h = kco*8 + w ----
        const int jo = j - my, ti = jo / NKO, kco = jo % NKO;
        if (jo == 0) {
#define ORS (DD + 8)
#ifdef LON
          // LON: each warp polls its own heads' On rows (Lamport sentinel, buffer gen % 3) straight into registers:
          // no heads-done flag, no TMA round trip, and a warp starts as soon as its heads are normed.
          {
            const u16* onb = a.On + (u64)(gen % 3) * 6 * DD;
#pragma unroll
            for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
              for (int s = 0; s < 8; ++s) {
                if (g < TT) { const u32* xr = (const u32*)(onb + (u64)g * DD + (k2 * 8 + warp) * 128 + 16 * s); xo0[k2][s] = ldr_u32(xr + q); xo1[k2][s] = ldr_u32(xr + 4 + q); }
                else { xo0[k2][s] = 0u; xo1[k2][s] = 0u; }
              }
            for (;;) {
              bool ok = true;
#pragma unroll
              for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
                for (int s = 0; s < 8; ++s) ok = ok && on_ok(xo0[k2][s]) && on_ok(xo1[k2][s]);
              if (ok) break;
#pragma unroll
              for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
                for (int s = 0; s < 8; ++s) {
                  const u32* xr = (const u32*)(onb + (u64)g * DD + (k2 * 8 + warp) * 128 + 16 * s);
                  if (!on_ok(xo0[k2][s])) xo0[k2][s] = ldr_u32(xr + q);
                  if (!on_ok(xo1[k2][s])) xo1[k2][s] = ldr_u32(xr + 4 + q);
                }
            }
            __syncwarp();
          }
#else
          if (tid == 0) {
            spin_ge(ctl + 32, HDONE * (gen + 1));
            asm volatile("fence.proxy.async.global;" ::: "memory");
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            const u32 ob = smem_u32(obar);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(ob), "r"((u32)(TT * DD * 2)) : "memory");
            for (int r = 0; r < TT; ++r)
              asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                           :: "r"(smem_u32(xs + r * ORS)), "l"((u64)(a.On + (u64)r * DD)), "r"((u32)(DD * 2)), "r"(ob) : "memory");
          }
          wait_parity(smem_u32(obar), 0u);
#pragma unroll
          for (int k2 = 0; k2 < NKO; ++k2)
#pragma unroll
            for (int s = 0; s < 8; ++s) {
              if (g < TT) { const u32* xr = (const u32*)(xs + g * ORS + (k2 * 8 + warp) * 128 + 16 * s); xo0[k2][s] = xr[q]; xo1[k2][s] = xr[4 + q]; }
              else { xo0[k2][s] = 0u; xo1[k2][s] = 0u; }
            }
#endif
        }
#define MMA_KO(KK) _Pragma("unroll") for (int s = 0; s < 8; ++s) { u32 a0, a1, a2, a3; LDM4(a0, a1, a2, a3, abase + 32 * s); \
          MMA(c, a0, a1, a2, a3, xo0[KK][s], xo1[KK][s]); }
        switch (kco) { case 0: MMA_KO(0) break;
#if NKO > 1
          case 1: MMA_KO(1) break;
#endif
#if NKO > 2
          case 2: MMA_KO(2) break;
#endif
#if NKO > 3
          default: MMA_KO(3) break;
#endif
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(empty + b)) : "memory");
        if (kco == NKO - 1) {
          float* rb = red + ((ntl_d + ti) & 1) * (8 * 16 * 8);
          // red reuse vs the epilogue's last tiles: every P row was consumed before heads-done (data dependency)
          rb[(warp * 16 + g) * 8 + 2 * q] = c[0]; rb[(warp * 16 + g) * 8 + 2 * q + 1] = c[1];
          rb[(warp * 16 + g + 8) * 8 + 2 * q] = c[2]; rb[(warp * 16 + g + 8) * 8 + 2 * q + 1] = c[3];
          c[0] = c[1] = c[2] = c[3] = 0.f;
          SYNC();
          if (tid < 128) {
            const int r = tid >> 3, tk = tid & 7, row = (bid + ti * NS) * 16 + r;
            if (tk < TT) {
              float s = 0.f;
#pragma unroll
              for (int w = 0; w < 8; ++w) s += rb[(w * 16 + r) * 8 + tk];
              a.Y[(u64)tk * HID + row] = f2bf(s);
            }
          }
        }
      }
    }
  } else if (warp < 8 && CORE_H0(bid) < NH) {
    // ======================= core CTA: heads h0 .. h0+HPC-1 (PAIR: half of head h0) =======================
    const int h0 = CORE_H0(bid);
    float* s_fa = (float*)smem;                       // [TT][128]
    float* s_ga = s_fa + 6 * 128;                     // [TT][128]
    float* hb = s_ga + 6 * 128;                       // per-head blocks
#define HBLK (5 * 6 * 128 + 2 * 6 * 128 + 6 * 128 + 128 + 72 + 8 + 4 * 36 * 1)
#define S_DEC(hh) (hb + (hh) * HBLK)
#define S_OG(hh)  (S_DEC(hh) + 6 * 128)
#define S_K(hh)   (S_OG(hh) + 6 * 128)
#define S_Q(hh)   (S_K(hh) + 6 * 128)
#define S_O(hh)   (S_Q(hh) + 6 * 128)
#define S_KQD(hh) (S_O(hh) + 6 * 128)                 /* [TT][128] k-part, then [TT][128] q-part at +TT*128 */
#define S_KR(hh)  (S_KQD(hh) + 2 * 6 * 128)
#define S_DC5(hh) (S_KR(hh) + 6 * 128)
#define S_AB(hh)  (S_DC5(hh) + 128)                   /* [72]: A at t*6+s, B at 36+t*6+s */
#define S_BETA(hh) (S_AB(hh) + 72)
#define S_RED(hh) (S_BETA(hh) + 8)                    /* [4][36] */
    u16* s_wfb = (u16*)(hb + HPC * HBLK);             // [HPC][128][WRS]
    u16* s_wgb = s_wfb + HPC * 128 * WRS;
    (void)s_wgb; (void)s_ga;
#ifdef LON
    u16* onb = a.On + (u64)(gen % 3) * 6 * DD;
    u16* onc = a.On + (u64)((gen + 1) % 3) * 6 * DD;
#else
    u16* onb = a.On;
#endif
    for (int i = tid; i < HPC * 128 * 16; i += 256) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wfb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wfb + ((u64)h0 * 128 + r) * 128) + cc);
#ifndef GOFF
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
#endif
    }
    float dtr[HPC][2], Ah[HPC], nw[4];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      dtr[hh][0] = __ldg(a.dtb + (h0 + hh) * 128 + warp * 16 + g); dtr[hh][1] = __ldg(a.dtb + (h0 + hh) * 128 + warp * 16 + g + 8);
      Ah[hh] = __expf(__ldg(a.alog + h0 + hh));
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) nw[e] = __ldg(a.normw + lane + 32 * e);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int slot = __ldcg(a.slots), srow = __ldcg(a.srows), rrow = __ldcg(a.rrows);
    const bool padded = slot < 0 || srow < 0 || rrow < 0;
#ifdef PAIR
    // ---------------- PAIR: this CTA = rank cr of head h0 ----------------
    const int cr = (bid - NS) & 1;
    const int tk0 = cr * 3, ntk = cr == 0 ? (TT < 3 ? TT : 3) : TT - 3;   // this CTA's norm tokens
    const u32 peer = (u32)(cr ^ 1);
    if (padded) {
      for (int i = tid; i < ntk * 128; i += 256) {
        const int t = tk0 + i / 128, cc = i % 128;
        onb[(u64)t * DD + h0 * 128 + cc] = 0;
      }
#ifdef LON
      for (int i = tid; i < 3 * 128; i += 256) onc[(u64)(tk0 + i / 128) * DD + h0 * 128 + (i % 128)] = (u16)ON_SENT;
#endif
      SYNC();
#ifndef LON
      if (tid == 0) red_release_add(ctl + 32, 1);
#endif
    } else {
    const int cntA = cr == 0 ? NABH : NAB - NABH, cntB = NAB - cntA;   // own / partner AB entries
    if (tid == 0) {
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(s_mb)), "r"((u32)(cntB * 4)) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(s_mb + 1)), "r"((u32)(ntk * 64 * 4)) : "memory");
    }
    // thread = (V row jl of this CTA's 64, K-interleave half, accumulator comp: even (x,z) / odd (y,w) lanes of a float4)
    const int comp = tid & 1, half = (tid >> 1) & 1, jl = tid >> 2, j = cr * 64 + jl;
    float S[32];
    {
      const float4* sp = (const float4*)(a.state + (u64)slot * a.st_slot + ((u64)h0 * DV + j) * DK);
#pragma unroll
      for (int i = 0; i < 16; ++i) { const float4 v = __ldcg(sp + 2 * i + half); S[2 * i] = comp ? v.y : v.x; S[2 * i + 1] = comp ? v.w : v.z; }
    }
    {
      const float* pp[3]; float4 r[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i, ii = idx < TT * 128 ? idx : tid; pp[i] = P + (u64)(ROW_FA + (ii & 127)) * 8 + ((ii >> 7) >= 3 ? 4 : 0); }
      poll4<3>(r, pp, PTAG);
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i; if (idx < TT * 128) s_fa[idx] = comp3(r[i], (idx >> 7) % 3); }
    }
    SYNC();
    {
      float cf[4] = {0.f, 0.f, 0.f, 0.f};
      const u32 fb = smem_u32(s_wfb + (warp * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a0, a1, a2, a3, x0 = 0u, x1 = 0u;
        if (g < TT) { const int e = ks * 16 + 2 * q; x0 = pack2(s_fa[g * 128 + e], s_fa[g * 128 + e + 1]); x1 = pack2(s_fa[g * 128 + e + 8], s_fa[g * 128 + e + 9]); }
        LDM4(a0, a1, a2, a3, fb + 32 * ks);
        MMA(cf, a0, a1, a2, a3, x0, x1);
      }
      float* gp = a.ringg + rrow * a.rg_row + h0 * a.rg_h;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ch = warp * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
        if (t < TT) {
          const float gv = sigm(Ah[0] * (bfr(cf[r]) + dtr[0][r >> 1]));
          const float ld = a.lower_bound * gv;
          S_DEC(0)[t * 128 + ch] = __expf(ld);
          if (cr == 0) gp[t * a.rg_t + ch] = ld;
        }
      }
    }
    {
      const int cc = tid & 127, isk = tid >> 7;
      const int ch = (isk ? DD : 0) + h0 * 128 + cc;
      const float* pp[2] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4}; float4 r[2];
      poll4<2>(r, pp, PTAG);
      float* dst = isk ? S_K(0) : S_Q(0);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
#pragma unroll
      for (int t = 0; t < TT; ++t) dst[t * 128 + cc] = vv[t];
    }
    SYNC();
    for (int task = warp; task < 2 * TT; task += 8) {
      const int tk = task;
      float* v = (tk < TT ? S_Q(0) : S_K(0)) + (tk % TT) * 128;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = v[lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss + 1e-6f) * (tk < TT ? 0.08838834764831845f : 1.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) v[lane + 32 * e] *= inv;
    }
    SYNC();
    {
      // chunked form: per channel e: Dc_t k_t, Dc_t q_t (permuted, part 0) and this CTA's AB entries (half sp each)
      const int e = tid & 127, sp = tid >> 7;
      float* kdp = S_KQD(0); float* qdp = S_KQD(0) + 6 * 128;
      float dd[TT], kk[TT], qq[TT], dc = 1.f;
#pragma unroll
      for (int t = 0; t < TT; ++t) { dd[t] = S_DEC(0)[t * 128 + e]; kk[t] = S_K(0)[t * 128 + e]; qq[t] = S_Q(0)[t * 128 + e]; }
#pragma unroll
      for (int t = 0; t < TT; ++t) { dc *= dd[t]; if (sp == 0) { kdp[PIDX(e, t)] = dc * kk[t]; qdp[PIDX(e, t)] = dc * qq[t]; } }
      float ab[NAB];
      int n = 0;
#pragma unroll
      for (int s0 = 0; s0 < TT; ++s0) {
        float r = 1.f;
#pragma unroll
        for (int t = s0; t < TT; ++t) {
          if (t > s0) r *= dd[t];
          const float ks = kk[s0] * r;
          if (t > s0) ab[n++] = ks * kk[t];
          ab[n++] = ks * qq[t];
        }
      }
      const int nq = (cntA + 1) / 2, lo = cr * NABH + sp * nq, hi = sp ? cr * NABH + cntA : lo + nq;
#pragma unroll
      for (int idx = 0; idx < NAB; ++idx) {
        if (idx >= lo && idx < hi) {
          float v = ab[idx];
#pragma unroll
          for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
          if (lane == 0) S_RED(0)[(warp & 3) * 36 + idx] = v;
        }
      }
    }
    SYNC();
    if (tid < cntA) {
      const int i = cr * NABH + tid;
      const float v = (S_RED(0)[i] + S_RED(0)[36 + i]) + (S_RED(0)[72 + i] + S_RED(0)[108 + i]);
      int n = 0, slot_ = 0;
      for (int s0 = 0; s0 < TT; ++s0)
        for (int t = s0; t < TT; ++t) {
          if (t > s0) { if (n == i) slot_ = t * 6 + s0; ++n; }
          if (n == i) slot_ = 36 + t * 6 + s0; ++n;
        }
      S_AB(0)[slot_] = v;
      st_async_f32(mapa_u32(smem_u32(S_AB(0) + slot_), peer), v, mapa_u32(smem_u32(s_mb), peer));
    }
    // U_t, O_t: this thread's accumulator chain (comp) over its K half, then comp and half partners (same order)
    float U[TT], O[TT];
    {
#pragma unroll
      for (int t = 0; t < TT; ++t) { U[t] = 0.f; O[t] = 0.f; }
      const float* kdp = S_KQD(0); const float* qdp = S_KQD(0) + 6 * 128;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const float s0 = S[2 * i], s1 = S[2 * i + 1];
        const float4* kp4 = (const float4*)(kdp + ((2 * i + half) * 2 + comp) * 12);
        const float4* qp4 = (const float4*)(qdp + ((2 * i + half) * 2 + comp) * 12);
#pragma unroll
        for (int tp = 0; tp < 3; ++tp) {
          if (2 * tp < TT) {
            const float4 kv = kp4[tp], qv = qp4[tp];
            ffma2(U[2 * tp], O[2 * tp], s0, s0, kv.x, qv.x); ffma2(U[2 * tp], O[2 * tp], s1, s1, kv.y, qv.y);
            if (2 * tp + 1 < TT) { ffma2(U[2 * tp + 1], O[2 * tp + 1], s0, s0, kv.z, qv.z); ffma2(U[2 * tp + 1], O[2 * tp + 1], s1, s1, kv.w, qv.w); }
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        const float u = U[t] + __shfl_xor_sync(0xffffffffu, U[t], 1), o = O[t] + __shfl_xor_sync(0xffffffffu, O[t], 1);
        U[t] = u + __shfl_xor_sync(0xffffffffu, u, 2); O[t] = o + __shfl_xor_sync(0xffffffffu, o, 2);
      }
    }
    SYNC();
    wait_cl(smem_u32(s_mb));
    {
      const int ch = 2 * DD + h0 * 128 + j;
      const float* pp[4] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4, P + (u64)(ROW_BETA + h0) * 8, P + (u64)(ROW_BETA + h0) * 8 + 4};
      float4 r[4];
      poll4<4>(r, pp, PTAG);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
      const float bt[6] = {r[2].x, r[2].y, r[2].z, r[3].x, r[3].y, r[3].z};
      const float* ab = S_AB(0);
      float dl[TT];
      const u32 ro = mapa_u32(smem_u32(S_O(0) + j), peer), rbar = mapa_u32(smem_u32(s_mb + 1), peer);
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        float ut = U[t];
#pragma unroll
        for (int s0 = 0; s0 < t; ++s0) ut += dl[s0] * ab[t * 6 + s0];
        dl[t] = (vv[t] - ut) * bt[t];
        float ot = O[t];
#pragma unroll
        for (int s0 = 0; s0 <= t; ++s0) ot += dl[s0] * ab[36 + t * 6 + s0];
        if ((tid & 3) == 0) {
          if ((t >= 3) == (cr == 1)) S_O(0)[t * 128 + j] = ot;
          else st_async_f32(ro + (u32)(t * 128 * 4), ot, rbar);
        }
      }
    }
#ifdef GOFF
    asm volatile("bar.sync 7, 320;" ::: "memory");
#else
    SYNC();
#endif
    wait_cl(smem_u32(s_mb + 1));
    for (int task = warp; task < ntk; task += 8) {
      const int t = tk0 + task;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = S_O(0)[t * 128 + lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss * (1.f / 128.f) + a.eps);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int cc = lane + 32 * e;
        onb[(u64)t * DD + h0 * 128 + cc] = f2bf(S_O(0)[t * 128 + cc] * inv * nw[e] * S_OG(0)[t * 128 + cc]);
      }
    }
#ifdef LON
    for (int i = tid; i < 3 * 128; i += 256) onc[(u64)(tk0 + i / 128) * DD + h0 * 128 + (i % 128)] = (u16)ON_SENT;
#else
    SYNC();
    if (tid == 0) red_release_add(ctl + 32, 1);
#endif
    }
#else
    // ---------------- one CTA per HPC heads ----------------
    const int j = tid >> 1, half = tid & 1;
    if (padded) {
      for (int i = tid; i < TT * HPC * 128; i += 256) {
        const int t = i / (HPC * 128), cc = i % (HPC * 128);
        onb[(u64)t * DD + h0 * 128 + cc] = 0;
      }
#ifdef LON
      for (int i = tid; i < 6 * HPC * 128; i += 256) onc[(u64)(i / (HPC * 128)) * DD + h0 * 128 + i % (HPC * 128)] = (u16)ON_SENT;
#endif
      SYNC();
#ifndef LON
      if (tid == 0) red_release_add(ctl + 32, HPC);
#endif
    } else {
    // committed state rows (V row j, K interleave half) in registers, read after the dependency wait
    float S[HPC][64];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      const float4* sp = (const float4*)(a.state + (u64)slot * a.st_slot + ((u64)(h0 + hh) * DV + j) * DK);
#pragma unroll
      for (int i = 0; i < 16; ++i) { float4 v = __ldcg(sp + 2 * i + half); S[hh][4*i] = v.x; S[hh][4*i+1] = v.y; S[hh][4*i+2] = v.z; S[hh][4*i+3] = v.w; }
    }
#ifdef PB
    {
#ifdef GOFF
      const float* pp[3]; float4 r[3];
#else
      const float* pp[6]; float4 r[6];
#endif
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int idx = tid + 256 * i, ii = idx < TT * 128 ? idx : tid, o4 = (ii >> 7) >= 3 ? 4 : 0;
        pp[i] = P + (u64)(ROW_FA + (ii & 127)) * 8 + o4;
#ifndef GOFF
        pp[3 + i] = P + (u64)(ROW_GA + (ii & 127)) * 8 + o4;
#endif
      }
#ifdef GOFF
      poll4<3>(r, pp, PTAG);
#else
      poll4<6>(r, pp, PTAG);
#endif
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const int idx = tid + 256 * i;
        if (idx < TT * 128) {
          s_fa[idx] = comp3(r[i], (idx >> 7) % 3);
#ifndef GOFF
          s_ga[idx] = comp3(r[3 + i], (idx >> 7) % 3);
#endif
        }
      }
    }
#else
    {
      float v[3], w[3];
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i; if (idx < TT * 128) { v[i] = LDP1(P + (u64)(ROW_FA + (idx & 127)) * 8, idx >> 7); w[i] = LDP1(P + (u64)(ROW_GA + (idx & 127)) * 8, idx >> 7); } }
#pragma unroll
      for (int i = 0; i < 3; ++i) { const int idx = tid + 256 * i; if (idx < TT * 128) { s_fa[idx] = v[i]; s_ga[idx] = w[i]; } }
    }
#endif
    SYNC();
    // forget gate on tensor cores: warp w -> channels 16w..16w+15 of each head, tokens as N
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      float cf[4] = {0.f, 0.f, 0.f, 0.f};
      const u32 fb = smem_u32(s_wfb + (hh * 128 + warp * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a0, a1, a2, a3, x0 = 0u, x1 = 0u;
        if (g < TT) { const int e = ks * 16 + 2 * q; x0 = pack2(s_fa[g * 128 + e], s_fa[g * 128 + e + 1]); x1 = pack2(s_fa[g * 128 + e + 8], s_fa[g * 128 + e + 9]); }
        LDM4(a0, a1, a2, a3, fb + 32 * ks);
        MMA(cf, a0, a1, a2, a3, x0, x1);
      }
      float* gp = a.ringg + rrow * a.rg_row + (h0 + hh) * a.rg_h;
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ch = warp * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
        if (t < TT) {
          const float gv = sigm(Ah[hh] * (bfr(cf[r]) + dtr[hh][r >> 1]));
          const float ld = a.lower_bound * gv;
          S_DEC(hh)[t * 128 + ch] = __expf(ld);
          gp[t * a.rg_t + ch] = ld;
        }
      }
    }
#ifndef GOFF
    // output gate (tensor cores): sigmoid(BF16(g_a . g_b))
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      float cg[4] = {0.f, 0.f, 0.f, 0.f};
      const u32 gb = smem_u32(s_wgb + (hh * 128 + warp * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        u32 a0, a1, a2, a3, y0 = 0u, y1 = 0u;
        if (g < TT) { const int e = ks * 16 + 2 * q; y0 = pack2(s_ga[g * 128 + e], s_ga[g * 128 + e + 1]); y1 = pack2(s_ga[g * 128 + e + 8], s_ga[g * 128 + e + 9]); }
        LDM4(a0, a1, a2, a3, gb + 32 * ks);
        MMA(cg, a0, a1, a2, a3, y0, y1);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const int ch = warp * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
        if (t < TT) S_OG(hh)[t * 128 + ch] = sigm(bfr(cg[r]));
      }
    }
#endif
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {   // q (tid < 128) / k (tid >= 128) channel, post conv+SiLU from the stream epilogue
      const int cc = tid & 127, isk = tid >> 7;
      const int ch = (isk ? DD : 0) + (h0 + hh) * 128 + cc;
#ifdef PB
      const float* pp[2] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4}; float4 r[2];
      poll4<2>(r, pp, PTAG);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
#else
      float4 v0, v1; LDP2(v0, v1, P + (u64)ch * 8);
      const float vv[6] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y};
#endif
      float* dst = isk ? S_K(hh) : S_Q(hh);
#pragma unroll
      for (int t = 0; t < TT; ++t) dst[t * 128 + cc] = vv[t];
    }
    SYNC();
    for (int task = warp; task < 2 * TT * HPC; task += 8) {
      const int hh = task / (2 * TT), tk = task % (2 * TT);
      float* v = (tk < TT ? S_Q(hh) : S_K(hh)) + (tk % TT) * 128;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = v[lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss + 1e-6f) * (tk < TT ? 0.08838834764831845f : 1.f);
#pragma unroll
      for (int e = 0; e < 4; ++e) v[lane + 32 * e] *= inv;
    }
    SYNC();
    // chunked form, before v: per channel Dc_t k_t, Dc_t q_t, k_s R_s(T-1), Dc_(T-1) and the A/B partials
    {
      const int e = tid & 127, part = tid >> 7;
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh) {
        float dd[TT], kk[TT], qq[TT], dc = 1.f;
#pragma unroll
        for (int t = 0; t < TT; ++t) { dd[t] = S_DEC(hh)[t * 128 + e]; kk[t] = S_K(hh)[t * 128 + e]; qq[t] = S_Q(hh)[t * 128 + e]; }
#pragma unroll
        for (int t = 0; t < TT; ++t) { dc *= dd[t]; if (part == 0) { S_KQD(hh)[t * 128 + e] = dc * kk[t]; S_KQD(hh)[TT * 128 + t * 128 + e] = dc * qq[t]; } }
        float ab[NAB];
        int n = 0;
#pragma unroll
        for (int s0 = 0; s0 < TT; ++s0) {
          float r = 1.f;
#pragma unroll
          for (int t = s0; t < TT; ++t) {
            if (t > s0) r *= dd[t];
            const float ks = kk[s0] * r;
            if (t > s0) ab[n++] = ks * kk[t];
            ab[n++] = ks * qq[t];
          }
        }
#ifdef PB
        // static register indexing (warp-uniform entry range per part): the same reductions, no local-memory array
#pragma unroll
        for (int idx = 0; idx < NAB; ++idx) {
          if ((idx >= NABH) == (part == 1)) {
            float v = ab[idx];
#pragma unroll
            for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) S_RED(hh)[(warp & 3) * 36 + idx] = v;
          }
        }
#else
#pragma unroll
        for (int i = 0; i < NABH; ++i) {
          const int idx = part ? NABH + i : i;
          if (idx < NAB) {
            float v = ab[idx];
#pragma unroll
            for (int off = 16; off; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) S_RED(hh)[(warp & 3) * 36 + idx] = v;
          }
        }
#endif
      }
    }
    SYNC();
    if (tid < NAB * HPC) {
      const int hh = tid / NAB, i = tid % NAB;
      const float v = (S_RED(hh)[i] + S_RED(hh)[36 + i]) + (S_RED(hh)[72 + i] + S_RED(hh)[108 + i]);
      int n = 0, slot_ = 0;
      for (int s0 = 0; s0 < TT; ++s0)
        for (int t = s0; t < TT; ++t) {
          if (t > s0) { if (n == i) slot_ = t * 6 + s0; ++n; }
          if (n == i) slot_ = 36 + t * 6 + s0; ++n;
        }
      S_AB(hh)[slot_] = v;
    }
    // U_t, O_t per V row (state rows in registers)
    float U[HPC][TT], O[HPC][TT];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      const float4* kd4 = (const float4*)S_KQD(hh);
      const float4* qd4 = (const float4*)(S_KQD(hh) + TT * 128);
      float U2[TT][2], O2[TT][2];
#pragma unroll
      for (int t = 0; t < TT; ++t) { U2[t][0] = U2[t][1] = O2[t][0] = O2[t][1] = 0.f; }
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int e4 = 2 * i + half;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
          const float4 kd = kd4[t * 32 + e4], qd = qd4[t * 32 + e4];
          ffma2(U2[t][0], U2[t][1], S[hh][4*i], S[hh][4*i+1], kd.x, kd.y); ffma2(U2[t][0], U2[t][1], S[hh][4*i+2], S[hh][4*i+3], kd.z, kd.w);
          ffma2(O2[t][0], O2[t][1], S[hh][4*i], S[hh][4*i+1], qd.x, qd.y); ffma2(O2[t][0], O2[t][1], S[hh][4*i+2], S[hh][4*i+3], qd.z, qd.w);
        }
      }
#pragma unroll
      for (int t = 0; t < TT; ++t) { U[hh][t] = U2[t][0] + U2[t][1]; O[hh][t] = O2[t][0] + O2[t][1]; }
#pragma unroll
      for (int t = 0; t < TT; ++t) { U[hh][t] += __shfl_xor_sync(0xffffffffu, U[hh][t], 1); O[hh][t] += __shfl_xor_sync(0xffffffffu, O[hh][t], 1); }
    }
#ifdef PB
    SYNC();   // PB: S_AB is written by warps 0-1 above and read by every warp below
#else
    __syncwarp();
#endif
    float dl[HPC][TT];
#pragma unroll
    for (int hh = 0; hh < HPC; ++hh) {
      const int ch = 2 * DD + (h0 + hh) * 128 + j;
#ifdef PB
      const float* pp[4] = {P + (u64)ch * 8, P + (u64)ch * 8 + 4, P + (u64)(ROW_BETA + h0 + hh) * 8, P + (u64)(ROW_BETA + h0 + hh) * 8 + 4};
      float4 r[4];
      poll4<4>(r, pp, PTAG);
      const float vv[6] = {r[0].x, r[0].y, r[0].z, r[1].x, r[1].y, r[1].z};
      const float bt[6] = {r[2].x, r[2].y, r[2].z, r[3].x, r[3].y, r[3].z};
#else
      float4 v0, v1; LDP2(v0, v1, P + (u64)ch * 8);
      const float vv[6] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y};
      float4 b0v, b1v; LDP2(b0v, b1v, P + (u64)(ROW_BETA + h0 + hh) * 8);
      const float bt[6] = {b0v.x, b0v.y, b0v.z, b0v.w, b1v.x, b1v.y};
#endif
      const float* ab = S_AB(hh);
#pragma unroll
      for (int t = 0; t < TT; ++t) {
        float ut = U[hh][t];
#pragma unroll
        for (int s0 = 0; s0 < t; ++s0) ut += dl[hh][s0] * ab[t * 6 + s0];
        dl[hh][t] = (vv[t] - ut) * bt[t];
        float ot = O[hh][t];
#pragma unroll
        for (int s0 = 0; s0 <= t; ++s0) ot += dl[hh][s0] * ab[36 + t * 6 + s0];
        if (half == 0) S_O(hh)[t * 128 + j] = ot;
      }
    }
#ifdef GOFF
    asm volatile("bar.sync 7, 320;" ::: "memory");
#else
    SYNC();
#endif
    // gated RMSNorm per (head, token); write On; release the head flags
    for (int task = warp; task < TT * HPC; task += 8) {
      const int hh = task / TT, t = task % TT;
      float ss = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float a_ = S_O(hh)[t * 128 + lane + 32 * e]; ss += a_ * a_; }
#pragma unroll
      for (int off = 16; off; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      const float inv = rsqrt_fast(ss * (1.f / 128.f) + a.eps);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int cc = lane + 32 * e;
        onb[(u64)t * DD + (h0 + hh) * 128 + cc] = f2bf(S_O(hh)[t * 128 + cc] * inv * nw[e] * S_OG(hh)[t * 128 + cc]);
      }
    }
#ifdef LON
    for (int i = tid; i < 6 * HPC * 128; i += 256) onc[(u64)(i / (HPC * 128)) * DD + h0 * 128 + i % (HPC * 128)] = (u16)ON_SENT;
#else
    SYNC();
    if (tid == 0) red_release_add(ctl + 32, HPC);
#endif
    }
#endif
  }
#ifdef GOFF
  else if (warp < 10 && bid >= NS && CORE_H0(bid) < NH) {
    // ======================= GOFF: warps 8-9 of a core CTA compute the output gate off the critical path ====
    const int h0 = CORE_H0(bid), wl = warp - 8, tl = tid - 256;
    float* s_ga = (float*)smem + 6 * 128;
    float* hb = s_ga + 6 * 128;
    u16* s_wgb = (u16*)(hb + HPC * HBLK) + HPC * 128 * WRS;
    for (int i = tl; i < HPC * 128 * 16; i += 64) {
      const int r = i >> 4, cc = i & 15;
      *(uint4*)(s_wgb + r * WRS + cc * 8) = __ldg((const uint4*)(a.Wgb + ((u64)h0 * 128 + r) * 128) + cc);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const int slot = __ldcg(a.slots), srow = __ldcg(a.srows), rrow = __ldcg(a.rrows);
    if (!(slot < 0 || srow < 0 || rrow < 0)) {
#pragma unroll
      for (int b2 = 0; b2 < 2; ++b2) {
        const float* pp[6]; float4 r[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) { const int idx = tl + 64 * (6 * b2 + i), ii = idx < TT * 128 ? idx : tl; pp[i] = P + (u64)(ROW_GA + (ii & 127)) * 8 + ((ii >> 7) >= 3 ? 4 : 0); }
        poll4<6>(r, pp, PTAG);
#pragma unroll
        for (int i = 0; i < 6; ++i) { const int idx = tl + 64 * (6 * b2 + i); if (idx < TT * 128) s_ga[idx] = comp3(r[i], (idx >> 7) % 3); }
      }
      asm volatile("bar.sync 8, 64;" ::: "memory");
#pragma unroll
      for (int hh = 0; hh < HPC; ++hh)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int wb = wl * 4 + k;
          float cg[4] = {0.f, 0.f, 0.f, 0.f};
          const u32 gb = smem_u32(s_wgb + (hh * 128 + wb * 16 + (lane & 15)) * WRS + (lane >> 4) * 8);
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            u32 a0, a1, a2, a3, y0 = 0u, y1 = 0u;
            if (g < TT) { const int e = ks * 16 + 2 * q; y0 = pack2(s_ga[g * 128 + e], s_ga[g * 128 + e + 1]); y1 = pack2(s_ga[g * 128 + e + 8], s_ga[g * 128 + e + 9]); }
            LDM4(a0, a1, a2, a3, gb + 32 * ks);
            MMA(cg, a0, a1, a2, a3, y0, y1);
          }
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int ch = wb * 16 + g + (r >> 1) * 8, t = 2 * q + (r & 1);
            if (t < TT) S_OG(hh)[t * 128 + ch] = sigm(bfr(cg[r]));
          }
        }
      asm volatile("bar.arrive 7, 320;" ::: "memory");
    }
  }
#endif
  // completion: the last CTA resets the done counter and bumps the generation for the next launch
#if !(defined(EXITF) && !defined(PAIR) && !defined(NOTICKET))
  if (tid == 0) {
    __threadfence();
    const int prev = atomicAdd(ctl + 1, 1);
    if (prev == (int)gridDim.x - 1) { atomicExch(ctl + 1, 0); atomicExch(ctl + 3, 0); __threadfence(); st_release(ctl, gen + 1); }
  }
#endif
}
"""


def stream_smem(stages: int, tokens: int) -> int:
    return (
        stages * 16 * (KC * 2 + 16)
        + 2 * 8 * 16 * 8 * 4
        + tokens * (HID + 8) * 2
        + 16 * stages
        + 8 * NKC
        + 16
        + 16 * 8 * 4
        + 64
    )


def ncore_of(defs, heads: int = 16) -> int:
    if "PAIR" in defs:
        return 2 * heads
    if "C32" in defs:
        return 32
    return 8 if heads == 8 else 16


def core_smem(heads: int, ncore: int) -> int:
    hpc = max(1, heads // ncore)
    hblk = 5 * 6 * 128 + 2 * 6 * 128 + 6 * 128 + 128 + 72 + 8 + 4 * 36
    return (2 * 6 * 128 + hpc * hblk) * 4 + 2 * hpc * 128 * 136 * 2 + 64


def default_defs(heads: int) -> tuple:
    """Measured best per TP on GB300: TP4 LAMP 4 stages / 16 core CTAs; TP2 ASYNCEPI, 32 core CTAs, 5 stages."""
    base = ("ASYNCEPI", "C32", "S5") if heads == 32 else ("S4",)
    named = tuple(
        token
        for env, token in KDA_PERSIST_BUILD_OPTION_ENVS
        if os.environ.get(env, "0").strip().lower() in ("1", "true", "yes", "on")
    )
    return base + named


def _split_defs(defs) -> tuple[int, tuple]:
    stages, rest = 4, []
    for d in defs:
        if d.startswith("S") and d[1:].isdigit():
            stages = int(d[1:])
        else:
            rest.append(d)
    return stages, tuple(rest)


@functools.lru_cache(maxsize=None)
def kernel(device_index: int, heads: int, tokens: int, defs: tuple = ()):
    from sgl_nvidia_mega.common import jit

    stages, flags = _split_defs(defs)
    if "C32" in flags and heads % 32 != 0:
        raise ValueError("C32 needs 32 local heads")
    check_build_options(heads, flags)
    smem = max(stream_smem(stages, tokens), core_smem(heads, ncore_of(flags, heads)))
    if smem > 227 * 1024:
        raise ValueError(f"smem {smem}")
    major, minor = torch.cuda.get_device_capability(device_index)
    tag = "".join("_" + d.lower() for d in flags)
    opts = (
        "-std=c++17",
        f"-DSTAGES={stages}",
        f"-DNH={heads}",
        f"-DTT={tokens}",
    ) + tuple(f"-D{d}" for d in flags)
    cubin = jit.compile_source(
        SOURCE,
        f"glm5_next_kda_persist_h{heads}_t{tokens}_s{stages}{tag}",
        f"sm_{major}{minor}a",
        opts,
    )
    return jit.load(cubin, "kda_persist", (THREADS, 1, 1), smem)


def check_build_options(heads: int, flags) -> None:
    """Bit-exact build options: PB (batched tagged polls, static AB indexing, S_AB barrier), GOFF (output gate on warps 8-9),
    LON (Lamport On, per-warp o_proj start), PAIR (2-CTA cluster per head; needs PB and GOFF). All bit-exact."""
    f = set(flags)
    if "LON" in f and f & {"ASYNCEPI", "DYNT"}:
        raise ValueError("LON does not support ASYNCEPI / DYNT")
    if "PAIR" in f:
        if not {"PB", "GOFF"} <= f:
            raise ValueError("PAIR needs PB and GOFF")
        if f & {"C32", "NOTICKET", "ASYNCEPI", "DYNT"} or heads not in (8, 16):
            raise ValueError(
                "PAIR supports 8 or 16 local heads without C32 / NOTICKET / ASYNCEPI / DYNT"
            )


@functools.lru_cache(maxsize=None)
def pair_grid(device_index: int, heads: int, tokens: int, defs: tuple) -> int:
    """PAIR: CTAs launched = 2 x the co-resident 2-CTA clusters (all CTAs must be resident: flags, no grid barrier)."""
    from sgl_nvidia_mega.common import jit

    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    k = kernel(device_index, heads, tokens, defs)
    cu = jit.driver()
    try:
        cfg = cu.CUlaunchConfig()
        cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = sms, 1, 1
        cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = k.block
        cfg.sharedMemBytes = k.shared_memory_bytes
        at = cu.CUlaunchAttribute()
        at.id = cu.CUlaunchAttributeID.CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        at.value.clusterDim.x, at.value.clusterDim.y, at.value.clusterDim.z = 2, 1, 1
        cfg.attrs = [at]
        cfg.numAttrs = 1
        (n,) = jit.check(
            cu.cuOccupancyMaxActiveClusters(k.function, cfg),
            "cuOccupancyMaxActiveClusters",
        )
        n = int(n)
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "persistent KDA PAIR: max active clusters query failed (%r); assuming %d",
            e,
            sms // 2,
        )
        n = sms // 2
    return 2 * min(n, sms // 2)


class _ArgStruct(ctypes.Structure):
    _fields_ = [
        ("W", ctypes.c_void_p),
        ("X", ctypes.c_void_p),
        ("Wfb", ctypes.c_void_p),
        ("Wgb", ctypes.c_void_p),
        ("convw", ctypes.c_void_p),
        ("cst", ctypes.c_void_p),
        ("cs_slot", ctypes.c_int64),
        ("cs_ch", ctypes.c_int64),
        ("cs_t", ctypes.c_int64),
        ("alog", ctypes.c_void_p),
        ("dtb", ctypes.c_void_p),
        ("normw", ctypes.c_void_p),
        ("state", ctypes.c_void_p),
        ("st_slot", ctypes.c_int64),
        ("Wo", ctypes.c_void_p),
        ("slots", ctypes.c_void_p),
        ("srows", ctypes.c_void_p),
        ("rrows", ctypes.c_void_p),
        ("cwin", ctypes.c_void_p),
        ("cw_row", ctypes.c_int64),
        ("cw_t", ctypes.c_int64),
        ("cw_ch", ctypes.c_int64),
        ("cw_i", ctypes.c_int64),
        ("rawv", ctypes.c_void_p),
        ("rv_row", ctypes.c_int64),
        ("rv_h", ctypes.c_int64),
        ("rv_t", ctypes.c_int64),
        ("rawk", ctypes.c_void_p),
        ("rk_row", ctypes.c_int64),
        ("rk_h", ctypes.c_int64),
        ("rk_t", ctypes.c_int64),
        ("ringg", ctypes.c_void_p),
        ("rg_row", ctypes.c_int64),
        ("rg_h", ctypes.c_int64),
        ("rg_t", ctypes.c_int64),
        ("ringb", ctypes.c_void_p),
        ("rb_row", ctypes.c_int64),
        ("rb_h", ctypes.c_int64),
        ("rb_t", ctypes.c_int64),
        ("lower_bound", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("P", ctypes.c_void_p),
        ("On", ctypes.c_void_p),
        ("Y", ctypes.c_void_p),
        ("ctl", ctypes.c_void_p),
        ("NS", ctypes.c_int32),
    ]


def _ptr(t: torch.Tensor) -> int:
    return int(t.data_ptr())


class KdaPersistLayer:
    """Static operands and per-layer scratch of one KDA layer (one TP rank). Built eagerly (outside CUDA-graph
    capture): the scratch (Lamport P rows, generation counter) must persist across graph replays."""

    def __init__(
        self,
        *,
        qkvbfg_weight: torch.Tensor,  # [3*D + H + 256, 4096] bf16
        f_b_weight: torch.Tensor,  # [D, 128] bf16
        g_b_weight: torch.Tensor,  # [D, 128] bf16
        conv_weight: torch.Tensor,  # [3*D, 1, 4] or [3*D, 4] fp32
        a_log: torch.Tensor,  # H fp32
        dt_bias: torch.Tensor,  # [D] fp32
        norm_weight: torch.Tensor,  # [128]
        o_proj_weight: torch.Tensor,  # [4096, D] bf16
        lower_bound: float = -5.0,
        eps: float = 1e-5,
        defs: Optional[tuple] = None,
        profile: bool = False,
    ):
        self.heads = H = int(a_log.numel())
        D = self.dim = H * 128
        if H not in SUPPORTED_HEADS:
            raise ValueError(
                f"persistent KDA supports local heads {SUPPORTED_HEADS}, got {H}"
            )
        dev = self.device = dt_bias.device
        self.W = qkvbfg_weight.detach()
        if (
            self.W.shape != (3 * D + H + 256, HID)
            or self.W.dtype != torch.bfloat16
            or not self.W.is_contiguous()
        ):
            raise ValueError(
                f"qkvbfg weight {self.W.dtype}{tuple(self.W.shape)} contiguous={self.W.is_contiguous()}"
            )
        self.Wfb = f_b_weight.detach().contiguous()
        self.Wgb = g_b_weight.detach().contiguous()
        cw = conv_weight.detach()
        self.convw = (cw.squeeze(1) if cw.ndim == 3 else cw).float().contiguous()
        self.alog = a_log.detach().reshape(-1).float().contiguous()
        self.dtb = dt_bias.detach().reshape(-1).float().contiguous()
        self.normw = norm_weight.detach().float().contiguous()
        self.Wo = o_proj_weight.detach()
        if (
            self.Wo.shape != (HID, D)
            or self.Wo.dtype != torch.bfloat16
            or not self.Wo.is_contiguous()
        ):
            raise ValueError(f"o_proj weight {self.Wo.dtype}{tuple(self.Wo.shape)}")
        for t, shape in (
            (self.Wfb, (D, 128)),
            (self.Wgb, (D, 128)),
            (self.convw, (3 * D, 4)),
        ):
            if tuple(t.shape) != shape:
                raise ValueError(f"operand shape {tuple(t.shape)} != {shape}")
        self.lower_bound, self.eps = float(lower_bound), float(eps)
        self.defs = tuple(defs) if defs is not None else default_defs(H)
        if profile:
            self.defs = self.defs + ("PROF",)
        _, flags = _split_defs(self.defs)
        check_build_options(H, flags)
        self.pair = "PAIR" in flags
        self.lon = "LON" in flags
        self.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        self.grid = self.sms
        if self.pair:
            self.grid = pair_grid(
                dev.index if dev.index is not None else torch.cuda.current_device(),
                H,
                6,
                self.defs,
            )
        self.ns = self.grid - ncore_of(flags, H)
        if self.ns * 3 < HID // 16:
            raise ValueError("too few stream CTAs for the o_proj tiles")
        nq = 3 * D + H + 256
        self.P = torch.zeros(nq, 8, device=dev, dtype=torch.float32)
        self.ctl = torch.zeros(64, device=dev, dtype=torch.int32)
        if self.lon:
            # 3 generation buffers, all sentinel (0xFFFF) at start; the kernel clears buffer (gen+1)%3 as it goes
            self.On3 = torch.full((3, 6, D), -1, device=dev, dtype=torch.int16).view(
                torch.bfloat16
            )
        else:
            self._on = torch.zeros(6, D, device=dev, dtype=torch.bfloat16)
        self.Y = torch.zeros(6, HID, device=dev, dtype=torch.bfloat16)
        self._built: set[int] = set()

    def clone_with_defs(self, defs: tuple) -> KdaPersistLayer:
        """The same layer's weights in another build (own scratch): the reference of the in-server bitwise check."""
        return KdaPersistLayer(
            qkvbfg_weight=self.W,
            f_b_weight=self.Wfb,
            g_b_weight=self.Wgb,
            conv_weight=self.convw,
            a_log=self.alog,
            dt_bias=self.dtb,
            norm_weight=self.normw,
            o_proj_weight=self.Wo,
            lower_bound=self.lower_bound,
            eps=self.eps,
            defs=defs,
        )

    @property
    def On(self) -> torch.Tensor:
        """The last launch's normed core output [6, D] (LON: reads the generation counter, so it synchronizes)."""
        if not self.lon:
            return self._on
        return self.On3[(int(self.ctl[0]) - 1) % 3]

    def precompile(self, tokens: int) -> None:
        kernel(self.device.index, self.heads, int(tokens), self.defs)
        self._built.add(int(tokens))

    def ready(self, tokens: int) -> bool:
        return int(tokens) in self._built

    def run(
        self,
        x: torch.Tensor,
        *,
        conv_state: torch.Tensor,  # conv[0] of the layer cache (the served kernel's transpose(-1,-2) view is taken here)
        ssm_state: torch.Tensor,  # [S, H, 128, 128] fp32
        state_slots: torch.Tensor,  # [>=1] int32
        scratch_rows: torch.Tensor,  # [>=1] int32
        ring_rows: torch.Tensor,  # [>=1] int32
        conv_window: torch.Tensor,  # intermediate_conv_window[0] (transpose(-1,-2) view taken here)
        rings: tuple,  # (rawv, rawk, g, beta)
        stream: Optional[int] = None,
    ) -> torch.Tensor:
        from sgl_nvidia_mega.common import jit

        T = int(x.shape[0])
        if T not in SUPPORTED_TOKENS or x.shape[1] != HID or x.dtype != torch.bfloat16:
            raise ValueError(f"x {x.dtype}{tuple(x.shape)}")
        if not x.is_contiguous():
            x = x.contiguous()
        k = kernel(self.device.index, self.heads, T, self.defs)
        self._built.add(T)
        cs = conv_state.transpose(-1, -2)
        cwv = conv_window.transpose(-1, -2)
        rawv, rawk, rg, rb = rings
        st = ssm_state
        if st.stride(-1) != 1 or st.stride(-2) != DK or st.stride(-3) != DV * DK:
            raise ValueError(f"ssm state strides {st.stride()}")
        for r in (rawv, rawk, rg):
            if r.stride(-1) != 1:
                raise ValueError("ring inner stride")
        s = _ArgStruct()
        s.W, s.X, s.Wfb, s.Wgb = _ptr(self.W), _ptr(x), _ptr(self.Wfb), _ptr(self.Wgb)
        s.convw, s.cst = _ptr(self.convw), _ptr(cs)
        s.cs_slot, s.cs_ch, s.cs_t = cs.stride(0), cs.stride(1), cs.stride(2)
        s.alog, s.dtb, s.normw = _ptr(self.alog), _ptr(self.dtb), _ptr(self.normw)
        s.state, s.st_slot, s.Wo = _ptr(st), st.stride(0), _ptr(self.Wo)
        s.slots, s.srows, s.rrows = (
            _ptr(state_slots),
            _ptr(scratch_rows),
            _ptr(ring_rows),
        )
        s.cwin, s.cw_row, s.cw_t, s.cw_ch, s.cw_i = (
            _ptr(cwv),
            cwv.stride(0),
            cwv.stride(1),
            cwv.stride(2),
            cwv.stride(3),
        )
        s.rawv, s.rv_row, s.rv_h, s.rv_t = (
            _ptr(rawv),
            rawv.stride(0),
            rawv.stride(1),
            rawv.stride(2),
        )
        s.rawk, s.rk_row, s.rk_h, s.rk_t = (
            _ptr(rawk),
            rawk.stride(0),
            rawk.stride(1),
            rawk.stride(2),
        )
        s.ringg, s.rg_row, s.rg_h, s.rg_t = (
            _ptr(rg),
            rg.stride(0),
            rg.stride(1),
            rg.stride(2),
        )
        s.ringb, s.rb_row, s.rb_h, s.rb_t = (
            _ptr(rb),
            rb.stride(0),
            rb.stride(1),
            rb.stride(2),
        )
        s.lower_bound, s.eps = self.lower_bound, self.eps
        s.P, s.On, s.Y, s.ctl = (
            _ptr(self.P),
            _ptr(self.On3 if self.lon else self._on),
            _ptr(self.Y),
            _ptr(self.ctl),
        )
        s.NS = self.ns
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        # PAIR: the grid is sized on the T=6 build; T=5 needs less shared memory, so at least as many clusters fit
        jit.launch(
            k, (self.grid, 1, 1), [s], stream, cluster=(2, 1, 1) if self.pair else None
        )
        return self.Y[:T]


def persist_level() -> int:
    try:
        return int(os.environ.get(KDA_PERSIST_ENV, "0").strip() or 0)
    except ValueError:
        return 0


def build_for_layer(linear_attn_module, router) -> Optional[KdaPersistLayer]:
    """KdaPersistLayer bound to a Glm5NextLinearAttention's weights (fused qkvbfg path), or None."""
    m = linear_attn_module
    fused = getattr(m, "fused_qkvbfg_a_proj", None)
    if not getattr(m, "do_fuse_qkvbfg", False) or fused is None:
        return None
    o_w = getattr(m.o_proj, "weight", None)
    if o_w is None or o_w.dtype != torch.bfloat16:
        return None
    try:
        return KdaPersistLayer(
            qkvbfg_weight=fused.weight,
            f_b_weight=router.f_b_weight,
            g_b_weight=router.g_b_weight,
            conv_weight=m.qkv_conv1d.weight,
            a_log=m.A_log,
            dt_bias=m.dt_bias,
            norm_weight=router.onorm_weight_fp32,
            o_proj_weight=o_w,
            lower_bound=router.lower_bound,
            eps=router.eps,
        )
    except ValueError as e:
        logger.warning(
            "persistent KDA not built for layer %s: %s", getattr(m, "layer_idx", "?"), e
        )
        return None


def served_draft_tokens() -> tuple:
    """The verify widths to build before capture: the server's draft-token count when known, else 5 and 6."""
    from sglang.srt.runtime_context import get_context, get_spec

    if get_context().is_config_namespace_published("spec"):
        n = int(get_spec().speculative_num_draft_tokens or 0)
        if n in SUPPORTED_TOKENS:
            return (n,)
    return SUPPORTED_TOKENS
