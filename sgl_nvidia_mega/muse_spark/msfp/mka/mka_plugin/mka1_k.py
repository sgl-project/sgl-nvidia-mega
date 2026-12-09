#!/usr/bin/env python3
"""MEGA-13 MK-A v1 (= MEGA-12 r3 + F1 routing tail + F2 NVFP4 X epilogue + early trigger). Base: MK-A r3 (prototype; CUDA C++ + inline PTX via load_inline, MEGA-11 R1 precedent).

MK-A = one launch per layer per rank (TEP8 decode), 128 CTAs (32 clusters of 4) x (256 compute + 32 producer) threads,
1 CTA/SM, no grid barrier:
  pre-wait  : producer warp bulk-loads W_o[64c:+64, 0:1024] into SMEM, L2-prefetches the item weights; griddepcontrol.wait
  o         : [norm_gate prologue] -> o partial tile [M,64] (mma.sync bf16) -> bf16 -> one-shot Lamport push of the tile
              to every rank's inbox slot [my rank] (the custom-AR one-shot shape)
  norm      : cluster m (rows m < M), CTA q: cols [2048q, +2048): poll the 8 rank partials, fp32 rank-order sum -> bf16 b;
              rstd1 and rstd2 by DSMEM cluster reductions (st.async + mbarrier, no global hop); ns (fp32 stream out),
              xw = bf16(ns * rstd2 * w_eff) (stock rounding) -> Lamport xw buffer (parity double buffer, clear-ahead)
  items     : c<64 pre (8 tiles x 8 K-slices of 1024), c>=64 router (4 tiles x 16 K-slices of 512, TF32 m16n8k8); poll
              the xw K-slice (data = signal) -> split-K partial
  reducer   : last arriver per tile (atomic count) sums partials in fixed order; pre -> bf16 -> Lamport AG push to all
              ranks; router -> fp32 logits + RK-PUB v0 ready words
  AG waiter : c<8 copies rank c's 512-col block into lat_out
v1 (MEGA-13), all opt-in per launch (f1 / f2 / trig 0 = r3 behaviour):
  F1r  : no per-tile router reducer: the 64 router items count on WS_CNT[15]; router CTA it < M polls it, reduces
         row it's 16 partials in r3's order (logits bitwise r3), routes it (warp 0): route_warp's MuseSpark top-8 bitwise (DMOE-6 route_pub statement for statement) ->
         bf16 w [M, 8] and PE-R's tagged ids (packed, epoch = PE-R ws.epoch[0] + 1) for logits_call(route=3)
  F2   : AG waiter CTA c = row c (c < M), warp w = rank w's 512 cols: lat row + fused_norm_fp4_quant_static bytes
         (norm_fp4_quant.cuh static mode, kHidden 4096 / 256 threads, statement for statement): codes u8 [M, 2048],
         SF e4m3 [M, 256] linear
  F3a  : (flags & 4) no per-tile pre reducer: the 64 pre items count on WS_CNT[14]; pre CTA c < M polls it, reduces row
         c's 512 cols (8 K-slices in r3's order: lat bitwise r3's) and Lamport-pushes the 1 KB row to every rank's AG
         inbox (same layout, so the AG waiters are unchanged)
  trig : 1 = griddepcontrol.launch_dependents right after griddepcontrol.wait (PE-R launches into the free SMs and
         polls the tags; its X loads wait for MK-A completion); 2 = after the norm (AR ingress complete: PE-R's tag
         deadline then covers rank-local work only, not peer skew); 0 = after the reducer / routing phase (r3)
Modes: --mode emu (1 GPU: 8 symmetric regions on one GPU, region 0 real, peers' inbox contents staged from a torch
reference before each launch) and mka_tp8.py --impl mka3_bench (2 nodes x 4 GPUs, symm_mem regions over MNNVL).
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
import time

import torch
from torch.utils.cpp_extension import load_inline

HID, KO, NPRE, NEXP, G, NR, MMAX = 8192, 1024, 512, 256, 128, 8, 32
OS_PAR = NR * MMAX * HID * 2
AG2_PAR = NR * MMAX * NPRE * 2
OFF_OS = 0
OFF_AG2 = OFF_OS + 2 * OS_PAR
REG_BYTES = OFF_AG2 + 2 * AG2_PAR
WS_PP = 0
WS_RP = WS_PP + 8 * MMAX * NPRE * 4
WS_CNT = WS_RP + 16 * MMAX * NEXP * 4
WS_XW = WS_CNT + 256
WS_BYTES = WS_XW + 2 * MMAX * HID * 2
NST = 24
ST_NAMES = ["start", "wait", "xin", "wo", "omma", "push", "os_seen", "rstd1", "norm", "xw_seen", "itemW", "item", "red",
            "agw", "exit"]
FACT = False   # r3: stock rounding of the pre-FF norm output (rstd2 applied before the bf16 cast)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define G 128
#define NT 256
#define NRK 8
#define HID 8192
#define KO 1024
#define NPRE 512
#define NEXP 256
#define MMAX 32
#define PW 2064
#define PXR 1040
#define SP 68
#define WBYTES 131072   /* weight tile, 128B-swizzled [16 chunk][64 row][128 B] (= TMA SWIZZLE_128B) */
#define XBYTES (MMAX * PW)
#define NST 24
#define OS_PAR ((size_t)NRK * MMAX * HID * 2)
#define AG2_PAR ((size_t)NRK * MMAX * NPRE * 2)
#define OFF_OS 0
#define OFF_AG2 (OFF_OS + 2 * OS_PAR)
#define WS_PP 0
#define WS_RP (WS_PP + (size_t)8 * MMAX * NPRE * 4)
#define WS_CNT (WS_RP + (size_t)16 * MMAX * NEXP * 4)
#define WS_XW (WS_CNT + 256)
#define SMEM_BYTES (WBYTES + XBYTES + 512)
#define CL 4

struct P {
  uint8_t* peer[NRK];
  const __nv_bfloat16* attn; const __nv_bfloat16* gate; const __nv_bfloat16* wo;
  const float* stream; const float* alpha; const float* beta; const __nv_bfloat16* wpn;
  const __nv_bfloat16* wpre; const float* wr;
  float* ns_out; __nv_bfloat16* lat; float* logits; int* ready; uint8_t* ws; unsigned long long* stamps;
  int rank, M, ng, epoch, step, stamp, pf, nsl;
  float eps_head, eps_post, eps_pre;
  // ---- v1 (MEGA-13) ----
  uint8_t* xq; uint8_t* xsf; const __nv_bfloat16* wmoe; const float* gs; float eps_moe;   // F2
  unsigned long long* tags; const unsigned* pe_epoch; uint16_t* wout; const int* nv; const float* rbias;  // F1
  float lscale, rscale; int f1, f2, f3, trig;
};

__device__ __forceinline__ uint64_t gt() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__device__ __forceinline__ uint32_t s32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void minit(uint32_t b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n) : "memory"); }
__device__ __forceinline__ void mexpect(uint32_t b, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void mwait(uint32_t b, uint32_t par) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(ok) : "r"(b), "r"(par) : "memory");
  }
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ void pfl2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory"); }
__device__ __forceinline__ void st_sys4(void* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory"); }
__device__ __forceinline__ void st_sys2(void* p, uint32_t a, uint32_t b) {
  asm volatile("st.relaxed.sys.global.v2.b32 [%0], {%1,%2};" :: "l"(p), "r"(a), "r"(b) : "memory"); }
__device__ __forceinline__ uint4 ld_sys4(const void* p) {
  uint4 v; asm volatile("ld.relaxed.sys.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v; }
__device__ __forceinline__ void st_sys64(void* p, unsigned long long v) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ unsigned long long ld_sys64(const void* p) {
  unsigned long long v; asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_gpu64(void* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" :: "l"(p), "l"(v) : "memory"); }
__device__ __forceinline__ unsigned long long ld_gpu64(const void* p) {
  unsigned long long v; asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a)); }
__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
__device__ __forceinline__ void mma_tf32(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); }
__device__ __forceinline__ uint32_t tf32(float x) { uint32_t r; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x)); return r; }
__device__ __forceinline__ float blo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bhi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint32_t pk(float lo, float hi) {
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi); return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t lz(uint32_t w) { return w ? w : 0x8000u; }   // Lamport: never send a +0 word
__device__ __forceinline__ bool nz4(uint4 v) { return v.x && v.y && v.z && v.w; }
__device__ __forceinline__ float sigm(float x) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(x * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return r;
}
__device__ __forceinline__ uint4 ld_gpu4(const void* p) {
  uint4 v; asm volatile("ld.relaxed.gpu.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rk) {
  uint32_t o; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(rk)); return o; }
__device__ __forceinline__ void st_async_f32(uint32_t ra, float v, uint32_t rb) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(ra), "r"(__float_as_uint(v)), "r"(rb) : "memory"); }
__device__ __forceinline__ void mwait_cl(uint32_t b, uint32_t par) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(ok) : "r"(b), "r"(par) : "memory");
  }
}
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ uint32_t ulz(uint32_t w) { return w == 0x8000u ? 0u : w; }  // undo lz() (Lamport +0 word)

// ---- F1: route_warp MuseSpark top-8 (DMOE-6 route_pub.py / ptx.py, statement for statement) ----
__device__ __forceinline__ void muse_score(float x, float bias, float& v, uint32_t& key) {
  asm("{\n.reg .f32 t, e, d, s;\n.reg .pred nan;\n.reg .b32 u, m;\n"
      "mul.rn.f32 t, %2, 0fBFB8AA3B;\n"
      "ex2.approx.ftz.f32 e, t;\n"
      "add.rn.f32 d, e, 0f3F800000;\n"
      "rcp.approx.ftz.f32 %0, d;\n"
      "add.rn.f32 s, %0, %3;\n"
      "setp.nan.f32 nan, s, s;\n"
      "selp.f32 s, 0fF149F2CA, s, nan;\n"
      "add.rn.f32 s, s, 0f00000000;\n"
      "mov.b32 u, s;\n"
      "shr.s32 m, u, 31;\n"
      "or.b32 m, m, -2147483648;\n"
      "xor.b32 %1, u, m;\n}"
      : "=f"(v), "=r"(key) : "f"(x), "f"(bias));
}
__device__ __forceinline__ float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ uint32_t muse_weight_scaled(float w, float total, float scale) {
  uint32_t r;
  asm("{\n.reg .f32 d, q, x;\n.reg .b16 h;\n"
      "add.rn.f32 d, %2, 0f26901D7D;\n"
      "div.full.f32 q, %3, d;\n"
      "mul.rn.f32 x, %1, q;\n"
      "cvt.rn.bf16.f32 h, x;\n"
      "cvt.u32.u16 %0, h;\n}"
      : "=r"(r) : "f"(w), "f"(total), "f"(scale));
  return r;
}
__device__ __forceinline__ uint32_t sel_eq(uint32_t a, uint32_t b, uint32_t x, uint32_t y) { return a == b ? x : y; }
__device__ __forceinline__ void st_gpu_pair(void* p, uint32_t lo, uint32_t hi) {
  asm volatile("{\n.reg .b64 t;\nmov.b64 t, {%1, %2};\nst.relaxed.gpu.global.u64 [%0], t;\n}" :: "l"(p), "r"(lo), "r"(hi) : "memory"); }

// one warp routes row t (logits fp32 [*, 256] in L2, published by the 4 router-tile reducers)
__device__ __forceinline__ void route_row(const P& p, int t, int lane, uint32_t epoch, int nv, const float* x,
                                          const float* bs) {
  uint32_t okey[8], oval[8], key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float xj = x[j], v;
    if (p.lscale != 1.0f) xj = mul_rn(xj, p.lscale);
    muse_score(xj, bs[j], v, okey[j]);
    oval[j] = __float_as_uint(v);
    key[j] = okey[j];
  }
  const int NET[19][2] = {{0, 2}, {1, 3}, {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}, {0, 1}, {2, 3},
                          {4, 5}, {6, 7}, {2, 4}, {3, 5}, {1, 4}, {3, 6}, {1, 2}, {3, 4}, {5, 6}};
#pragma unroll
  for (int i = 0; i < 19; ++i) {
    const uint32_t a = key[NET[i][0]], b = key[NET[i][1]];
    key[NET[i][0]] = max(a, b); key[NET[i][1]] = min(a, b);
  }
  const uint32_t lu = (uint32_t)lane;
  uint32_t my_key = 0, my_lane = 0, my_run = 0, prev_key = 0, prev_lane = 32, run = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    uint32_t m, win;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;" : "=r"(m) : "r"(key[0]));
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;" : "=r"(win) : "r"(sel_eq(key[0], m, lu, 32u)));
#pragma unroll
    for (int j = 0; j < 7; ++j) key[j] = sel_eq(lu, win, key[j + 1], key[j]);
    key[7] = sel_eq(lu, win, 0u, key[7]);
    run = sel_eq(win, prev_lane, sel_eq(m, prev_key, run + 1u, 0u), 0u);
    prev_key = m; prev_lane = win;
    my_key = sel_eq(lu, (uint32_t)k, m, my_key);
    my_lane = sel_eq(lu, (uint32_t)k, win, my_lane);
    my_run = sel_eq(lu, (uint32_t)k, run, my_run);
  }
  uint32_t hits = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t kj = __shfl_sync(0xffffffffu, okey[j], (int)my_lane);
    hits |= sel_eq(kj, my_key, 1u << j, 0u);
  }
#pragma unroll
  for (int r = 0; r < 7; ++r) hits = ((uint32_t)r < my_run) ? (hits & (hits - 1u)) : hits;
  const uint32_t low = hits & (0u - hits);
  const uint32_t jj = (uint32_t)__popc(low - 1u) & 7u;
  uint32_t wbits = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t vj = __shfl_sync(0xffffffffu, oval[j], (int)my_lane);
    wbits = sel_eq(jj, (uint32_t)j, vj, wbits);
  }
  wbits = lu < 8u ? wbits : 0u;
  const float w = __uint_as_float(wbits);
  float total = __shfl_sync(0xffffffffu, w, 0);
#pragma unroll
  for (int k = 1; k < 8; ++k) total = add_rn(total, __shfl_sync(0xffffffffu, w, k));
  uint32_t wb = muse_weight_scaled(w, total, p.rscale);
  if (lane < 8) {
    uint32_t packed = (((uint32_t)(my_lane * 8u + jj)) << 16) | wb;
    if (t >= nv) { packed = 0xFFFF0000u; wb = 0u; }
    p.wout[t * 8 + lane] = (uint16_t)wb;
    st_gpu_pair(p.tags + (size_t)t * 8 + lane, packed, epoch);
  }
}

// ---- F2: norm_fp4_quant.cuh static-mode helpers (verbatim) ----
__device__ __forceinline__ float nfq_rcp(float a) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
__device__ __forceinline__ uint32_t nfq_e4m3(float a) {
  uint32_t r;
  asm("{\n  .reg .b16 pair;\n  cvt.rn.satfinite.e4m3x2.f32 pair, 0f00000000, %1;\n  cvt.u32.u16 %0, pair;\n}" : "=r"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ uint32_t nfq_e2m1x8(const float* v) {
  uint32_t r;
  asm("{\n  .reg .b8 b0, b1, b2, b3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
      "  mov.b32 %0, {b0, b1, b2, b3};\n}"
      : "=r"(r) : "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
  return r;
}
__device__ __forceinline__ float nfq_mul(float a, float b) { float r; asm("mul.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float nfq_out_scale(uint32_t fp8, float block_max, float global_scale) {
  if (block_max == 0.0f) return 0.0f;
  __nv_fp8_e4m3 sf;
  sf.__x = (__nv_fp8_storage_t)(uint8_t)fp8;
  return nfq_rcp(nfq_mul(static_cast<float>(sf), nfq_rcp(global_scale)));
}

template <int MT>
__device__ __forceinline__ void gemm_bf16(uint32_t sx, uint32_t sw, float (&acc)[MT][4][4], int warp, int lane) {
  const int kg = warp >> 1, nh = warp & 1;
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const uint32_t ab = sx + (lane & 15) * PW + (lane >> 4) * 16 + kg * 512;
  const uint32_t bb = sw + (32 * nh + (lane & 7) + 8 * (lane >> 4)) * 128 + kg * 4 * 8192;
  const int sx7 = lane & 7, uh = (lane >> 3) & 1;
#define BOFF(ks) ((((ks) >> 2) * 8192) + (((((ks) & 3) * 2 + uh) ^ sx7) << 4))
  uint32_t A[2][MT][4], B[2][4][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) ldsm4(ab + mt * 16 * PW, A[0][mt][0], A[0][mt][1], A[0][mt][2], A[0][mt][3]);
  ldsm4(bb + BOFF(0), B[0][0][0], B[0][0][1], B[0][1][0], B[0][1][1]);
  ldsm4(bb + 16 * 128 + BOFF(0), B[0][2][0], B[0][2][1], B[0][3][0], B[0][3][1]);
#pragma unroll
  for (int ks = 0; ks < 16; ++ks) {
    const int cur = ks & 1, nxt = cur ^ 1;
    if (ks + 1 < 16) {
      const uint32_t ko = (ks + 1) * 32;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) ldsm4(ab + mt * 16 * PW + ko, A[nxt][mt][0], A[nxt][mt][1], A[nxt][mt][2], A[nxt][mt][3]);
      ldsm4(bb + BOFF(ks + 1), B[nxt][0][0], B[nxt][0][1], B[nxt][1][0], B[nxt][1][1]);
      ldsm4(bb + 16 * 128 + BOFF(ks + 1), B[nxt][2][0], B[nxt][2][1], B[nxt][3][0], B[nxt][3][1]);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) mma_bf16(acc[mt][nt], A[cur][mt], B[cur][nt]);
  }
#undef BOFF
}

template <int MT>
__device__ __forceinline__ void gemm_tf32(const uint8_t* sx, const uint8_t* sw, float (&acc)[MT][4][4], int warp, int lane) {
  const int kg = warp >> 1, nh = warp & 1, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int a = 0; a < MT; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
#pragma unroll 4
  for (int ks = 0; ks < 16; ++ks) {
    const int k = kg * 128 + ks * 8;
    uint32_t A[MT][4], B[4][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const uint16_t* r0 = (const uint16_t*)(sx + (16 * mt + g) * PXR);
      const uint16_t* r1 = (const uint16_t*)(sx + (16 * mt + g + 8) * PXR);
      A[mt][0] = (uint32_t)r0[k + t] << 16; A[mt][1] = (uint32_t)r1[k + t] << 16;
      A[mt][2] = (uint32_t)r0[k + t + 4] << 16; A[mt][3] = (uint32_t)r1[k + t + 4] << 16;
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const uint8_t* wrow = sw + (k >> 5) * 8192 + (32 * nh + 8 * nt + g) * 128 + t * 4;
      const int u = (k & 31) >> 2;
      B[nt][0] = tf32(*(const float*)(wrow + ((u ^ g) << 4))); B[nt][1] = tf32(*(const float*)(wrow + (((u + 1) ^ g) << 4)));
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) mma_tf32(acc[mt][nt], A[mt], B[nt]);
  }
}

// accumulators -> scratch [4 kg][MMAX][SP] fp32 (caller syncs before and after)
template <int MT>
__device__ __forceinline__ void acc_store(float* scr, const float (&acc)[MT][4][4], int warp, int lane) {
  const int kg = warp >> 1, nh = warp & 1, g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int col = 32 * nh + 8 * nt + 2 * t, row = 16 * mt + g;
      *(float2*)&scr[(kg * MMAX + row) * SP + col] = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
      *(float2*)&scr[(kg * MMAX + row + 8) * SP + col] = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
    }
}

template <int MT>
#define CSYNC() asm volatile("bar.sync 1, 256;" ::: "memory")
#define NSLEEP() do { if (p.nsl) __nanosleep(p.nsl); } while (0)
__global__ void __launch_bounds__(NT + 32, 1) mka_kernel(const P p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sW = smem;
  uint8_t* sX = smem + WBYTES;
  uint64_t* bars = (uint64_t*)(smem + WBYTES + XBYTES);  // [0] W_o [2] item W [3] rstd1 cluster [4] rstd2 cluster
  float* sQ = (float*)(bars + 6);                        // [16] per-warp partial sums (rstd1 0..7, rstd2 8..15)
  float* sRed = sQ + 16;                                 // [8] cluster slots: rstd1 [0..3], rstd2 [4..7]
  int* sFlag = (int*)(sRed + 8);
  float* scr = (float*)sX;
  const int c = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, M = p.M, r = p.rank;
  unsigned long long* st = p.stamps + (size_t)c * NST;
  const bool stamp = p.stamp && tid == 0;
#define STAMP(i) do { if (stamp) st[i] = gt(); } while (0)
  STAMP(0);
  const uint32_t b0 = s32(&bars[0]), b2 = s32(&bars[2]), b3 = s32(&bars[3]), b4 = s32(&bars[4]);
  const uint32_t sw = s32(sW), sx = s32(sX);
  uint32_t crank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
  const bool is_pre = c < 64;
  const int it = is_pre ? c : c - 64;
  const int tt = is_pre ? (it & 7) : (it & 3);
  const int kj = is_pre ? (it >> 3) : (it >> 2);
  if (tid == 0) {
    minit(b0, 1); minit(b2, 1); minit(b3, 1); minit(b4, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (warp == 8) {                                   // producer warp: all bulk traffic, never joins CSYNC
    const bool pst = p.stamp && lane == 0;
    const uint8_t* wsrc = is_pre ? (const uint8_t*)p.wpre + (size_t)c * WBYTES : (const uint8_t*)p.wr + (size_t)it * WBYTES;
    if (lane == 0) {
      mexpect(b0, WBYTES);
      for (int i = 0; i < 4; ++i) bulk(sw + i * 32768, (const uint8_t*)p.wo + (size_t)c * WBYTES + i * 32768, 32768, b0);
      if (p.pf) pfl2(wsrc, WBYTES);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("bar.sync 2, 288;" ::: "memory");   // compute warps finished reading W_o
    if (pst) st[20] = gt();
    if (lane == 0) {
      mexpect(b2, WBYTES);
      for (int i = 0; i < 4; ++i) bulk(sw + i * 32768, wsrc + i * 32768, 32768, b2);
    }
    if (pst) st[21] = gt();
    return;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (p.trig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  STAMP(1);
  if (stamp) st[16] = (unsigned long long)clock64();
  const int epoch = p.epoch > 0 ? p.epoch : (int)(*(volatile unsigned*)((unsigned*)(p.ws + WS_CNT) + 13)) + 1;
  const int par = epoch & 1;
  uint8_t* mine = p.peer[r];
  // norm-phase operands that do not depend on the AR (issued early, consumed after the inbox poll)
  const int nm = c >> 2, nq = (int)crank, ncol = 2048 * nq + 8 * tid;
  const bool nact = nm < M;
  float4 n_s0 = make_float4(0.f, 0.f, 0.f, 0.f), n_s1 = n_s0, n_a0 = n_s0, n_a1 = n_s0, n_e0 = n_s0, n_e1 = n_s0;
  uint4 n_wq = make_uint4(0, 0, 0, 0);
  if (nact) {
    n_s0 = __ldcg((const float4*)(p.stream + (size_t)nm * HID + ncol)); n_s1 = __ldcg((const float4*)(p.stream + (size_t)nm * HID + ncol + 4));
    n_a0 = __ldg((const float4*)(p.alpha + ncol)); n_a1 = __ldg((const float4*)(p.alpha + ncol + 4));
    n_e0 = __ldg((const float4*)(p.beta + ncol)); n_e1 = __ldg((const float4*)(p.beta + ncol + 4));
    n_wq = __ldg((const uint4*)(p.wpn + ncol));
  }

  // ---- o input -> sX (+ norm_gate prologue in registers) ----
  for (int i = M + tid; i < 16 * MT; i += NT)        // zero pad rows
    for (int k = 0; k < 2048; k += 16) *(uint4*)(sX + i * PW + k) = make_uint4(0, 0, 0, 0);
  {
    uint4 xv[8 * MT], gv[8 * MT];
    const int gsub = lane >> 3, ge = (lane & 7) * 8;
#pragma unroll
    for (int i = 0; i < 8 * MT; ++i) {
      const int u = (warp + 8 * i) * 4 + gsub, m = u >> 4, h = u & 15;
      xv[i] = m < M ? __ldcg((const uint4*)(p.attn + (size_t)m * KO + h * 64 + ge)) : make_uint4(0, 0, 0, 0);
      if (p.ng) gv[i] = m < M ? __ldg((const uint4*)(p.gate + (size_t)m * KO + h * 64 + ge)) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < 8 * MT; ++i) {
      const int u = (warp + 8 * i) * 4 + gsub, m = u >> 4, h = u & 15;
      if (m < M) {
        uint4* sp = (uint4*)(sX + m * PW + (h * 64 + ge) * 2);
        if (p.ng) {
          const uint32_t xs[4] = {xv[i].x, xv[i].y, xv[i].z, xv[i].w}, gs[4] = {gv[i].x, gv[i].y, gv[i].z, gv[i].w};
          uint32_t ys[4];
          float ss = 0.f;
#pragma unroll
          for (int j = 0; j < 4; ++j) { float a = blo(xs[j]), b = bhi(xs[j]); ss = fmaf(a, a, ss); ss = fmaf(b, b, ss); }
          ss += __shfl_xor_sync(0xffffffffu, ss, 1); ss += __shfl_xor_sync(0xffffffffu, ss, 2);
          ss += __shfl_xor_sync(0xffffffffu, ss, 4);
          const float rs = rsqrtf(ss / 64.f + p.eps_head);
#pragma unroll
          for (int j = 0; j < 4; ++j) ys[j] = pk(blo(xs[j]) * rs * sigm(blo(gs[j])), bhi(xs[j]) * rs * sigm(bhi(gs[j])));
          *sp = make_uint4(ys[0], ys[1], ys[2], ys[3]);
        } else {
          *sp = xv[i];
        }
      }
    }
  }
  CSYNC();
  STAMP(2);
  mwait(b0, 0);
  STAMP(3);
  {
    float acc[MT][4][4];
    long long c0 = clock64();
    gemm_bf16<MT>(sx, sw, acc, warp, lane);
    asm volatile("bar.arrive 2, 288;" ::: "memory");  // release W_o to the producer (item weights)
    CSYNC();                                          // sX reads done before the scratch overwrite
    if (stamp) st[15] = (unsigned long long)(clock64() - c0);
    acc_store<MT>(scr, acc, warp, lane);
  }
  CSYNC();
  STAMP(4);
  STAMP(4);
  // ---- one-shot AR push: my partial tile [M, 64c:+64) -> slot [r] of every rank's inbox ----
  {
    const int m = tid >> 3, v = tid & 7;               // M * 8 <= 256: one (row, 8-col) item per thread
    if (m < M) {
      float s[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float a = scr[(0 * MMAX + m) * SP + 8 * v + j];
        a += scr[(1 * MMAX + m) * SP + 8 * v + j]; a += scr[(2 * MMAX + m) * SP + 8 * v + j];
        a += scr[(3 * MMAX + m) * SP + 8 * v + j];
        s[j] = a;
      }
      const uint4 val = make_uint4(lz(pk(s[0], s[1])), lz(pk(s[2], s[3])), lz(pk(s[4], s[5])), lz(pk(s[6], s[7])));
      const size_t off = OFF_OS + par * OS_PAR + (((size_t)r * MMAX + m) * HID + 64 * c + 8 * v) * 2;
#pragma unroll
      for (int dd = 0; dd < NRK; ++dd) st_sys4(p.peer[(r + dd) & (NRK - 1)] + off, val);
    }
  }
  STAMP(5);
  // ---- norm: cluster nm = row, CTA nq = cols [2048 nq, +2048), 8 cols per thread ----
  {
    __nv_bfloat16* xwb = (__nv_bfloat16*)(p.ws + WS_XW);
    if (nact) {
      const uint8_t* ib = mine + OFF_OS + par * OS_PAR + ((size_t)nm * HID + ncol) * 2;
      uint4 w[NRK];
#pragma unroll
      for (int s = 0; s < NRK; ++s) w[s] = ld_sys4(ib + (size_t)s * MMAX * HID * 2);
      while (true) {
        bool all = true;
#pragma unroll
        for (int s = 0; s < NRK; ++s) all &= nz4(w[s]);
        if (all) break;
        NSLEEP();
#pragma unroll
        for (int s = 0; s < NRK; ++s)
          if (!nz4(w[s])) w[s] = ld_sys4(ib + (size_t)s * MMAX * HID * 2);
      }
      STAMP(6);
#pragma unroll
      for (int s = 0; s < NRK; ++s) *(uint4*)(ib + (size_t)s * MMAX * HID * 2) = make_uint4(0, 0, 0, 0);
      float a[8];
#pragma unroll
      for (int s = 0; s < NRK; ++s) {
        const uint32_t ws4[4] = {w[s].x, w[s].y, w[s].z, w[s].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (s == 0) { a[2 * j] = blo(ws4[j]); a[2 * j + 1] = bhi(ws4[j]); }
          else { a[2 * j] += blo(ws4[j]); a[2 * j + 1] += bhi(ws4[j]); }
        }
      }
      float bf[8], ss = 0.f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t bw = pk(a[2 * j], a[2 * j + 1]);
        bf[2 * j] = blo(bw); bf[2 * j + 1] = bhi(bw);
        ss = fmaf(bf[2 * j], bf[2 * j], ss); ss = fmaf(bf[2 * j + 1], bf[2 * j + 1], ss);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if (lane == 0) sQ[warp] = ss;
      CSYNC();
      if (tid == 0) {
        float t = sQ[0];
#pragma unroll
        for (int k = 1; k < 8; ++k) t += sQ[k];
        mexpect(b3, 4 * CL);
#pragma unroll
        for (int k = 0; k < CL; ++k) st_async_f32(mapa(s32(sRed + nq), k), t, mapa(b3, k));
      }
      mwait_cl(b3, 0);
      const float rs1 = rsqrtf((((sRed[0] + sRed[1]) + sRed[2]) + sRed[3]) / 8192.f + p.eps_post);
      STAMP(7);
      const float sv[8] = {n_s0.x, n_s0.y, n_s0.z, n_s0.w, n_s1.x, n_s1.y, n_s1.z, n_s1.w};
      const float av[8] = {n_a0.x, n_a0.y, n_a0.z, n_a0.w, n_a1.x, n_a1.y, n_a1.z, n_a1.w};
      const float ev[8] = {n_e0.x, n_e0.y, n_e0.z, n_e0.w, n_e1.x, n_e1.y, n_e1.z, n_e1.w};
      const uint32_t ww[4] = {n_wq.x, n_wq.y, n_wq.z, n_wq.w};
      float ns[8], s2 = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        ns[j] = av[j] * sv[j] + ev[j] * bfr(bf[j] * rs1);
        s2 = fmaf(ns[j], ns[j], s2);
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, o);
      if (lane == 0) sQ[8 + warp] = s2;
      CSYNC();
      if (tid == 0) {
        float t = sQ[8];
#pragma unroll
        for (int k = 1; k < 8; ++k) t += sQ[8 + k];
        mexpect(b4, 4 * CL);
#pragma unroll
        for (int k = 0; k < CL; ++k) st_async_f32(mapa(s32(sRed + 4 + nq), k), t, mapa(b4, k));
      }
      mwait_cl(b4, 0);
      const float rs2 = rsqrtf((((sRed[4] + sRed[5]) + sRed[6]) + sRed[7]) / 8192.f + p.eps_pre);
      *(float4*)(p.ns_out + (size_t)nm * HID + ncol) = make_float4(ns[0], ns[1], ns[2], ns[3]);
      *(float4*)(p.ns_out + (size_t)nm * HID + ncol + 4) = make_float4(ns[4], ns[5], ns[6], ns[7]);
      uint32_t xo[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) xo[j] = lz(pk((ns[2 * j] * rs2) * blo(ww[j]), (ns[2 * j + 1] * rs2) * bhi(ww[j])));
      *(uint4*)(xwb + ((size_t)par * MMAX + nm) * HID + ncol) = make_uint4(xo[0], xo[1], xo[2], xo[3]);
    }
    // clear-ahead: the other parity's row nm (its readers were the previous launch; its writer is the next one)
    *(uint4*)(xwb + ((size_t)(par ^ 1) * MMAX + nm) * HID + ncol) = make_uint4(0, 0, 0, 0);
  }
  // trig 2: every CTA past the norm = this rank's AR ingress complete (all 8 ranks' o partials landed); from here the
  // tag path (xw -> router items -> F1r) is rank-local, so PE-R's 2 ms tag deadline never spans a cross-rank wait
  if (p.trig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  STAMP(8);
  // ---- item: poll my xw K-slice (Lamport: data = signal) -> sX ----
  {
    const __nv_bfloat16* xw = (const __nv_bfloat16*)(p.ws + WS_XW) + (size_t)par * MMAX * HID;
    if (is_pre) {
      constexpr int NV = 8 * MT;                                       // 16*MT rows * 128 uint4 / 256
      uint4 v[NV];
#pragma unroll
      for (int k = 0; k < NV; ++k) {
        const int i = tid + NT * k, m = i >> 7, q = i & 127;
        v[k] = m < M ? ld_gpu4(xw + (size_t)m * HID + 1024 * kj + 8 * q) : make_uint4(1, 1, 1, 1);
      }
      while (true) {
        bool all = true;
#pragma unroll
        for (int k = 0; k < NV; ++k) all &= nz4(v[k]);
        if (all) break;
        NSLEEP();
#pragma unroll
        for (int k = 0; k < NV; ++k) {
          const int i = tid + NT * k, m = i >> 7, q = i & 127;
          if (!nz4(v[k])) v[k] = ld_gpu4(xw + (size_t)m * HID + 1024 * kj + 8 * q);
        }
      }
#pragma unroll
      for (int k = 0; k < NV; ++k) {
        const int i = tid + NT * k, m = i >> 7, q = i & 127;
        *(uint4*)(sX + m * PW + 16 * q) = m < M ? v[k] : make_uint4(0, 0, 0, 0);
      }
    } else {
      constexpr int NV = 4 * MT;                                       // 16*MT rows * 64 uint4 / 256
      uint4 v[NV];
#pragma unroll
      for (int k = 0; k < NV; ++k) {
        const int i = tid + NT * k, m = i >> 6, q = i & 63;
        v[k] = m < M ? ld_gpu4(xw + (size_t)m * HID + 512 * kj + 8 * q) : make_uint4(1, 1, 1, 1);
      }
      while (true) {
        bool all = true;
#pragma unroll
        for (int k = 0; k < NV; ++k) all &= nz4(v[k]);
        if (all) break;
        NSLEEP();
#pragma unroll
        for (int k = 0; k < NV; ++k) {
          const int i = tid + NT * k, m = i >> 6, q = i & 63;
          if (!nz4(v[k])) v[k] = ld_gpu4(xw + (size_t)m * HID + 512 * kj + 8 * q);
        }
      }
#pragma unroll
      for (int k = 0; k < NV; ++k) {
        const int i = tid + NT * k, m = i >> 6, q = i & 63;
        *(uint4*)(sX + m * PXR + 16 * q) = m < M ? v[k] : make_uint4(0, 0, 0, 0);
      }
    }
  }
  STAMP(9);
  CSYNC();
  mwait(b2, 0);
  STAMP(10);
  {
    float acc[MT][4][4];
    if (is_pre) gemm_bf16<MT>(sx, sw, acc, warp, lane);
    else gemm_tf32<MT>(sX, sW, acc, warp, lane);
    CSYNC();
    acc_store<MT>(scr, acc, warp, lane);
  }
  CSYNC();
  {
    float* part = is_pre ? (float*)(p.ws + WS_PP) + ((size_t)kj * MMAX) * NPRE + 64 * tt
                         : (float*)(p.ws + WS_RP) + ((size_t)kj * MMAX) * NEXP + 64 * tt;
    const int ld = is_pre ? NPRE : NEXP;
    for (int i = tid; i < M * 16; i += NT) {
      const int m = i >> 4, v4 = (i & 15) * 4;
      float4 a = *(float4*)&scr[(0 * MMAX + m) * SP + v4];
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        const float4 b = *(float4*)&scr[(k * MMAX + m) * SP + v4];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      __stcg((float4*)(part + (size_t)m * ld + v4), a);
    }
  }
  CSYNC();
  STAMP(11);
  if (tid == 0) {
    const int nks = is_pre ? 8 : 16;
    unsigned old;
    if (!is_pre && p.f1) {      // F1r: one counter over all 64 router items; rows are reduced + routed by row CTAs
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"((unsigned*)(p.ws + WS_CNT) + 15) : "memory");
      sFlag[1] = (int)(old - old % 64u + 64u);
      *sFlag = 0;
    } else if (is_pre && p.f3) {  // F3a: one counter over all 64 pre items; rows are reduced + AG-pushed by row CTAs
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"((unsigned*)(p.ws + WS_CNT) + 14) : "memory");
      sFlag[1] = (int)(old - old % 64u + 64u);
      *sFlag = 0;
    } else {
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"((unsigned*)(p.ws + WS_CNT) + (is_pre ? tt : 8 + tt)) : "memory");
      *sFlag = ((old + 1) % nks) == 0;
    }
  }
  CSYNC();
  if (*sFlag) {
    const int nks = is_pre ? 8 : 16, ld = is_pre ? NPRE : NEXP;
    const float* part0 = is_pre ? (const float*)(p.ws + WS_PP) + 64 * tt : (const float*)(p.ws + WS_RP) + 64 * tt;
    float4 pv[MT][16];                                 // M * 16 items <= NT * MT: all partial loads in flight at once
#pragma unroll
    for (int u = 0; u < MT; ++u) {
      const int i = tid + NT * u, m = i >> 4, v4 = (i & 15) * 4;
#pragma unroll
      for (int j = 0; j < 16; ++j)
        pv[u][j] = (j < nks && m < M) ? __ldcg((const float4*)(part0 + ((size_t)j * MMAX + m) * ld + v4))
                                      : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int u = 0; u < MT; ++u) {
      const int i = tid + NT * u, m = i >> 4, v4 = (i & 15) * 4;
      if (m >= M) continue;
      float4 a = pv[u][0];
#pragma unroll
      for (int j = 1; j < 16; ++j)
        if (j < nks) { a.x += pv[u][j].x; a.y += pv[u][j].y; a.z += pv[u][j].z; a.w += pv[u][j].w; }
      if (is_pre) {
        const uint32_t w0 = lz(pk(a.x, a.y)), w1 = lz(pk(a.z, a.w));
#pragma unroll
        for (int d = 0; d < NRK; ++d)
          st_sys2(p.peer[d] + OFF_AG2 + par * AG2_PAR + (((size_t)r * MMAX + m) * NPRE + 64 * tt + v4) * 2, w0, w1);
      } else {
        *(float4*)(p.logits + (size_t)m * NEXP + 64 * tt + v4) = a;
      }
    }
    if (!is_pre) {
      CSYNC();
      if (tid == 0) {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
        for (int b = 0; b < (M + 7) / 8; ++b)
          asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(p.ready + 4 + 4 * b + tt), "r"(p.step) : "memory");
      }
    }
    STAMP(12);
  }
  if (is_pre && p.f3 && c < M) {
    // ---- F3a: pre row CTA c = row c: wait for all 64 pre partials, reduce the row's 512 cols (r3's fixed order kj
    //      0..7: lat bitwise r3's), bf16 -> Lamport AG push of the row (1 KB) to every rank ----
    const int m = c;
    if (tid == 0) {
      const unsigned target = (unsigned)sFlag[1];
      const unsigned* cnt = (const unsigned*)(p.ws + WS_CNT) + 14;
      unsigned v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
      } while ((int)(v - target) < 0);
    }
    CSYNC();
    STAMP(22);  // F3a pre row meet (20 / 21 are the producer warp's)
    if (tid < NPRE / 4) {
      const int v4 = tid * 4;
      const float* part0 = (const float*)(p.ws + WS_PP) + (size_t)m * NPRE + v4;
      float4 pv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) pv[j] = __ldcg((const float4*)(part0 + (size_t)j * MMAX * NPRE));
      float4 a = pv[0];
#pragma unroll
      for (int j = 1; j < 8; ++j) { a.x += pv[j].x; a.y += pv[j].y; a.z += pv[j].z; a.w += pv[j].w; }
      const uint32_t w0 = lz(pk(a.x, a.y)), w1 = lz(pk(a.z, a.w));
#pragma unroll
      for (int d = 0; d < NRK; ++d)
        st_sys2(p.peer[d] + OFF_AG2 + par * AG2_PAR + (((size_t)r * MMAX + m) * NPRE + v4) * 2, w0, w1);
    }
    STAMP(12);
  }
  if (!is_pre && p.f1 && it < M) {
    // ---- F1r: router CTA it = row it: wait for all 64 router partials, reduce the row (r3's fixed order kj 0..15:
    //      the logits are bitwise r3's), route it (warp 0), publish w + PE-R tags ----
    const int m = it;
    float bsv[8];
    {
      const float4 ba = __ldg((const float4*)(p.rbias + lane * 8)), bb = __ldg((const float4*)(p.rbias + lane * 8 + 4));
      bsv[0] = ba.x; bsv[1] = ba.y; bsv[2] = ba.z; bsv[3] = ba.w; bsv[4] = bb.x; bsv[5] = bb.y; bsv[6] = bb.z; bsv[7] = bb.w;
    }
    uint32_t pe_ep;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(pe_ep) : "l"(p.pe_epoch) : "memory");
    int nv = M;
    if (p.nv) { const int v = *(volatile const int*)p.nv; if (v < nv) nv = v; }
    if (tid == 0) {
      const unsigned target = (unsigned)sFlag[1];
      const unsigned* cnt = (const unsigned*)(p.ws + WS_CNT) + 15;
      unsigned v;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(cnt) : "memory");
      } while ((int)(v - target) < 0);
    }
    CSYNC();
    STAMP(18);
    {
      const float* part0 = (const float*)(p.ws + WS_RP) + (size_t)m * NEXP + tid;
      float pv[16];
#pragma unroll
      for (int j = 0; j < 16; ++j) pv[j] = __ldcg(part0 + (size_t)j * MMAX * NEXP);
      float a = pv[0];
#pragma unroll
      for (int j = 1; j < 16; ++j) a += pv[j];
      scr[tid] = a;
      p.logits[(size_t)m * NEXP + tid] = a;
    }
    CSYNC();
    if (warp == 0) {
      pe_ep += 1u;
      if (pe_ep == 0u) pe_ep = 1u;
      const float4 la = *(const float4*)(scr + 8 * lane), lb = *(const float4*)(scr + 8 * lane + 4);
      const float xv[8] = {la.x, la.y, la.z, la.w, lb.x, lb.y, lb.z, lb.w};
      route_row(p, m, lane, pe_ep, nv, xv, bsv);
    }
    STAMP(19);
  }
  if (p.trig == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // ---- F2 AG waiter: CTA c = row c, warp w = rank w's 512 cols, thread = 16 cols -> lat + NVFP4 X ----
  if (p.f2 && c < M) {
    const int m = c;
    uint8_t* src = mine + OFF_AG2 + par * AG2_PAR + (((size_t)warp * MMAX + m) * NPRE + 16 * lane) * 2;
    uint4 wq0 = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u), wq1 = wq0;
    if (p.wmoe) { wq0 = __ldg((const uint4*)(p.wmoe + 16 * tid)); wq1 = __ldg((const uint4*)(p.wmoe + 16 * tid + 8)); }
    const float gsc = __ldg(p.gs);
    uint4 x0 = ld_sys4(src), x1 = ld_sys4(src + 16);
    while (!(nz4(x0) && nz4(x1))) {
      NSLEEP();
      if (!nz4(x0)) x0 = ld_sys4(src);
      if (!nz4(x1)) x1 = ld_sys4(src + 16);
    }
    *(uint4*)src = make_uint4(0, 0, 0, 0);
    *(uint4*)(src + 16) = make_uint4(0, 0, 0, 0);
    const uint32_t xs[8] = {ulz(x0.x), ulz(x0.y), ulz(x0.z), ulz(x0.w), ulz(x1.x), ulz(x1.y), ulz(x1.z), ulz(x1.w)};
    if (p.lat) {
      *(uint4*)(p.lat + (size_t)m * 4096 + 16 * tid) = make_uint4(xs[0], xs[1], xs[2], xs[3]);
      *(uint4*)(p.lat + (size_t)m * 4096 + 16 * tid + 8) = make_uint4(xs[4], xs[5], xs[6], xs[7]);
    }
    float v[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) { v[2 * j] = blo(xs[j]); v[2 * j + 1] = bhi(xs[j]); }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) ss = fmaf(v[j], v[j], ss);
#pragma unroll
    for (int o = 16; o; o >>= 1) ss = ss + __shfl_xor_sync(0xffffffffu, ss, o, 32);
    if (lane == 0) sQ[warp] = ss;
    CSYNC();
    float s2 = lane < 8 ? sQ[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o; o >>= 1) s2 = s2 + __shfl_xor_sync(0xffffffffu, s2, o, 32);
    const float rstd = rsqrtf(s2 / 4096.0f + p.eps_moe);
    const uint32_t wv[8] = {wq0.x, wq0.y, wq0.z, wq0.w, wq1.x, wq1.y, wq1.z, wq1.w};
    float f[16];
    float block_max = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      float a = v[2 * q], b = v[2 * q + 1];
      a *= rstd; b *= rstd;
      if (p.wmoe) { a *= blo(wv[q]); b *= bhi(wv[q]); }
      const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
      const float ra = __low2float(h), rb = __high2float(h);
      f[2 * q] = ra; f[2 * q + 1] = rb;
      block_max = fmaxf(block_max, fmaxf(fabsf(ra), fabsf(rb)));
    }
    const float fp4_max_rcp = nfq_rcp(6.0f);
    const float scale_f = nfq_mul(gsc, nfq_mul(block_max, fp4_max_rcp));
    const uint32_t fp8 = nfq_e4m3(scale_f) & 0xFFu;
    const float out_scale = nfq_out_scale(fp8, block_max, gsc);
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = nfq_mul(f[i], out_scale);
    const unsigned long long packed = ((unsigned long long)nfq_e2m1x8(f + 8) << 32) | (unsigned long long)nfq_e2m1x8(f);
    ((unsigned long long*)p.xq)[(size_t)m * 256 + tid] = packed;
    p.xsf[(size_t)m * 256 + tid] = (uint8_t)fp8;
    STAMP(13);
  }
  // ---- AG waiter (r3): rank c's 512-col block -> lat ----
  if (!p.f2 && c < NRK) {
    uint8_t* src = mine + OFF_AG2 + par * AG2_PAR + (size_t)c * MMAX * NPRE * 2;
    constexpr int NV = MT * 4;                       // 16*MT rows * 64 vectors / 256 threads
    uint4 x[NV];
#pragma unroll
    for (int k = 0; k < NV; ++k) {
      const int i = tid + NT * k;
      x[k] = (i >> 6) < M ? ld_sys4(src + ((size_t)(i >> 6) * NPRE + 8 * (i & 63)) * 2) : make_uint4(1, 1, 1, 1);
    }
    while (true) {
      bool all = true;
#pragma unroll
      for (int k = 0; k < NV; ++k) all &= nz4(x[k]);
      if (all) break;
      NSLEEP();
#pragma unroll
      for (int k = 0; k < NV; ++k) {
        const int i = tid + NT * k;
        if (!nz4(x[k])) x[k] = ld_sys4(src + ((size_t)(i >> 6) * NPRE + 8 * (i & 63)) * 2);
      }
    }
#pragma unroll
    for (int k = 0; k < NV; ++k) {
      const int i = tid + NT * k, m = i >> 6, v = i & 63;
      if (m < M) {
        *(uint4*)(src + ((size_t)m * NPRE + 8 * v) * 2) = make_uint4(0, 0, 0, 0);
        *(uint4*)(p.lat + (size_t)m * 4096 + 512 * c + 8 * v) = x[k];
      }
    }
    STAMP(13);
  }
  STAMP(14);
  if (stamp) st[17] = (unsigned long long)clock64();
  if (tid == 0) {
    const unsigned old = atomicAdd((unsigned*)(p.ws + WS_CNT) + 12, 1u);
    if ((old + 1) % G == 0) atomicAdd((unsigned*)(p.ws + WS_CNT) + 13, 1u);
  }
#undef STAMP
}

__global__ void l2pf_kernel(const uint8_t* src, size_t bytes) {
  const size_t chunk = 65536;
  for (size_t o = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * chunk; o < bytes; o += (size_t)gridDim.x * blockDim.x * chunk)
    pfl2(src + o, (uint32_t)min(chunk, bytes - o));
}

static float g_eps_head = 1e-5f, g_eps_post = 1e-8f, g_eps_pre = 1e-5f;
void set_eps(double head, double post, double pre) { g_eps_head = (float)head; g_eps_post = (float)post; g_eps_pre = (float)pre; }

void launch(std::vector<int64_t> peers, int64_t rank, int64_t M, int64_t attn, int64_t gate, int64_t wo, int64_t stream,
            int64_t alpha, int64_t beta, int64_t wpn, int64_t wpre, int64_t wr, int64_t ns_out, int64_t lat,
            int64_t logits, int64_t ready, int64_t ws, int64_t stamps, int64_t ng, int64_t epoch, int64_t step,
            int64_t stamp, int64_t pf, int64_t pdl, std::vector<int64_t> v1, std::vector<double> v1f) {
  P p;
  TORCH_CHECK(v1.size() == 11 && v1f.size() == 3, "v1 args");
  p.xq = (uint8_t*)v1[0]; p.xsf = (uint8_t*)v1[1]; p.wmoe = (const __nv_bfloat16*)v1[2]; p.gs = (const float*)v1[3];
  p.tags = (unsigned long long*)v1[4]; p.pe_epoch = (const unsigned*)v1[5]; p.wout = (uint16_t*)v1[6];
  p.nv = (const int*)v1[7]; p.rbias = (const float*)v1[8];
  p.f1 = (int)(v1[9] & 1); p.f2 = (int)((v1[9] >> 1) & 1); p.f3 = (int)((v1[9] >> 2) & 1); p.trig = (int)v1[10];
  TORCH_CHECK(p.trig >= 0 && p.trig <= 2, "trig 0|1|2");
  p.eps_moe = (float)v1f[0]; p.lscale = (float)v1f[1]; p.rscale = (float)v1f[2];
  TORCH_CHECK(!p.f1 || (p.tags && p.pe_epoch && p.wout && p.rbias && logits), "f1 pointers");
  TORCH_CHECK(!p.f2 || (p.xq && p.xsf && p.gs), "f2 pointers");
  { const char* e = getenv("MKA_NSLEEP"); p.nsl = e ? atoi(e) : 0; }
  for (int i = 0; i < NRK; ++i) p.peer[i] = (uint8_t*)peers[i];
  p.attn = (const __nv_bfloat16*)attn; p.gate = (const __nv_bfloat16*)gate; p.wo = (const __nv_bfloat16*)wo;
  p.stream = (const float*)stream; p.alpha = (const float*)alpha; p.beta = (const float*)beta;
  p.wpn = (const __nv_bfloat16*)wpn; p.wpre = (const __nv_bfloat16*)wpre; p.wr = (const float*)wr;
  p.ns_out = (float*)ns_out; p.lat = (__nv_bfloat16*)lat; p.logits = (float*)logits; p.ready = (int*)ready;
  p.ws = (uint8_t*)ws; p.stamps = (unsigned long long*)stamps;
  p.rank = (int)rank; p.M = (int)M; p.ng = (int)ng; p.epoch = (int)epoch; p.step = (int)step; p.stamp = (int)stamp;
  p.pf = (int)pf; p.eps_head = g_eps_head; p.eps_post = g_eps_post; p.eps_pre = g_eps_pre;
  TORCH_CHECK(M >= 1 && M <= MMAX, "M");
  const int MT = (int)((M + 15) / 16);
  void (*fn)(const P) = MT == 1 ? mka_kernel<1> : mka_kernel<2>;
  static bool init1 = false, init2 = false;
  bool& in = MT == 1 ? init1 : init2;
  if (!in) { TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) == cudaSuccess, "smem attr"); in = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G); cfg.blockDim = dim3(NT + 32); cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
  at[1].id = cudaLaunchAttributeClusterDimension;
  at[1].val.clusterDim.x = CL; at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 2;
  static int ncl1 = -1, ncl2 = -1;
  int& ncl = MT == 1 ? ncl1 : ncl2;
  if (ncl < 0) {
    TORCH_CHECK(cudaOccupancyMaxActiveClusters(&ncl, (void*)fn, &cfg) == cudaSuccess, "occupancy");
    TORCH_CHECK(ncl >= G / CL, "MK-A needs all ", G / CL, " clusters co-resident, device fits ", ncl);
  }
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, fn, p) == cudaSuccess, "launch");
}

// emulation staging: peers' one-shot partials + AG blocks -> region 0 at the parity of the NEXT epoch (device word + 1)
__global__ void stage_kernel(uint8_t* reg0, const uint4* os_img, const uint4* ag2_img, const unsigned* cnt, int M) {
  const unsigned ep = *(volatile const unsigned*)(cnt + 13) + 1;
  const int par = ep & 1;
  const int n = gridDim.x * blockDim.x, t = blockIdx.x * blockDim.x + threadIdx.x;
  uint4* os = (uint4*)(reg0 + OFF_OS + par * OS_PAR);
  uint4* ag2 = (uint4*)(reg0 + OFF_AG2 + par * AG2_PAR);
  const int rowv = HID / 8, srcv = MMAX * HID / 8;
  for (int i = t; i < (NRK - 1) * M * rowv; i += n) {
    const int s = 1 + i / (M * rowv), rem = i % (M * rowv);
    os[s * srcv + rem] = os_img[s * srcv + rem];
  }
  for (int i = t; i < (int)(AG2_PAR / 16); i += n) ag2[i] = ag2_img[i];
}

void stage(int64_t reg0, int64_t os, int64_t ag2, int64_t ws, int64_t M) {
  stage_kernel<<<132, 256, 0, at::cuda::getCurrentCUDAStream()>>>((uint8_t*)reg0, (const uint4*)os, (const uint4*)ag2,
      (const unsigned*)((uint8_t*)ws + WS_CNT), (int)M);
}

void l2pf(int64_t src, int64_t bytes) {
  l2pf_kernel<<<64, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)src, (size_t)bytes);
}
"""

CPP_SRC = r"""
#include <torch/extension.h>
void launch(std::vector<int64_t> peers, int64_t rank, int64_t M, int64_t attn, int64_t gate, int64_t wo, int64_t stream,
            int64_t alpha, int64_t beta, int64_t wpn, int64_t wpre, int64_t wr, int64_t ns_out, int64_t lat,
            int64_t logits, int64_t ready, int64_t ws, int64_t stamps, int64_t ng, int64_t epoch, int64_t step,
            int64_t stamp, int64_t pf, int64_t pdl, std::vector<int64_t> v1, std::vector<double> v1f);
void l2pf(int64_t src, int64_t bytes);
void set_eps(double head, double post, double pre);
void stage(int64_t reg0, int64_t os, int64_t ag2, int64_t ws, int64_t M);
"""

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        _EXT = load_inline(name="mka1_" + hashlib.md5((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:10], cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["launch", "l2pf", "stage", "set_eps"],
                           extra_cuda_cflags=["-gencode=arch=compute_103a,code=sm_103a", "-O3", "-lineinfo"],
                           verbose=False)
    return _EXT


# ----------------------------------------------------------------------------------------------------------- weights
def load_layer(ckpt, layer):
    from safetensors import safe_open

    idx = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    want = {"o": "self_attn.o_proj.weight", "pre": "mlp.pre_expert_proj.weight", "gate": "mlp.gate.weight",
            "rg": "post_attention_residual_gate.gate", "pfn": "pre_feedforward_layernorm.weight"}
    out = {}
    for name, suf in want.items():
        keys = [k for k in idx if k.endswith(f".layers.{layer}.{suf}")]
        assert keys, f"missing {suf}"
        with safe_open(os.path.join(ckpt, idx[keys[0]]), "pt", device="cpu") as f:
            out[name] = f.get_tensor(keys[0])
        print(f"  {name}: {keys[0]} {tuple(out[name].shape)} {out[name].dtype}", flush=True)
    return out


def swz(T, epr):
    """[n, K] tile -> [K/(128/esz) chunks][n][8 units, unit ^= n%8][epr] (TMA SWIZZLE_128B image), contiguous."""
    n, K = T.shape
    kc = K // (8 * epr)
    src = T.reshape(n, kc, 8, epr).permute(1, 0, 2, 3)                          # [kc][n][u][e]
    g = (torch.arange(8, device=T.device)[None, :] ^ (torch.arange(n, device=T.device)[:, None] % 8))
    return torch.gather(src, 2, g[None, :, :, None].expand(kc, n, 8, epr)).contiguous()


def pack_rank(d, r):
    """MK-A tile images for rank r: o [128 CTAs], pre [64 items: t=c%8, j=c//8], router [64 items: t=i%4, j=i//4]."""
    wo = d["wo"][r]
    o = torch.stack([swz(wo[64 * c:64 * c + 64], 8) for c in range(G)]).contiguous()
    wp = d["pre"][NPRE * r:NPRE * (r + 1)]
    pre = torch.stack([swz(wp[64 * (c % 8):64 * (c % 8) + 64, 1024 * (c // 8):1024 * (c // 8) + 1024], 8)
                       for c in range(64)]).contiguous()
    wr = d["wr"]
    rt = torch.stack([swz(wr[64 * (i % 4):64 * (i % 4) + 64, 512 * (i // 4):512 * (i // 4) + 512], 4)
                      for i in range(64)]).contiguous()
    return o, pre, rt


def derived(wt, dev):
    o = wt["o"].to(dev, torch.bfloat16)
    wo = [o[:, KO * s:KO * (s + 1)].contiguous() for s in range(NR)]           # rank s: [8192, 1024]
    pre = wt["pre"].to(dev, torch.bfloat16).contiguous()                       # [4096, 8192]
    wr = wt["gate"].to(dev, torch.float32).contiguous()                        # [256, 8192]
    w = wt["rg"].to(dev).view(-1).float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    pfn = wt["pfn"].to(dev)
    weff = (pfn + 1.0).to(torch.bfloat16).contiguous()
    return dict(wo=wo, pre=pre, wr=wr, alpha=alpha.contiguous(), beta=beta.contiguous(), weff=weff)


# --------------------------------------------------------------------------------------------------------- reference
def norm_gate_ref(x, g, eps=1e-5):
    xf = x.float().view(x.shape[0], 16, 64)
    rs = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rs * torch.sigmoid(g.float().view_as(xf))).view_as(x).to(torch.bfloat16)


def reference(inp, d, ng, truth="all"):
    """Stock math for all 8 ranks (rank s owns attn[s], gate[s]); returns per-stage tensors."""
    y = [norm_gate_ref(inp["attn"][s], inp["gate"][s]) if ng else inp["attn"][s] for s in range(NR)]
    part = [(y[s] @ d["wo"][s].t()).to(torch.bfloat16) for s in range(NR)]   # [M, 8192] bf16
    acc = part[0].float()
    for s in range(1, NR):
        acc = acc + part[s].float()
    b = acc.to(torch.bfloat16)
    bf = b.float()
    nb = (bf * torch.rsqrt(bf.pow(2).mean(-1, keepdim=True) + 1e-8)).to(torch.bfloat16)
    ns = d["alpha"] * inp["stream"] + d["beta"] * nb.float()
    xw = ((ns * torch.rsqrt(ns.pow(2).mean(-1, keepdim=True) + 1e-5)) * d["weff"].float()).to(torch.bfloat16)
    pre_s = (xw @ d["pre"].t()).to(torch.bfloat16)                              # stock rounding [M, 4096]
    logits_s = xw.float() @ d["wr"].t()
    # MK-A rounding: rstd2 factored out of the bf16 rounding (xw' = bf16(ns * w_eff); out = rstd2 * (W . xw'))
    r2 = torch.rsqrt(ns.pow(2).mean(-1, keepdim=True) + 1e-5)
    xwf = (ns * d["weff"].float()).to(torch.bfloat16)
    pre = ((xwf.float() @ d["pre"].float().t()) * r2).to(torch.bfloat16)
    logits = (xwf.float() @ d["wr"].t()) * r2
    # fp64 truth from the same ns (no rounding of the pre-norm output)
    n64 = ns.double()
    xt = n64 * torch.rsqrt(n64.pow(2).mean(-1, keepdim=True) + 1e-5) * d["weff"].double()
    logits_t = xt @ d["wr"].double().t()
    pre_t = xt @ d["pre"].double().t() if truth == "all" else None
    pre_f, logits_f = pre, logits
    if not FACT:                                   # r3 kernel rounding = stock rounding (only accumulation order differs)
        pre, logits = pre_s, logits_s
    return dict(y=y, part=part, b=b, ns=ns, xw=xw, pre=pre, logits=logits, pre_s=pre_s, logits_s=logits_s,
                pre_f=pre_f, logits_f=logits_f, pre_t=pre_t, logits_t=logits_t)


def rrms(a, t):
    return float(((a.double() - t).pow(2).mean() / t.pow(2).mean()).sqrt())


def truth_errs(ref, lat_own, logits_k):
    """relative RMS error vs fp64 truth: stock rounding, MK-A rounding (torch), MK-A kernel (rank-0 block)."""
    return {"pre_rrms": {"stock": rrms(ref["pre_s"][:, :NPRE], ref["pre_t"][:, :NPRE]),
                         "fact": rrms(ref["pre"][:, :NPRE], ref["pre_t"][:, :NPRE]),
                         "kernel": rrms(lat_own, ref["pre_t"][:, :NPRE])},
            "logits_rrms": {"stock_fp32": rrms(ref["logits_s"], ref["logits_t"]),
                            "fact_fp32": rrms(ref["logits"], ref["logits_t"]),
                            "kernel_tf32": rrms(logits_k, ref["logits_t"])}}


def lamport(t_bf16):
    w = t_bf16.contiguous().view(torch.int32)
    return torch.where(w == 0, torch.full_like(w, 0x8000), w)


def stage_imgs(ref, M, dev):
    """Region-0 inbox images: one-shot partials of ranks 1..7 [NR][MMAX][HID] and AG blocks of ranks 1..7."""
    os_ = torch.zeros(NR, MMAX, HID // 2, dtype=torch.int32, device=dev)
    for s in range(1, NR):
        os_[s, :M] = lamport(ref["part"][s])
    ag2 = torch.zeros(NR, MMAX, NPRE // 2, dtype=torch.int32, device=dev)
    for s in range(1, NR):
        ag2[s, :M] = lamport(ref["pre"][:, NPRE * s:NPRE * (s + 1)])
    return os_.contiguous(), ag2.contiguous()


class Bufs:
    def __init__(self, M, dev, nreg):
        self.reg = torch.zeros(nreg * REG_BYTES, dtype=torch.uint8, device=dev)
        self.ws = torch.zeros(WS_BYTES, dtype=torch.uint8, device=dev)
        self.ns = torch.zeros(M, HID, dtype=torch.float32, device=dev)
        self.lat = torch.zeros(M, 4096, dtype=torch.bfloat16, device=dev)
        self.logits = torch.zeros(M, NEXP, dtype=torch.float32, device=dev)
        self.ready = torch.zeros(64 * 144, dtype=torch.int32, device=dev)

    def view(self, region, off, nbytes, dtype):
        b = self.reg[region * REG_BYTES + off: region * REG_BYTES + off + nbytes]
        return b.view(dtype)


def errs(a, b):
    a, b = a.float(), b.float()
    d = (a - b).abs()
    return dict(max_abs=float(d.max()), max_rel=float((d / b.abs().clamp_min(1e-3)).max()),
                frac_ne=float((a != b).float().mean()), ref_rms=float(b.pow(2).mean().sqrt()))


def summarize(stamps, M):
    """stamps [R, G, NST] int64 ns -> per-phase medians (us)."""
    rows = []
    for s in stamps:
        s = s.double()
        t0 = s[:, 0].min()
        w1 = s[:, 1].min()
        rec = {"span": float(s[:, 14].max() - t0) / 1e3, "crit": float(s[:, 14].max() - w1) / 1e3}
        rec["omma_max"] = float(s[:, 4].max() - w1) / 1e3
        rec["os_seen_max"] = float(s[:, 6].max() - w1) / 1e3
        rec["norm_max"] = float(s[:, 8].max() - w1) / 1e3
        rec["xw_seen_max"] = float(s[:, 9].max() - w1) / 1e3
        rec["item_max"] = float(s[:, 11].max() - w1) / 1e3
        red = s[:, 12]
        rec["logits_ready"] = float(red[64:][red[64:] > 0].max() - w1) / 1e3
        rec["pre_red"] = float(red[:64][red[:64] > 0].max() - w1) / 1e3
        rec["ag_end"] = float(s[:8, 13].max() - w1) / 1e3
        rows.append(rec)
    keys = rows[0].keys()
    out = {k: round(statistics.median(r[k] for r in rows), 3) for k in keys}
    det = {}
    for i, nm in enumerate(ST_NAMES):
        med, mx = [], []
        for s in stamps:
            s = s.double()
            w1 = s[:, 1].min()
            v = s[:, i][s[:, i] > 0] - w1
            if len(v):
                med.append(float(v.median()) / 1e3); mx.append(float(v.max()) / 1e3)
        if med:
            det[nm] = [round(statistics.median(med), 2), round(statistics.median(mx), 2)]
    out["detail_med_max"] = det
    out["o_gemm_cycles_med"] = float(torch.stack([s[:, 15].double().median() for s in stamps]).median())
    mhz = [float(((s[:, 17] - s[:, 16]).double() / (s[:, 14] - s[:, 1]).double()).median()) * 1e3 for s in stamps]
    out["sm_mhz"] = round(statistics.median(mhz), 0)
    bi = [float((s[:, 21] - s[:, 20]).double().median()) / 1e3 for s in stamps]
    out["item_bulk_issue_us"] = round(statistics.median(bi), 2)
    return out


# --------------------------------------------------------------------------------------------------------- emu mode
def run_emu(a):
    dev = torch.device("cuda")
    X = ext()
    print(f"loading layer {a.layer} from {a.ckpt}", flush=True)
    wt = load_layer(a.ckpt, a.layer)
    d = derived(wt, dev)
    del wt
    res = {"mode": "emu", "layer": a.layer, "rows": []}
    for M in [int(x) for x in a.M.split(",")]:
        for ncopy in [int(x) for x in a.ncopy.split(",")]:
            for ng in [int(x) for x in a.ng.split(",")]:
                torch.manual_seed(1234 + M)
                inp = {"attn": [torch.randn(M, KO, device=dev).to(torch.bfloat16) for _ in range(NR)],
                       "gate": [torch.randn(M, KO, device=dev).to(torch.bfloat16) for _ in range(NR)],
                       "stream": torch.randn(M, HID, device=dev)}
                ref = reference(inp, d, ng)
                # weight copies (rank 0 slices) for cold-L2 rotation
                pk0 = pack_rank(d, 0)
                cw = [tuple(t.clone() for t in pk0) for _ in range(ncopy)]
                B = Bufs(M, dev, NR)
                peers = [B.reg.data_ptr() + i * REG_BYTES for i in range(NR)]
                imgs = stage_imgs(ref, M, dev)
                K = a.iters
                stamps = torch.zeros(K, G, NST, dtype=torch.int64, device=dev)

                def one(k):
                    X.stage(B.reg.data_ptr(), imgs[0].data_ptr(), imgs[1].data_ptr(), B.ws.data_ptr(), M)
                    wo, wpre, wr = cw[k % ncopy]
                    if a.opf:
                        X.l2pf(wo.data_ptr(), wo.numel() * 2)
                    X.launch(peers, 0, M, inp["attn"][0].data_ptr(), inp["gate"][0].data_ptr(), wo.data_ptr(),
                             inp["stream"].data_ptr(), d["alpha"].data_ptr(), d["beta"].data_ptr(),
                             d["weff"].data_ptr(), wpre.data_ptr(), wr.data_ptr(), B.ns.data_ptr(), B.lat.data_ptr(),
                             B.logits.data_ptr(), B.ready.data_ptr(), B.ws.data_ptr(), stamps[k].data_ptr(), ng, 0,
                             7, 1, a.pf, 1)

                def chk():
                    return {"ns": errs(B.ns, ref["ns"]), "pre_own": errs(B.lat[:, :NPRE], ref["pre"][:, :NPRE]),
                            "lat_peer_exact": bool(torch.equal(B.lat[:, NPRE:].float(), ref["pre"][:, NPRE:].float())),
                            "logits": errs(B.logits, ref["logits"]),
                            "ready_ok": bool((B.ready[4:4 + 4 * ((M + 7) // 8)] == 7).all()),
                            "truth": truth_errs(ref, B.lat[:, :NPRE], B.logits)}
                one(0)
                torch.cuda.synchronize()
                first = chk()
                gs = torch.cuda.Stream()
                gs.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(gs):
                    one(0)
                torch.cuda.current_stream().wait_stream(gs)
                torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    for k in range(K):
                        one(k)
                for _ in range(a.reps):
                    gr.replay()
                torch.cuda.synchronize()
                e = chk()
                sm = summarize(stamps[K // 4:].cpu(), M)

                row = {"M": M, "ncopy": ncopy, "ng": ng, "pf": a.pf, "opf": a.opf, "K": K, "reps": a.reps, "t": sm,
                       "err_first": first, "err_last": e}
                print(json.dumps(row), flush=True)
                res["rows"].append(row)
                del gr
                del cw, B
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="emu", choices=["emu", "tp8"])
    ap.add_argument("--ckpt", default="/models")
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--M", default="16,32")
    ap.add_argument("--ncopy", default="1,6")
    ap.add_argument("--ng", default="1")
    ap.add_argument("--pf", type=int, default=1)
    ap.add_argument("--opf", type=int, default=0)
    ap.add_argument("--iters", type=int, default=48)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.mode == "emu":
        run_emu(a)
    else:
        raise SystemExit("tp8 mode: see mka_tp8.py")


if __name__ == "__main__":
    main()
