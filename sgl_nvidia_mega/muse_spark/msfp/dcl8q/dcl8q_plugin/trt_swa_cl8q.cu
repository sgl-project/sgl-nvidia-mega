// VENDORED, UNMODIFIED: TRT-LLM t48 swa_cl8q CUDA source (upstream adoption, DATTN-9 12-04).
// From gitlab-master pcastonguay/tekit branch pcastonguay/mso-gb300-t48-best (401e32fd),
// tensorrt_llm/_torch/_experimental/modeling_v2/models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_103__tep8/
// ops/attention/swa_block.py (md5 9626c6ec8d6bdab19d7fe5259c428f12): _CL8X_SRC (up to its first extern "C" __global__) + _CL8F_HELPERS +
// _CL8Q_KERNEL, exactly as d8_cl8q.py built them. CL8_EXACT_EX2 = ex2.approx.ftz.f32, CL8_EXACT_DIV = div.full.f32.
// The sglang-layout glue is applied at build time by kernel.py (patch list GLUE, each edit asserted once).


typedef unsigned short u16; typedef unsigned int u32; typedef unsigned char u8;
typedef unsigned long long u64;

#define D 64
#define PG 32
#ifndef HKV
#define HKV 4  // KV heads per rank (tep4); -DHKV=2 builds tep8
#endif
#define GQ 8
#define R 64
#define S 8
#define PAGES 9
#define KEYS (PAGES * PG)
#define RM (R / S)
#define NPART S
#define WINDOW 2048
#define ROWF 68
#define NT 320
#define NTM 256  // the attention warps 0-7; warps 8-9 prep the step's new keys and values
#define SK_OFF 0                         // K: FP8 [288][64 B]
#define SV_OFF (KEYS * D)                // V: f16 [288][128 B]
#define SQ_OFF (SV_OFF + KEYS * D * 2)   // Q: FP8 [64][64 B]
#define RECV_OFF (SQ_OFF + R * D)
#define SIDS_OFF (RECV_OFF + NPART * RM * ROWF * 4)
#define WID_OFF (SIDS_OFF + 128)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)          // key-half combine scratch [4][36][32] floats
#define BAR_OFF (SCR_OFF + 4 * 36 * 32 * 4)
#define RECV_BYTES (S * RM * 66 * 4)            // 8 senders x 8 rows x (64 O + m + l)
#define NEG_INF __int_as_float(0xff800000)
#ifdef CL8_POS64
typedef long long pos_t;  // int64 position ids (a compile-time variant: a runtime select costs ~2 us here)
#else
typedef int pos_t;
#endif
#ifndef CL8_ABL
#define CL8_ABL 0
#endif
// The QKV projection's output (q, k, v and the gate view) is written by the PDL predecessor while
// this grid already runs. Declared `const __restrict__`, it is data the compiler may treat as
// invariant for the whole kernel: a build with that qualifier loaded the gate through the
// read-only path (LDG.E.CONSTANT) ABOVE griddepcontrol.wait (ACQBULK) and so read the previous
// layer's gate in the engine (GSM8K 2/400). These two pointers therefore carry no __restrict__
// (plain LDG after ACQBULK, checked in the SASS).
#define LDP(p) (*(p))  // a load before the dependency wait
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, 256;" ::: "memory"); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + HKV * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif

__device__ __forceinline__ u32 sm32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ u32 swz(int row, int chunk) { return (u32)(row * 128 + ((chunk ^ (row & 7)) << 4)); }
// 64-byte rows (FP8 tiles): 16-byte chunk XOR (row / 2) % 4, conflict-free for ldmatrix's 8 rows
__device__ __forceinline__ u32 swz8(int row, int chunk) { return (u32)(row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4)); }
__device__ __forceinline__ u32 ex2h2(u32 x) { u32 r; asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x)); return r; }
__device__ __forceinline__ void mma16832(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float f_add(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_mul_ftz(float a, float b) { float r; asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_fma_ftz(float a, float b, float c) { float r; asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
__device__ __forceinline__ float f_rsqrt(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float f_ex2(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ u16 f2bf(float x) { u16 h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
__device__ __forceinline__ float bf2f(u32 h) { return __uint_as_float((h & 0xffffu) << 16); }
__device__ __forceinline__ float bf16r(float x) { return bf2f(f2bf(x)); }
// two fp32 -> two E4M3 bytes, a in the low byte (RN, satfinite)
__device__ __forceinline__ u32 e4m3x2(float a, float b) { u16 r; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(b), "f"(a)); return (u32)r; }
// two E4M3 bytes (low byte first) -> f16x2 (low half first); exact
__device__ __forceinline__ u32 e4m3x2_f16x2(u32 v) { u32 r; u16 h = (u16)v; asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(h)); return r; }
// two fp32 -> f16x2 (lo in the low half)
__device__ __forceinline__ u32 f16x2(float lo, float hi) { u32 r; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
__device__ __forceinline__ void ldsm4(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(u32 a, u32& r0, u32& r1, u32& r2, u32& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#ifdef CL8_EXACT
// CL8_EXACT: the replaced (ONE2 / split) Triton path's operations at each rounding point.
// TRITON_EX2 / TRITON_DIV: the PTX Triton emits for tl.math.exp2 / the fp32 ``/`` of those kernels.
__device__ __forceinline__ float t_ex2(float x) { float r; asm(TRITON_EX2 " %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float t_div(float a, float b) { float r; asm(TRITON_DIV " %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
__device__ __forceinline__ float f_sub(float a, float b) { float r; asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
// two fp32 -> bf16x2 (lo in the low half), RN: tl.Tensor.to(tl.bfloat16)
__device__ __forceinline__ u32 bf16x2(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// two E4M3 bytes (low byte first) -> bf16x2 (low half first); exact (E4M3 -> f16 -> f32 -> bf16, each exact)
__device__ __forceinline__ u32 e4m3x2_bf16x2(u32 v) {
  const u32 h = e4m3x2_f16x2(v);
  float lo, hi;
  asm("{ .reg .f16 a, b; mov.b32 {a, b}, %2; cvt.f32.f16 %0, a; cvt.f32.f16 %1, b; }" : "=f"(lo), "=f"(hi) : "r"(h));
  return bf16x2(lo, hi);
}
__device__ __forceinline__ void mma16816bf(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ void st_async2(u32 addr, float a, float b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" :: "r"(addr), "f"(a), "f"(b), "r"(rbar) : "memory");
}
__device__ __forceinline__ u32 mapa(u32 a, u32 rank) { u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
__device__ __forceinline__ void st_cluster2(u32 addr, float a, float b) {
  asm volatile("st.shared::cluster.v2.f32 [%0], {%1, %2};" :: "r"(addr), "f"(a), "f"(b) : "memory");
}

// preattn_prep's norm (+ scale) and RoPE of one thread's 16 dims (quarter `qt` = lanes 2qt, 2qt+1 of a 64-wide
// head). The head's four quarters are lanes 4k .. 4k+3 of the warp (lane ^ 1, lane ^ 2). y: BF16 values as fp32.
__device__ __forceinline__ void prep16(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                       int rope) {
  float sl[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = f_add(f_mul(x[8 * j], x[8 * j]), f_mul(x[8 * j + 1], x[8 * j + 1]));
#pragma unroll
    for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[8 * j + e], x[8 * j + e]));
    sl[j] = s;
  }
  float u = f_add(sl[0], sl[1]);                                 // lane bit 0
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 1));        // lane bit 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 2));    // lane bit 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 16; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const float c = cs_row[qt * 8 + p], s = cs_row[32 + qt * 8 + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, s)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, s)));
    }
  }
}

__device__ __forceinline__ void load16_bf16(const u16* p, float* x) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + 8 * i);
    x[8 * i + 0] = bf2f(v.x); x[8 * i + 1] = bf2f(v.x >> 16);
    x[8 * i + 2] = bf2f(v.y); x[8 * i + 3] = bf2f(v.y >> 16);
    x[8 * i + 4] = bf2f(v.z); x[8 * i + 5] = bf2f(v.z >> 16);
    x[8 * i + 6] = bf2f(v.w); x[8 * i + 7] = bf2f(v.w >> 16);
  }
}

#ifdef CL8_EXACT
#define CL8_MX_OFF (BAR_OFF + 128)  // the two key halves' row maxima: 4 x 2 x 2 x 32 floats
#endif

// ======== swa_cl8f (cl8_tep8_fast): swa_cl8's exact arithmetic, restructured (every change BITWISE: the same ops on the
// same operands, only which CTA / warp / thread runs them):
//  - the window's cached K/V tiles are loaded before griddepcontrol.wait and staged to SMEM (V as BF16) after it, behind
//    the q load (POSTSTAGE; 0 stages them before the wait);
//  - each CTA preps one token's q rows (8 lanes per row, prep16's op tree; fp32 add commutes) and multicasts the E4M3
//    rows to the cluster (st.async + a Q mbarrier) instead of every CTA prepping all 64 rows;
//  - the step's new K rows on warps 8-9 and V rows on two idle warps, 8 lanes per token;
//  - the two key halves split the combine (4 column tiles each), stage the partials per destination CTA in SMEM and
//    send them with one cp.async.bulk per destination (complete_tx on the peer's mbarrier);
//  - the gate sigmoid is computed before the partials' wait;
//  - QK runs the compiler's emulation of mma.m16n8k32.e4m3 exactly (its SASS: T = HMMA.16816(low halves, 0); T =
//    HMMA.16816(high halves, T); D = C + T), on F16 operands laid out as its F2FP UNPACK_B produces them (K converted
//    before the wait; E4M3 -> F16 is exact for every E4M3 value), and the window mask is the QK accumulators' initial value.
// RS (cl8_tep8_row_split_max_requests): 2 = two clusters per (request, KV head), 4 tokens each (grid 8 x 2 HKV x R):
// the same 288-key partitions and per-warp work, 4 attention warps per CTA, half the partial bytes; one wave to 5
// requests. EARLYDEP (cl8_tep8_early_dependents): launch_dependents at entry instead of after the dependency wait.
#ifndef RS
#define RS 1
#endif
#ifndef EARLYDEP
#define EARLYDEP 0
#endif
#ifndef KF16
#define KF16 1  // QK operands as F16 in the e4m3 mma.sync emulation's exact register layout: the same HMMAs, run natively
#endif
#ifndef QE4
#define QE4 1   // Q stays E4M3 in SMEM / the multicast; unpacked to those F16 registers after ldmatrix
#endif
#ifndef MASKINIT
#define MASKINIT 1  // the window mask as the QK accumulators' initial value (-inf / 0), computed before the wait
#endif
#ifndef POSTSTAGE
#define POSTSTAGE 0  // cached K/V stay in registers across the wait; staged to SMEM after the q load issue (served-style)
#endif
#define TPC (8 / RS)       // tokens per cluster
#define QROWS (64 / RS)    // q rows per CTA
#define NRB (4 / RS)       // 16-row blocks per CTA
#define NAW (2 * NRB)      // attention warps: row block x key half
#define MH (8 / RS)        // heads of one token this CTA merges
#define QPW (RS == 1 ? 0 : NAW)   // first Q-prep warp (MH / 4 of them)
#define VW0 (RS == 1 ? 2 : 6)     // the two V-append warps (K: warps 8-9)
#define QBAR_OFF (BAR_OFF + 16)
#define RECV_BYTES_F (S * MH * ROWF * 4)  // 8 senders x MH rows x ROWF (64 O + m + l + pad)
#undef TSTAMP
#undef TSTAMPM
#ifdef CL8_INSTR
#define TSTAMP(k) do { __syncthreads(); if (tid == 0) { u64 t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); \
    tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#define TSTAMPM(k) do { asm volatile("bar.sync 1, %0;" :: "r"(NAW * 32) : "memory"); if (tid == 0) { u64 t_; \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tbuf[(blockIdx.x + 8 * (blockIdx.y + gridDim.y * blockIdx.z)) * 16 + (k)] = t_; } } while (0)
#else
#define TSTAMP(k) do {} while (0)
#define TSTAMPM(k) do {} while (0)
#endif
__device__ __forceinline__ void prep8(const float* x, float* y, float eps, float scale, const float* cs_row, int qt,
                                      int j, int rope) {
  float s = f_add(f_mul(x[0], x[0]), f_mul(x[1], x[1]));
#pragma unroll
  for (int e = 2; e < 8; ++e) s = f_add(s, f_mul(x[e], x[e]));   // prep16's sl[j]
  float u = f_add(s, __shfl_xor_sync(0xffffffffu, s, 1));         // sl[0] + sl[1]
  float v = f_add(u, __shfl_xor_sync(0xffffffffu, u, 2));         // quarters qt ^ 1
  float total = f_add(v, __shfl_xor_sync(0xffffffffu, v, 4));     // quarters qt ^ 2
  float inv = f_rsqrt(f_add(f_mul(total, 0.015625f), eps));
#pragma unroll
  for (int i = 0; i < 8; ++i) y[i] = bf16r(f_mul(bf16r(f_mul(x[i], inv)), scale));
  if (rope) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float c = cs_row[qt * 8 + 4 * j + p], sn = cs_row[32 + qt * 8 + 4 * j + p];
      const float e = y[2 * p], od = y[2 * p + 1];
      y[2 * p] = bf16r(f_fma_ftz(e, c, f_mul_ftz(-od, sn)));
      y[2 * p + 1] = bf16r(f_fma_ftz(od, c, f_mul_ftz(e, sn)));
    }
  }
}
__device__ __forceinline__ void st_async_u2(u32 addr, u32 a, u32 b, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" :: "r"(addr), "r"(a), "r"(b), "r"(rbar) : "memory");
}


// ======== swa_cl8q (t48loop): swa_cl8f's statements on 4-CTA clusters (grid 4 x HKV x requests). CTA c owns the key
// partitions 2c and 2c + 1 (the 8-CTA build's ranks 2c, 2c + 1: same first page, same 288 keys each) and merges the
// tokens 2c, 2c + 1 (16 rows). Per partition: the same QK (row block x key half warps), max exchange, P, P.V, key-half
// combine and the same partial values; the merge reads the 8 partials in partition order 0..7. Only which CTA / warp
// runs a statement changes, so out and the appended K/V bytes are bitwise those of swa_cl8f.
// PAR 1: warps 0-15 = partition (warp / 8) x swa_cl8f's attention warp (warp % 8); PAR 0: warps 0-7 run partition 0,
// then partition 1. Warps 0-3 prep the q rows of tokens 2c, 2c + 1 (multicast to the 4 CTAs), warps 4-5 append the
// step's V rows, warps 6-7 its K rows (and, before the wait, the page ids and RoPE rows). Each partition's partials are
// staged on its own K region (dead after its QK) and sent with one bulk copy per destination CTA.
#ifndef PAR
#define PAR 1
#endif
#define NAWT (PAR ? 16 : 8)
#define NTQ (NAWT * 32)
#define PPC 2
#define QM 16
#define PREPW 6
#define VWQ 4
#define NLD (PAR ? 1 : PPC)
#define NPAR (PAR ? 2 : 1)
#if KF16
#define KROWB 128
#else
#define KROWB 64
#endif
#define KPART (KEYS * KROWB)
#undef SV_OFF
#undef SQ_OFF
#undef RECV_OFF
#undef WID_OFF
#undef CS_OFF
#undef SCR_OFF
#undef BAR_OFF
#undef QBAR_OFF
#undef CL8_MX_OFF
#define SV_OFF (PPC * KPART)
#define SQ_OFF (SV_OFF + PPC * KEYS * 128)
#define RECV_OFF (SQ_OFF + 64 * (KF16 && !QE4 ? 128 : 64))
#define WID_OFF (RECV_OFF + NPART * QM * ROWF * 4)
#define CS_OFF (WID_OFF + 128)
#define SCR_OFF (CS_OFF + 8 * 64 * 4)
#define BAR_OFF (SCR_OFF + NPAR * 4 * 36 * 32 * 4)
#define QBAR_OFF (BAR_OFF + 16)
#define CL8_MX_OFF (BAR_OFF + 128)
#define CL8Q_SMEM (CL8_MX_OFF + NPAR * 2048)
#define RECV_BYTES_Q (NPART * QM * ROWF * 4)
static_assert(4 * QM * ROWF * 4 <= KPART, "partial staging fits a partition's K region");
__device__ __forceinline__ void mbar_wait0q(u32 bar) {
  u32 done = 0;
  while (!done) {
    asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}"
                 : "=r"(done) : "r"(bar) : "memory");
  }
}
// one cached chunk (rb value) of partition pp into SMEM: K (f16 permuted or FP8) / V (BF16); keys of the step skipped
__device__ __forceinline__ void cl8q_stage(u8* smem, uint4 v, int pp, int i, int ltid, int key0, int past, int L) {
  const int c = i * 256 + ltid, pl = c >> 7, w = c & 127, kv = pl / PAGES, p = pl % PAGES;
  const int krow = (pp * PAGES + p) * PG + (w >> 2), part = w & 3;
  const int key = key0 + krow;
  if (key >= past && key < L) return;
  if (kv == 0) {
#if KF16
    const int kk = part >> 1, b = part & 1;
    *reinterpret_cast<uint4*>(smem + swz(krow, 4 * kk + b)) =
        make_uint4(e4m3x2_f16x2(v.x), e4m3x2_f16x2(v.y), e4m3x2_f16x2(v.z), e4m3x2_f16x2(v.w));
    *reinterpret_cast<uint4*>(smem + swz(krow, 4 * kk + 2 + b)) =
        make_uint4(e4m3x2_f16x2(v.x >> 16), e4m3x2_f16x2(v.y >> 16), e4m3x2_f16x2(v.z >> 16), e4m3x2_f16x2(v.w >> 16));
#else
    *reinterpret_cast<uint4*>(smem + swz8(krow, part)) = v;
#endif
  } else {
    uint4 a, b;
    a.x = e4m3x2_bf16x2(v.x); a.y = e4m3x2_bf16x2(v.x >> 16); a.z = e4m3x2_bf16x2(v.y); a.w = e4m3x2_bf16x2(v.y >> 16);
    b.x = e4m3x2_bf16x2(v.z); b.y = e4m3x2_bf16x2(v.z >> 16); b.z = e4m3x2_bf16x2(v.w); b.w = e4m3x2_bf16x2(v.w >> 16);
    *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part)) = a;
    *reinterpret_cast<uint4*>(smem + SV_OFF + swz(krow, 2 * part + 1)) = b;
  }
}
extern "C" __global__ void __launch_bounds__(NTQ, 1)
swa_cl8q(const u16* qkv, long long qkv_stride, u8* __restrict__ pool, const int* __restrict__ bt,
         long long bt_req_stride, long long bt_kv_stride, const int* __restrict__ seq_lens,
         const float* __restrict__ kv_scale, const float* __restrict__ cos_sin, const pos_t* __restrict__ positions,
         float prep_eps, float q_scale, float sm_scale_log2, u16* __restrict__ out, long long out_stride,
         const u16* gate, long long gate_tok_stride, long long gate_head_stride, float gate_eps,
         int M, int q_stride, int k_col0, int v_col0, int rope, int pdl, u64* tbuf) {
  extern __shared__ __align__(128) u8 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ltid = tid & 255;
  const int crank = blockIdx.x, h = blockIdx.y, req = blockIdx.z;
  (void)tbuf;
  if (EARLYDEP && pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");

  // ---------------- before the dependency wait: graph inputs and older cache bytes only
  const int L = LDP(seq_lens + req);
  const int past = L - M;
  int lo = past - (WINDOW - 1);
  if (lo < 0) lo = 0;
  const int first_page = (lo >> 5) + crank * (PPC * PAGES);  // partition pp: pages first_page + 9 pp ..
  const int key0 = first_page * PG;
  const float scale = LDP(kv_scale);
  const float sb = bf16r(scale);
  const float dequant = t_div(1.0f, scale);
  const float qk_scale = f_mul(f_mul(sm_scale_log2, dequant), dequant);
  int* wpid = reinterpret_cast<int*>(smem + WID_OFF);
  float* cs = reinterpret_cast<float*>(smem + CS_OFF);
  const int* btr = bt + (long long)req * bt_req_stride;
  const int ntok = max(0, min(M, 8));
  if (tid == 0) {
    const u32 bar = sm32(smem + BAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(bar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(RECV_BYTES_Q) : "memory");
    const u32 qbar = sm32(smem + QBAR_OFF);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(qbar) : "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(qbar), "r"(ntok * (KF16 && !QE4 ? 1024 : 512)) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  uint4 rb[NLD][9];
#pragma unroll
  for (int q = 0; q < NLD; ++q) {
    const int pp = PAR ? (tid >> 8) : q;
    int pids[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int pl = 2 * i + (ltid >> 7), kv = pl / PAGES, p = pl % PAGES, page = first_page + pp * PAGES + p;
      pids[i] = (page * PG < past) ? LDP(btr + kv * bt_kv_stride + page) : -1;
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const int c = i * 256 + ltid, pl = c >> 7, w = c & 127, p = pl % PAGES;
      const int key = (first_page + pp * PAGES + p) * PG + (w >> 2);
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (pids[i] >= 0 && key < past)
        v = LDP(reinterpret_cast<const uint4*>(pool + ((long long)pids[i] * HKV + h) * (PG * D) + w * 16));
      rb[q][i] = v;
    }
  }
#if !POSTSTAGE
#pragma unroll
  for (int q = 0; q < NLD; ++q)
#pragma unroll
    for (int i = 0; i < 9; ++i) cl8q_stage(smem, rb[q][i], PAR ? (tid >> 8) : q, i, ltid, key0, past, L);
#endif
  if (tid < 256) {  // Q rows of tokens >= M are zero
    const int row = tid >> 2, qt = tid & 3;
#if KF16 && !QE4
    if ((row >> 3) >= M) {
      *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt)) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(smem + SQ_OFF + swz(row, 2 * qt + 1)) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    if ((row >> 3) >= M) *reinterpret_cast<uint4*>(smem + SQ_OFF + swz8(row, qt)) = make_uint4(0u, 0u, 0u, 0u);
#endif
  }
  if (warp == PREPW || warp == PREPW + 1) {  // the new rows' page ids (this CTA's 18 pages) and the step's RoPE rows
    const int u = tid - PREPW * 32;
    if (u < 16) {
      const int t = u >> 1, kv = u & 1, pos = past + t, page = pos >> 5;
      int pid = -1;
      if (t < M && page >= first_page && page < first_page + PPC * PAGES) pid = LDP(btr + kv * bt_kv_stride + page);
      wpid[2 * t + kv] = pid;
    }
    if (rope) {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int i = k * 64 + u, t = i >> 6, c = i & 63;
        float v = 0.f;
        if (t < M) v = LDP(cos_sin + (long long)LDP(positions + req * M + t) * 64 + c);
        cs[i] = v;
      }
    }
  }
  // ---------------- the dependency wait: the QKV projection (q, k, v and the gate) from here on
  if (pdl) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (!EARLYDEP) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  __syncthreads();
  // gates of the merge rows: row r = (token 2c + r / 8, head r % 8); PAR: warp r, else warps r % 8 (rows warp, warp + 8)
#define NMR (PAR ? 1 : 2)
  float gv[NMR][2];
#pragma unroll
  for (int k = 0; k < NMR; ++k) {
    const int r = PAR ? warp : warp + 8 * k, mt = 2 * crank + (r >> 3);
    gv[k][0] = gv[k][1] = 0.f;
    if (mt < M) {
      const u32 g2 = *reinterpret_cast<const u32*>(gate + (long long)(req * M + mt) * gate_tok_stride +
                                                   (long long)(h * GQ + (r & 7)) * gate_head_stride + 2 * lane);
      gv[k][0] = bf2f(g2); gv[k][1] = bf2f(g2 >> 16);
    }
  }
  // q rows of tokens 2c, 2c + 1 (warps 0-3: 8 lanes per row), multicast as E4M3 to the 4 CTAs at row token * 8 + head
  const int qu = tid, qr = (qu >> 3) & 15, qtok = 2 * crank + (qr >> 3);
  const bool qwarp = warp < 4 && qtok < M;
#if POSTSTAGE
  uint4 qv = make_uint4(0u, 0u, 0u, 0u);
  if (qwarp) {
    const int qt = (qu >> 1) & 3, j = qu & 1, qh = h * GQ + (qr & 7);
    qv = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + qtok) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
  }
#pragma unroll
  for (int q = 0; q < NLD; ++q)
#pragma unroll
    for (int i = 0; i < 9; ++i) cl8q_stage(smem, rb[q][i], PAR ? (tid >> 8) : q, i, ltid, key0, past, L);
#endif
  if (qwarp) {
    const int qt = (qu >> 1) & 3, j = qu & 1, head = qr & 7, qh = h * GQ + head;
    float x[8], y[8];
    {
#if POSTSTAGE
      const uint4 v = qv;
      (void)qh;
#else
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + qtok) * qkv_stride + (long long)qh * q_stride + qt * 16 + 8 * j);
#endif
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    }
    prep8(x, y, prep_eps, q_scale, cs + qtok * 64, qt, j, rope);
    u32 q8[2];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const float a = bf16r(f_mul(y[2 * p], sb)), b = bf16r(f_mul(y[2 * p + 1], sb));
      const u32 e = e4m3x2(a, b);
      if (p & 1) q8[p >> 1] |= e << 16; else q8[p >> 1] = e;
    }
    const u32 qbar = sm32(smem + QBAR_OFF);
    const int qrow = qtok * 8 + head;
#if KF16 && !QE4
    const int kk = qt >> 1, b = qt & 1;
    const u32 dlo = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + b) + 8 * j);
    const u32 dhi = sm32(smem + SQ_OFF + swz(qrow, 4 * kk + 2 + b) + 8 * j);
    const u32 l0 = e4m3x2_f16x2(q8[0]), l1 = e4m3x2_f16x2(q8[1]), h0 = e4m3x2_f16x2(q8[0] >> 16), h1 = e4m3x2_f16x2(q8[1] >> 16);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      st_async_u2(mapa(dlo, c), l0, l1, mapa(qbar, c));
      st_async_u2(mapa(dhi, c), h0, h1, mapa(qbar, c));
    }
#else
    const u32 dst = sm32(smem + SQ_OFF + swz8(qrow, qt) + 8 * j);
#pragma unroll
    for (int c = 0; c < 4; ++c) st_async_u2(mapa(dst, c), q8[0], q8[1], mapa(qbar, c));
#endif
  }
  // the step's keys (warps 6-7) and values (warps 4-5) on this CTA's 18 pages, 8 lanes per token (8 dims)
  if ((warp == PREPW || warp == PREPW + 1 || warp == VWQ || warp == VWQ + 1) && (wpid[0] >= 0 || wpid[2 * (M - 1)] >= 0)) {
    const int kvsel = warp < PREPW, t = ((warp & 1) << 2) + (lane >> 3), qt = (lane >> 1) & 3, j = lane & 1;
    const int pid = (t < M) ? wpid[2 * t + kvsel] : -1;
    float x[8], y[8];
    if (pid >= 0) {
      const uint4 v = *reinterpret_cast<const uint4*>(qkv + (long long)(req * M + t) * qkv_stride + (kvsel ? v_col0 : k_col0) + h * D + qt * 16 + 8 * j);
      x[0] = bf2f(v.x); x[1] = bf2f(v.x >> 16); x[2] = bf2f(v.y); x[3] = bf2f(v.y >> 16);
      x[4] = bf2f(v.z); x[5] = bf2f(v.z >> 16); x[6] = bf2f(v.w); x[7] = bf2f(v.w >> 16);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] = 0.f;
    }
    if (!kvsel) prep8(x, y, prep_eps, 1.0f, cs + (t < M ? t : 0) * 64, qt, j, rope);  // keys (warp-uniform branch)
    if (pid >= 0) {
      u32 e8[2], w[4];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float a = bf16r(f_mul(kvsel ? x[2 * p] : y[2 * p], sb));
        const float b = bf16r(f_mul(kvsel ? x[2 * p + 1] : y[2 * p + 1], sb));
        const u32 e = e4m3x2(a, b);
        if (p & 1) e8[p >> 1] |= e << 16; else e8[p >> 1] = e;
        w[p] = e4m3x2_bf16x2(e);
      }
      const int pos = past + t;
      u8* dst = pool + ((long long)pid * HKV + h) * (PG * D) + (pos & 31) * D + qt * 16 + 8 * j;
      *reinterpret_cast<uint2*>(dst) = make_uint2(e8[0], e8[1]);
      const int row = pos - key0;  // 0 .. 575: partition row * + 288 pp
      if (kvsel == 0) {
#if KF16
        const int kk = qt >> 1, b = qt & 1;
        *reinterpret_cast<uint2*>(smem + swz(row, 4 * kk + b) + 8 * j) = make_uint2(e4m3x2_f16x2(e8[0]), e4m3x2_f16x2(e8[1]));
        *reinterpret_cast<uint2*>(smem + swz(row, 4 * kk + 2 + b) + 8 * j) =
            make_uint2(e4m3x2_f16x2(e8[0] >> 16), e4m3x2_f16x2(e8[1] >> 16));
#else
        *reinterpret_cast<uint2*>(smem + swz8(row, qt) + 8 * j) = make_uint2(e8[0], e8[1]);
#endif
      } else {
        *reinterpret_cast<uint4*>(smem + SV_OFF + swz(row, 2 * qt + j)) = make_uint4(w[0], w[1], w[2], w[3]);
      }
    }
  }
  __syncthreads();
  if (ntok > 0) mbar_wait0q(sm32(smem + QBAR_OFF));

  // ======== attention: partition pp (keys key0 + 288 pp ..), swa_cl8f's warp aw = row block x key half
  const int g = lane >> 2, c4 = lane & 3, mi = lane >> 3, rin = lane & 7;  // codespell:ignore
  const int aw = warp & 7, rbk = aw & 3, kh = aw >> 2;
  const int pp_lo = PAR ? (warp >> 3) : 0, pp_hi = PAR ? (warp >> 3) + 1 : PPC;
#if KF16 && QE4
  u32 qa[2][2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rbk * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      u32 w[4];
      ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), w[0], w[1], w[2], w[3]);
#pragma unroll
      for (int f = 0; f < 4; ++f) { qa[kk][0][f] = e4m3x2_f16x2(w[f]); qa[kk][1][f] = e4m3x2_f16x2(w[f] >> 16); }
    }
  }
#elif KF16
  u32 qa[2][2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rbk * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk)
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
        ldsm4(sq + swz(row, 4 * kk + 2 * hh + (mi >> 1)), qa[kk][hh][0], qa[kk][hh][1], qa[kk][hh][2], qa[kk][hh][3]);
  }
#else
  u32 qa[2][4];
  {
    const u32 sq = sm32(smem + SQ_OFF);
    const int row = rbk * 16 + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) ldsm4(sq + swz8(row, 2 * kk + (mi >> 1)), qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
  }
#endif
  const int t_lo = 2 * rbk, t_hi = t_lo + 1;
  const int qp_lo = past + t_lo, qp_hi = past + t_hi;
  const int jlo_lo = max(lo, qp_lo - WINDOW + 1), jhi_lo = t_lo < M ? qp_lo : -1;
  const int jlo_hi = max(lo, qp_hi - WINDOW + 1), jhi_hi = t_hi < M ? qp_hi : -1;
#if !PAR
#pragma unroll 1
#endif
  for (int pp = pp_lo; pp < pp_hi; ++pp) {
    const int barid = PAR ? 1 + pp : 1;
    const int prow = pp * KEYS + kh * 144;  // this warp's first key row in the CTA's 576
    const int kbase = key0 + prow;
    // the QK accumulators start at -inf for keys outside the row's range, else 0 (swa_cl8f's MASKINIT values)
    float sa[18][4];
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kbase + 8 * n + 2 * c4 + e;
        sa[n][e] = ((unsigned)(j - jlo_lo) > (unsigned)(jhi_lo - jlo_lo)) ? NEG_INF : 0.f;
        sa[n][2 + e] = ((unsigned)(j - jlo_hi) > (unsigned)(jhi_hi - jlo_hi)) ? NEG_INF : 0.f;
      }
    }
    {
      const u32 sk = sm32(smem);
#if KF16
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int n = 0; n < 18; n += 2) {
          const int krow = prow + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
          u32 l0, l1, l2, l3, h0, h1, h2, h3;
          ldsm4(sk + swz(krow, 4 * kk + (mi & 1)), l0, l1, l2, l3);
          ldsm4(sk + swz(krow, 4 * kk + 2 + (mi & 1)), h0, h1, h2, h3);
          float t0[4] = {0.f, 0.f, 0.f, 0.f}, t1[4] = {0.f, 0.f, 0.f, 0.f};
          mma16816(t0, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l0, l1);
          mma16816(t1, qa[kk][0][0], qa[kk][0][1], qa[kk][0][2], qa[kk][0][3], l2, l3);
          mma16816(t0, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h0, h1);
          mma16816(t1, qa[kk][1][0], qa[kk][1][1], qa[kk][1][2], qa[kk][1][3], h2, h3);
#pragma unroll
          for (int i = 0; i < 4; ++i) { sa[n][i] = f_add(sa[n][i], t0[i]); sa[n + 1][i] = f_add(sa[n + 1][i], t1[i]); }
        }
      }
#else
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int n = 0; n < 18; n += 2) {
          const int krow = prow + 8 * (n + (mi >> 1)) + rin;  // codespell:ignore
          u32 b0, b1, b2, b3;
          ldsm4(sk + swz8(krow, 2 * kk + (mi & 1)), b0, b1, b2, b3);
          mma16832(sa[n], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
          mma16832(sa[n + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
        }
      }
#endif
    }
    float m_lo = NEG_INF, m_hi = NEG_INF;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float a = f_mul(sa[n][e], qk_scale), b = f_mul(sa[n][2 + e], qk_scale);
        sa[n][e] = a; sa[n][2 + e] = b;
        m_lo = fmaxf(m_lo, a); m_hi = fmaxf(m_hi, b);
      }
    }
    m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 1)); m_lo = fmaxf(m_lo, __shfl_xor_sync(0xffffffffu, m_lo, 2));
    m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 1)); m_hi = fmaxf(m_hi, __shfl_xor_sync(0xffffffffu, m_hi, 2));
    {
      float* mx = reinterpret_cast<float*>(smem + CL8_MX_OFF + (PAR ? pp * 2048 : 0));
      mx[((rbk * 2 + kh) * 2) * 32 + lane] = m_lo;
      mx[((rbk * 2 + kh) * 2 + 1) * 32 + lane] = m_hi;
      asm volatile("bar.sync %0, 256;" :: "r"(barid) : "memory");
      m_lo = fmaxf(m_lo, mx[((rbk * 2 + (kh ^ 1)) * 2) * 32 + lane]);
      m_hi = fmaxf(m_hi, mx[((rbk * 2 + (kh ^ 1)) * 2 + 1) * 32 + lane]);
    }
    m_lo = fmaxf(m_lo, -1.0e30f);
    m_hi = fmaxf(m_hi, -1.0e30f);
    u32 pl[18], ph[18];
    float l_lo = 0.f, l_hi = 0.f;
#pragma unroll
    for (int n = 0; n < 18; ++n) {
      const float p0 = t_ex2(f_sub(sa[n][0], m_lo)), p1 = t_ex2(f_sub(sa[n][1], m_lo));
      const float p2 = t_ex2(f_sub(sa[n][2], m_hi)), p3 = t_ex2(f_sub(sa[n][3], m_hi));
      l_lo = f_add(f_add(l_lo, p0), p1);
      l_hi = f_add(f_add(l_hi, p2), p3);
      pl[n] = bf16x2(p0, p1);
      ph[n] = bf16x2(p2, p3);
    }
    l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 1)); l_lo = f_add(l_lo, __shfl_xor_sync(0xffffffffu, l_lo, 2));
    l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 1)); l_hi = f_add(l_hi, __shfl_xor_sync(0xffffffffu, l_hi, 2));
    float oa[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) oa[n][0] = oa[n][1] = oa[n][2] = oa[n][3] = 0.f;
    {
      const u32 sv = sm32(smem + SV_OFF);
#pragma unroll
      for (int kk = 0; kk < 9; ++kk) {
        const u32 a0 = pl[2 * kk], a1 = ph[2 * kk], a2 = pl[2 * kk + 1], a3 = ph[2 * kk + 1];
        const int vrow = prow + 16 * kk + (mi & 1) * 8 + rin;  // codespell:ignore
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          u32 b0, b1, b2, b3;
          ldsm4t(sv + swz(vrow, 2 * q + (mi >> 1)), b0, b1, b2, b3);
          mma16816bf(oa[2 * q], a0, a1, a2, a3, b0, b1);
          mma16816bf(oa[2 * q + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    // key halves combine (each half 4 of the 8 column tiles), stage per destination CTA on this partition's K region
    float* scr = reinterpret_cast<float*>(smem + SCR_OFF + (PAR ? pp * (4 * 36 * 32 * 4) : 0)) + rbk * 36 * 32 + lane;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      if ((n < 4) == (kh == 1)) {
#pragma unroll
        for (int e = 0; e < 4; ++e) scr[(4 * n + e) * 32] = oa[n][e];
      }
    }
    scr[(kh == 1 ? 34 : 32) * 32] = l_lo; scr[(kh == 1 ? 35 : 33) * 32] = l_hi;
    asm volatile("bar.sync %0, 256;" :: "r"(barid) : "memory");
    {
      float* recv = reinterpret_cast<float*>(smem + RECV_OFF);
      const u32 bar = sm32(smem + BAR_OFF);
      float o[4][4];
      if (kh == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(oa[i][e], scr[(4 * i + e) * 32]), dequant);
        }
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
          for (int e = 0; e < 4; ++e) o[i][e] = f_mul(f_add(scr[(4 * (i + 4) + e) * 32], oa[i + 4][e]), dequant);
        }
      }
      // row block rbk = tokens 2 rbk, 2 rbk + 1 -> CTA rbk, rows g / 8 + g
      float* stg = reinterpret_cast<float*>(smem + pp * KPART);
      float* s_lo = stg + (rbk * QM + g) * ROWF;
      float* s_hi = stg + (rbk * QM + 8 + g) * ROWF;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int col = 8 * (kh * 4 + i) + 2 * c4;
        *reinterpret_cast<float2*>(s_lo + col) = make_float2(o[i][0], o[i][1]);
        *reinterpret_cast<float2*>(s_hi + col) = make_float2(o[i][2], o[i][3]);
      }
      if (kh == 0 && c4 == 0) {
        const float L_lo = f_add(l_lo, scr[34 * 32]), L_hi = f_add(l_hi, scr[35 * 32]);
        *reinterpret_cast<float2*>(s_lo + 64) = make_float2(m_lo, L_lo);
        *reinterpret_cast<float2*>(s_hi + 64) = make_float2(m_hi, L_hi);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("bar.sync %0, 256;" :: "r"(barid) : "memory");
      if (kh == 0 && lane == 0 && 2 * rbk < M) {  // destination CTA rbk: its 16 rows -> its recv slot (partition)
        const u32 src = sm32(stg + rbk * QM * ROWF);
        const u32 dst = mapa(sm32(recv + (2 * crank + pp) * QM * ROWF), rbk), mb = mapa(bar, rbk);
        asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "r"(src), "r"(QM * ROWF * 4), "r"(mb) : "memory");
      }
    }
  }
  // ---------------- merge (token 2c + r / 8, head r % 8) once its 8 partials (partition order 0..7) have landed
#pragma unroll
  for (int k = 0; k < NMR; ++k) {
    const int r = PAR ? warp : warp + 8 * k, mt = 2 * crank + (r >> 3), hd = r & 7;
    if (mt < M) {
      const float sg0 = bf16r(1.f / (1.f + __expf(-gv[k][0]))), sg1 = bf16r(1.f / (1.f + __expf(-gv[k][1])));
      mbar_wait0q(sm32(smem + BAR_OFF));
      const float* recv = reinterpret_cast<const float*>(smem + RECV_OFF);
      float ms[NPART], ls[NPART], mmax = NEG_INF;
#pragma unroll
      for (int s = 0; s < NPART; ++s) {
        const float2 ml = *reinterpret_cast<const float2*>(recv + (s * QM + r) * ROWF + 64);
        ms[s] = ml.x; ls[s] = ml.y;
        mmax = fmaxf(mmax, ms[s]);
      }
      float den = 0.f, n0 = 0.f, n1 = 0.f;
#pragma unroll
      for (int s = 0; s < NPART; ++s) {
        const float w = ls[s] > 0.f ? t_ex2(f_sub(ms[s], mmax)) : 0.f;
        den = f_add(den, f_mul(w, ls[s]));
        const float2 o = *reinterpret_cast<const float2*>(recv + (s * QM + r) * ROWF + 2 * lane);
        n0 = f_add(n0, f_mul(o.x, w)); n1 = f_add(n1, f_mul(o.y, w));
      }
      const float a0 = bf16r(t_div(n0, den)), a1 = bf16r(t_div(n1, den));
      float sq = a0 * a0 + a1 * a1;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
      const float inv = f_rsqrt(sq * 0.015625f + gate_eps);
      const float r0 = bf16r(a0 * inv) * sg0;
      const float r1 = bf16r(a1 * inv) * sg1;
      *reinterpret_cast<u32*>(out + (long long)(req * M + mt) * out_stride + (h * GQ + hd) * D + 2 * lane) =
          (u32)f2bf(r0) | ((u32)f2bf(r1) << 16);
    }
  }
}
