// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// The DeepSeek-V4.1 indexer's candidate consumer ("Reindex" layer) at decode, in one
// cluster launch: the bf16 logits of a row's published blocks and their top-k, written
// as pool slots into SGLang's selection buffer. It replaces
//   deep_gemm.fp8_fp4_paged_sparse_mqa_logits   (sparse_logits)
//   + topk_bf16_small_kernel                    (topk_transform_sparse)
// and reproduces both:
//
// - Logits: per 128-key tile, the two K-64 MXF4 block32 MMAs DeepGEMM issues (the keys
//   as UMMA M, the row's 32 heads as N; an accumulator element does not depend on the
//   tiling), then DeepGEMM's head sum: cvt.rn.relu.bf16x2, two bf16 fma chains over
//   heads 4i,4i+1 and 4i+2,4i+3, hadd2, hadd.
// - Top-k: topk_bf16_small's selection (the k-th value in its "distorted" bf16 order,
//   float compares in the census). Its choice among the elements equal to that value
//   and its output order depend on warp arrival; this kernel writes the outcome of
//   in-order arrival: ascending columns, and in the 512-thread slice holding the last
//   admitted equal element, that slice's highest equal columns (its eq_mask keeps the
//   high bits).
//
// Grid (cluster, rows), cluster (cluster, 1, 1), 256 threads. CTA r of row b scores
// columns [r * W, r * W + W) of the row (W = RS_TILES * 128), RS_TILES tiles of 16
// published blocks of 8 keys: warp 4 issues all MMAs immediately while the other warps
// gather tiles (TMA for keys, 16B vectorized loads for their scales), and warps 0-3
// read the accumulators. The select runs two radix rounds over the cluster exchanging
// 16-bit histograms via st.async, overlapping TMEM deallocation, logit preloads, and
// prefix histogram sums with cluster DSMEM flight times.
//
// PDL: the keys and their scales are read after the grid-dependency wait. With
// `inputs_before_wait`, the published blocks, lengths, query and weights are read
// before it (the caller's contract: no kernel this one may overlap writes them). With
// `trigger_after_write`, the dependents launch once the selection is written and fenced,
// so one that reads it before its own wait sees it (in a captured graph a stream join is
// a programmatic edge too); without, they launch just before it is written.
//
// Variant macros: RS_CLUSTER (CTAs per row), RS_TILES (tiles per CTA) and
// RS_SMEM_BYTES (the launcher's dynamic shared memory).

#if !defined(RS_CLUSTER) || !defined(RS_TILES) || !defined(RS_SMEM_BYTES)
#error "reindex_select.cu: the launcher passes RS_CLUSTER, RS_TILES and RS_SMEM_BYTES"
#endif

#if defined(__CUDACC_RTC__)
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef signed int int32_t;
typedef unsigned long long uint64_t;
typedef signed long long int64_t;
typedef struct __align__(64) {
  uint64_t opaque[16];
} CUtensorMap;
#else
#include <cstdint>
#include <cuda.h>
#endif

#include <cuda_bf16.h>

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWarps = kThreads / 32;
constexpr uint32_t kCluster = RS_CLUSTER;
constexpr uint32_t kTiles = RS_TILES;
constexpr uint32_t kSlots = 6;  // TMEM accumulator ring
constexpr uint32_t kHeads = 32;
constexpr uint32_t kKeyBytes = 64;  // 128 e2m1 values
constexpr uint32_t kTileKeys = 128;
constexpr uint32_t kBlockKeys = 8;
constexpr uint32_t kTileBlocks = kTileKeys / kBlockKeys;
constexpr uint32_t kCols = kTiles * kTileKeys;  // columns per CTA
constexpr uint32_t kBlocks = kCols / kBlockKeys;
constexpr uint32_t kPerThread = kCols / kThreads;  // contiguous columns per thread
constexpr uint32_t kBins = 256;
constexpr uint32_t kHistGroups = kBins / 8;  // 32 uint4s = 512 bytes (uint16_t[256])
// topk_bf16_small: 512 threads of up to 4 vectors of 8 scores
constexpr uint32_t kStockThreads = 512;
constexpr uint32_t kTmemCols = 256;
constexpr uint32_t kSfkCol = kSlots * kHeads;
constexpr uint32_t kSfqCol = kSfkCol + kTiles * 4;
static_assert(kTiles == kWarps, "expected 8 tiles per CTA");
static_assert(kPerThread == 4, "8-byte logits loads");
static_assert(kSfqCol + 4 <= kTmemCols, "TMEM columns");
static_assert(kCluster >= 2 && kThreads == kCluster * 16, "16 lanes per source CTA");

// Instruction descriptor of kind::mxf4 block32: E2M1 x E2M1 -> F32, UE8M0 scales,
// M 128, N 32, both K-major; the scale ids go in bits 4-5 (B) and 29-30 (A)
constexpr uint32_t kInstrDesc =
    (1u << 7) | (1u << 10) | ((kHeads >> 3) << 17) | (1u << 23) | ((kTileKeys >> 4) << 24);

struct Smem {
  alignas(1024) uint8_t k[kTiles][kTileKeys * kKeyBytes];  // SW64 K-major
  alignas(512) uint8_t q[kHeads * kKeyBytes];               // SW64 K-major
  alignas(16) uint32_t sf_k[kTiles][kTileKeys];             // UTCCP 32x128b order
  alignas(16) uint32_t sf_q[128];
  alignas(16) uint16_t logits[kCols];                       // raw bf16
  alignas(16) int32_t blocks[kBlocks];
  alignas(16) __nv_bfloat162 w2[kHeads / 2];
  alignas(16) uint32_t hist_local[2][kBins];
  alignas(16) uint16_t hist[2][kCluster][kBins];  // [round][source CTA], st.async
  alignas(16) uint4 counts[kCluster];             // zero-pivot fallback (above, equal)
  uint32_t above0[kCluster];                      // round-0 bins > hi per source CTA
  uint32_t above[kCluster];                       // total elements above pivot per source CTA
  uint32_t equal[kCluster];                       // elements equal to pivot per source CTA
  uint32_t scan[kWarps];
  uint32_t pivot[2];
  alignas(16) uint32_t ranks[4];  // (A, T, U) from the CTA holding the last equal
  alignas(8) uint64_t round_full[4];
  uint64_t tile_full[kTiles];
  uint64_t mma_done[kTiles];
  uint64_t slot_free[kSlots];
  uint32_t tmem_base;
};
static_assert(sizeof(Smem) <= RS_SMEM_BYTES, "the launcher's dynamic shared memory");

__device__ __forceinline__ uint32_t smem_addr(void const* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}

__device__ __forceinline__ void cluster_arrive() {
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
}
__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

__device__ __forceinline__ uint32_t remote_addr(void const* local, uint32_t const rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(smem_addr(local)), "r"(rank));
  return r;
}

__device__ __forceinline__ void st_async4(uint32_t const addr, uint4 const v, uint32_t const bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(addr),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar)
               : "memory");
}

__device__ __forceinline__ void cp_async16(void* dst, void const* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async4(void* dst, void const* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(smem_addr(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void fence_proxy_async() {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t const count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t const bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(bar)), "r"(bytes)
               : "memory");
}

__device__ __forceinline__ void mbar_wait_cluster(uint64_t* bar, uint32_t const phase) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(smem_addr(bar)),
      "r"(phase)
      : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t const phase) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
      "@!p bra WAIT_%=;\n\t}" ::"r"(smem_addr(bar)),
      "r"(phase)
      : "memory");
}

// One published block: 8 rows of 64 bytes, landing 64B-swizzled
__device__ __forceinline__ void tma_block(void* dst, CUtensorMap const* map, int32_t const token, int32_t const page,
                                          uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], "
      "[%5];" ::"r"(smem_addr(dst)),
      "l"(map), "r"(0), "r"(token), "r"(page), "r"(smem_addr(bar))
      : "memory");
}

__device__ __forceinline__ void tc_after_sync() { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void tc_before_sync() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }

// UMMA shared-memory descriptor (SM100 version 1)
__device__ __forceinline__ uint64_t smem_desc(void const* p, uint32_t const sbo, uint32_t const layout) {
  return static_cast<uint64_t>((smem_addr(p) >> 4) & 0x3FFF) | (static_cast<uint64_t>(sbo >> 4) << 32) |
         (1ull << 46) | (static_cast<uint64_t>(layout) << 61);
}
constexpr uint32_t kSwizzleNone = 0;
constexpr uint32_t kSwizzle64B = 4;

__device__ __forceinline__ void utccp_32x128b(uint32_t const tmem, uint64_t const desc) {
  asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;" ::"r"(tmem), "l"(desc) : "memory");
}

__device__ __forceinline__ void mma_mxf4(uint32_t const d, uint64_t const a, uint64_t const b, uint32_t const idesc,
                                         uint32_t const acc, uint32_t const sfa, uint32_t const sfb) {
  asm volatile(
      "{\n\t.reg .pred p;\n\t"
      "setp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%5], [%6], p;\n\t}" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc), "r"(sfa), "r"(sfb)
      : "memory");
}

__device__ __forceinline__ void mma_commit(uint64_t* bar) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(smem_addr(bar))
               : "memory");
}

// two adjacent accumulators: columns [taddr, taddr + 64)
__device__ __forceinline__ void tmem_ld64(uint32_t const taddr, float (&v)[64]) {
  uint32_t r[64];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x64.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
      "%15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, "
      "%37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, "
      "%59, %60, %61, %62, %63}, [%64];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
        "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
        "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
        "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]),
        "=r"(r[32]), "=r"(r[33]), "=r"(r[34]), "=r"(r[35]), "=r"(r[36]), "=r"(r[37]), "=r"(r[38]), "=r"(r[39]),
        "=r"(r[40]), "=r"(r[41]), "=r"(r[42]), "=r"(r[43]), "=r"(r[44]), "=r"(r[45]), "=r"(r[46]), "=r"(r[47]),
        "=r"(r[48]), "=r"(r[49]), "=r"(r[50]), "=r"(r[51]), "=r"(r[52]), "=r"(r[53]), "=r"(r[54]), "=r"(r[55]),
        "=r"(r[56]), "=r"(r[57]), "=r"(r[58]), "=r"(r[59]), "=r"(r[60]), "=r"(r[61]), "=r"(r[62]), "=r"(r[63])
      : "r"(taddr));
  asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
  for (int32_t i = 0; i < 64; ++i) v[i] = __uint_as_float(r[i]);
}

// DeepGEMM's ptx::cvt_relu_bf16x2_f32: x in the low half
__device__ __forceinline__ __nv_bfloat162 cvt_relu_bf16x2(float const x, float const y) {
  uint32_t packed;
  asm volatile("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(y), "f"(x));
  return *reinterpret_cast<__nv_bfloat162*>(&packed);
}

// topk_bf16_small's value order: negatives below positives, -0 below +0
__device__ __forceinline__ uint32_t distort(uint32_t const raw) {
  return raw ^ ((raw & 0x8000u) ? 0xFFFFu : 0x8000u);
}
__device__ __forceinline__ uint32_t undistort(uint32_t const key) {
  return (key & 0x8000u) ? (key ^ 0x8000u) : (~key & 0xFFFFu);
}
__device__ __forceinline__ float bf16_bits_to_float(uint32_t const raw) { return __uint_as_float(raw << 16); }

// Exclusive prefix over the block in thread order; *total gets the sum
__device__ __forceinline__ uint32_t block_exclusive_scan(uint32_t const v, uint32_t* scratch, uint32_t* total) {
  uint32_t const lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  uint32_t inc = v;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    uint32_t const t = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= o) inc += t;
  }
  if (lane == 31) scratch[warp] = inc;
  __syncthreads();
  uint32_t before = 0, sum = 0;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    uint32_t const s = scratch[w];
    before += w < warp ? s : 0;
    sum += s;
  }
  *total = sum;
  return before + inc - v;
}

__device__ __forceinline__ void radix_send(Smem& s, uint32_t const round, uint32_t const me) {
  uint32_t const tid = threadIdx.x;
  uint32_t const warp = tid >> 5;
  uint32_t const lane = tid & 31u;
  __syncthreads();  // hist_local[round]
  s.hist[round][me][tid] = static_cast<uint16_t>(s.hist_local[round][tid]);
  __syncwarp();
  uint32_t const g = (warp << 2) + (lane >> 3);
  uint32_t const sub = lane & 7u;
  uint4 const val = reinterpret_cast<uint4 const*>(s.hist[round][me])[g];
  uint32_t const dst0 = sub + (sub >= me ? 1u : 0u);
  st_async4(remote_addr(&s.hist[round][me][8u * g], dst0), val, remote_addr(&s.round_full[round], dst0));
  if (sub < (kCluster - 1u - 8u)) {
    uint32_t const d1 = sub + 8u;
    uint32_t const dst1 = d1 + (d1 >= me ? 1u : 0u);
    st_async4(remote_addr(&s.hist[round][me][8u * g], dst1), val, remote_addr(&s.round_full[round], dst1));
  }
}

__device__ __forceinline__ void radix_finish(Smem& s, uint32_t const round, uint32_t const k) {
  uint32_t const tid = threadIdx.x;
  mbar_wait_cluster(&s.round_full[round], 0);
  uint32_t count = 0;
#pragma unroll
  for (uint32_t r = 0; r < kCluster; ++r) count += s.hist[round][r][tid];
  uint32_t total;
  uint32_t const below = block_exclusive_scan(count, s.scan, &total);
  uint32_t const at_or_above = total - below;
  uint32_t const above = at_or_above - count;
  if (at_or_above >= k && above < k) s.pivot[round] = tid | ((k - above) << 8);
  __syncthreads();
}

// Sum bins strictly above `thresh` in `h` (uint16_t[256]) across 16 threads (j = 0..15).
__device__ __forceinline__ uint32_t sum_bins_above(uint16_t const* h, uint32_t const thresh, uint32_t const j) {
  uint32_t acc = 0;
#pragma unroll
  for (uint32_t seg = 0; seg < 2u; ++seg) {
    uint32_t const base_bin = seg * 128u + j * 8u;
    if (base_bin + 7u > thresh) {
      uint4 const v = *reinterpret_cast<uint4 const*>(h + base_bin);
      uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (uint32_t p = 0; p < 4u; ++p) {
        uint32_t const b0 = base_bin + 2u * p;
        if (b0 > thresh) acc += w[p] & 0xFFFFu;
        if (b0 + 1u > thresh) acc += w[p] >> 16;
      }
    }
  }
#pragma unroll
  for (uint32_t o = 8; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  return acc;
}

__device__ __forceinline__ uint32_t issue_tile_tma(Smem& s, uint32_t const tile, uint32_t const lane,
                                                   CUtensorMap const& k_map, int32_t const page_shift,
                                                   int32_t const valid_blocks) {
  uint64_t* full = &s.tile_full[tile];
  uint32_t const in_page_mask = (1u << page_shift) - 1u;
  int32_t const blk_idx = static_cast<int32_t>(tile * kTileBlocks + (lane & (kTileBlocks - 1u)));
  int32_t const mine = (blk_idx < valid_blocks) ? s.blocks[blk_idx] : -1;
  if (lane < kTileBlocks && mine >= 0) {
    tma_block(&s.k[tile][lane * kBlockKeys * kKeyBytes], &k_map,
              static_cast<int32_t>((mine & in_page_mask) * kBlockKeys), mine >> page_shift, full);
  }
  return static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, lane < kTileBlocks && mine >= 0)));
}

__device__ __forceinline__ uint4 load_tile_sf(Smem const& s, uint32_t const tile, uint32_t const lane,
                                              uint8_t const* __restrict__ kv, int64_t const page_bytes,
                                              int32_t const page_tokens, int32_t const page_shift,
                                              int32_t const valid_blocks, bool& valid_out) {
  uint32_t const in_page_mask = (1u << page_shift) - 1u;
  int32_t const blk_idx = static_cast<int32_t>(tile * kTileBlocks + (lane >> 1));
  int32_t const sf_phys = (blk_idx < valid_blocks) ? s.blocks[blk_idx] : -1;
  valid_out = sf_phys >= 0;
  if (!valid_out) return make_uint4(0u, 0u, 0u, 0u);
  uint8_t const* page = kv + static_cast<uint64_t>(sf_phys >> page_shift) * page_bytes;
  uint32_t const token0 = (sf_phys & in_page_mask) * kBlockKeys + ((lane & 1u) << 2);
  return *reinterpret_cast<uint4 const*>(
      page + static_cast<uint64_t>(page_tokens) * kKeyBytes + static_cast<uint64_t>(token0) * 4u);
}

__device__ __forceinline__ void store_tile_sf_and_arrive(Smem& s, uint32_t const tile, uint32_t const lane,
                                                         uint4 const v, bool const valid, uint32_t const loaded) {
  if (valid) {
    uint32_t const col = lane >> 3;
    uint32_t const row0 = (lane & 7u) << 2;
    s.sf_k[tile][(row0 + 0u) * 4u + col] = v.x;
    s.sf_k[tile][(row0 + 1u) * 4u + col] = v.y;
    s.sf_k[tile][(row0 + 2u) * 4u + col] = v.z;
    s.sf_k[tile][(row0 + 3u) * 4u + col] = v.w;
  }
  fence_proxy_async();
  __syncwarp();
  if (lane == 0) mbar_arrive_expect_tx(&s.tile_full[tile], loaded * kBlockKeys * kKeyBytes);
}

__device__ __forceinline__ void gather_tile(Smem& s, uint32_t const tile, uint32_t const lane,
                                            CUtensorMap const& k_map, uint8_t const* __restrict__ kv,
                                            int64_t const page_bytes, int32_t const page_tokens,
                                            int32_t const page_shift, int32_t const valid_blocks) {
  uint32_t const loaded = issue_tile_tma(s, tile, lane, k_map, page_shift, valid_blocks);
  bool sf_valid = false;
  uint4 const v = load_tile_sf(s, tile, lane, kv, page_bytes, page_tokens, page_shift, valid_blocks, sf_valid);
  store_tile_sf_and_arrive(s, tile, lane, v, sf_valid, loaded);
}

}  // namespace

extern "C" __global__ __launch_bounds__(kThreads, 1) void dsv41_reindex_select(
    __grid_constant__ CUtensorMap const k_map, uint8_t const* __restrict__ kv, int64_t const page_bytes,
    int32_t const page_tokens, int32_t const page_shift, uint8_t const* __restrict__ q,
    uint32_t const* __restrict__ q_sf, void const* __restrict__ weights, int32_t const weights_bf16,
    int32_t const* __restrict__ blocks, int64_t const blocks_stride, int32_t const* __restrict__ valid_lens,
    int32_t* __restrict__ out, int64_t const out_stride, int32_t const topk, uint16_t* __restrict__ logits_out,
    int64_t const logits_stride, int32_t const inputs_before_wait, int32_t const trigger_after_write) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  Smem& s = *reinterpret_cast<Smem*>(smem_raw);
  uint32_t const tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  uint32_t const me = cluster_rank();
  uint32_t const row = blockIdx.y;
  uint32_t const col0 = me * kCols;
  uint32_t const k = static_cast<uint32_t>(topk);

  int32_t const* row_blocks = blocks + row * blocks_stride;
  int32_t* row_out = out + row * out_stride;
  uint8_t const* q_row = q + static_cast<uint64_t>(row) * kHeads * kKeyBytes;

  auto const issue_inputs = [&]() {
    if (tid < kHeads * 4u) {
      uint32_t const h = tid >> 2, part = tid & 3u;
      cp_async16(s.q + h * kKeyBytes + ((part ^ ((h >> 1) & 3u)) << 4), q_row + h * kKeyBytes + (part << 4));
    }
    if (tid < kHeads) cp_async4(&s.sf_q[tid * 4u], q_sf + row * kHeads + tid);
    if (tid < kBlocks) s.blocks[tid] = row_blocks[me * kBlocks + tid];
    if (tid < kHeads / 2u) {
      if (weights_bf16) {
        s.w2[tid] = reinterpret_cast<__nv_bfloat162 const*>(weights)[row * (kHeads / 2u) + tid];
      } else {
        float2 const f = reinterpret_cast<float2 const*>(weights)[row * (kHeads / 2u) + tid];
        s.w2[tid] = __halves2bfloat162(__float2bfloat16_rn(f.x), __float2bfloat16_rn(f.y));
      }
    }
  };

  // Run TMEM alloc (warp 5), mbarrier init (warp 4), and input fetches (warps 0-3)
  // concurrently from t = 0 without serializing on valid_lens first.
  if (warp == 5u) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(smem_addr(&s.tmem_base)),
                 "r"(kTmemCols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  } else if (warp == 4u && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" ::"l"(&k_map) : "memory");
#pragma unroll
    for (uint32_t t = 0; t < kTiles; ++t) {
      mbar_init(&s.tile_full[t], 1);
      mbar_init(&s.mma_done[t], 1);
    }
#pragma unroll
    for (uint32_t t = 0; t < kSlots; ++t) mbar_init(&s.slot_free[t], 128);
#pragma unroll
    for (uint32_t r = 0; r < 4; ++r) mbar_init(&s.round_full[r], 1);
    mbar_arrive_expect_tx(&s.round_full[0], (kCluster - 1u) * kHistGroups * 16u);
    mbar_arrive_expect_tx(&s.round_full[1], (kCluster - 1u) * kHistGroups * 16u);
    mbar_arrive_expect_tx(&s.round_full[2], 16u);
    mbar_arrive_expect_tx(&s.round_full[3], kCluster * 16u);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  uint32_t len = 0;
  if (inputs_before_wait) {
    issue_inputs();
    len = static_cast<uint32_t>(valid_lens[row]);
  }
  s.hist_local[0][tid] = 0u;
  s.hist_local[1][tid] = 0u;
  if (tid < 128u && (tid & 3u) != 0u) s.sf_q[tid] = 0u;
  cluster_arrive();

  if (inputs_before_wait) {
    asm volatile("cp.async.wait_all;" ::: "memory");
    fence_proxy_async();
  }
  tc_before_sync();
  __syncthreads();
  tc_after_sync();
  uint32_t const tmem = s.tmem_base;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (!inputs_before_wait) {
    issue_inputs();
    len = static_cast<uint32_t>(valid_lens[row]);
    asm volatile("cp.async.wait_all;" ::: "memory");
    fence_proxy_async();
    __syncthreads();
  }

  if (len <= k) {
    for (uint32_t t = me * kThreads + tid; t < k; t += kCluster * kThreads) {
      row_out[t] = t < len ? (row_blocks[t >> 3] << 3) | static_cast<int32_t>(t & 7u) : -1;
    }
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    cluster_wait();
    __syncthreads();
    if (warp == 5u) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols));
    return;
  }

  __nv_bfloat162 w2[kHeads / 2u];
  if (warp < 4u) {
#pragma unroll
    for (uint32_t i = 0; i < kHeads / 2u; ++i) w2[i] = s.w2[i];
  }

  int32_t const valid_blocks =
      static_cast<int32_t>((len + kBlockKeys - 1u) / kBlockKeys) - static_cast<int32_t>(me * kBlocks);

  // ---- gather + MMA + epilogue: warp 4 runs MMA immediately, others gather ----
  if (warp == 4u) {
    if (lane == 0) {
      tc_after_sync();
      utccp_32x128b(tmem + kSfqCol, smem_desc(s.sf_q, 128, kSwizzleNone));
      uint64_t const q_desc = smem_desc(s.q, 8 * kKeyBytes, kSwizzle64B);
#pragma unroll 1
      for (uint32_t tile = 0; tile < kTiles; ++tile) {
        uint32_t const slot = tile % kSlots;
        mbar_wait(&s.tile_full[tile], 0);
        if (tile >= kSlots) mbar_wait(&s.slot_free[slot], 0);
        tc_after_sync();
        utccp_32x128b(tmem + kSfkCol + tile * 4u, smem_desc(s.sf_k[tile], 128, kSwizzleNone));
        uint64_t const k_desc = smem_desc(s.k[tile], 8 * kKeyBytes, kSwizzle64B);
#pragma unroll
        for (uint32_t kk = 0; kk < 2u; ++kk) {
          uint32_t const sf_id = kk * 2u;
          mma_mxf4(tmem + slot * kHeads, k_desc + kk * 2u, q_desc + kk * 2u,
                   kInstrDesc | (sf_id << 4) | (sf_id << 29), kk, tmem + kSfkCol + tile * 4u, tmem + kSfqCol);
        }
        mma_commit(&s.mma_done[tile]);
      }
    }
  } else if (warp < 4u) {
    gather_tile(s, warp, lane, k_map, kv, page_bytes, page_tokens, page_shift, valid_blocks);
#pragma unroll 1
    for (uint32_t pair = 0; pair < kTiles; pair += 2u) {
      uint32_t const slot = pair % kSlots;
      mbar_wait(&s.mma_done[pair + 1u], 0);
      tc_after_sync();
      float acc[64];
      tmem_ld64(tmem + ((warp * 32u) << 16) + slot * kHeads, acc);
      tc_before_sync();
      if (pair + kSlots < kTiles) {
        mbar_arrive(&s.slot_free[slot]);
        mbar_arrive(&s.slot_free[slot + 1u]);
      }
#pragma unroll
      for (uint32_t half = 0; half < 2u; ++half) {
        float const* a = acc + half * kHeads;
        __nv_bfloat162 sum0 = __floats2bfloat162_rn(0.0f, 0.0f);
        __nv_bfloat162 sum1 = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
        for (uint32_t h = 0; h < kHeads; h += 4u) {
          sum0 = __hfma2(cvt_relu_bf16x2(a[h], a[h + 1u]), w2[h / 2u], sum0);
          sum1 = __hfma2(cvt_relu_bf16x2(a[h + 2u], a[h + 3u]), w2[h / 2u + 1u], sum1);
        }
        __nv_bfloat162 const sum = __hadd2_rn(sum0, sum1);
        __nv_bfloat16 const reduced = __hadd_rn(sum.x, sum.y);
        uint32_t const col = (pair + half) * kTileKeys + warp * 32u + lane;
        uint16_t const raw = *reinterpret_cast<uint16_t const*>(&reduced);
        s.logits[col] = raw;
        if (col0 + col < len) {
          atomicAdd(&s.hist_local[0][distort(raw) >> 8], 1u);
          if (logits_out != nullptr) logits_out[row * logits_stride + col0 + col] = raw;
        }
      }
    }
  } else if (warp == 5u) {
    uint32_t const loaded4 = issue_tile_tma(s, 4u, lane, k_map, page_shift, valid_blocks);
    uint32_t const loaded5 = issue_tile_tma(s, 5u, lane, k_map, page_shift, valid_blocks);
    bool valid4 = false, valid5 = false;
    uint4 const v4 = load_tile_sf(s, 4u, lane, kv, page_bytes, page_tokens, page_shift, valid_blocks, valid4);
    uint4 const v5 = load_tile_sf(s, 5u, lane, kv, page_bytes, page_tokens, page_shift, valid_blocks, valid5);
    store_tile_sf_and_arrive(s, 4u, lane, v4, valid4, loaded4);
    store_tile_sf_and_arrive(s, 5u, lane, v5, valid5, loaded5);
  } else if (warp == 6u) {
    gather_tile(s, 6u, lane, k_map, kv, page_bytes, page_tokens, page_shift, valid_blocks);
  } else {
    gather_tile(s, 7u, lane, k_map, kv, page_bytes, page_tokens, page_shift, valid_blocks);
  }
  tc_before_sync();

  // ---- top-k: two radix rounds overlapped with local work ----
  cluster_wait();
  radix_send(s, 0, me);
  // Overlap TMEM dealloc and logit preloads with round-0 DSMEM flight.
  if (warp == 5u) {
    tc_after_sync();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem), "r"(kTmemCols));
  }
  uint32_t const first = tid * kPerThread;
  uint32_t raw[kPerThread], dkey[kPerThread];
  bool valid[kPerThread];
  {
    uint2 const two = *reinterpret_cast<uint2 const*>(&s.logits[first]);
    raw[0] = two.x & 0xFFFFu;
    raw[1] = two.x >> 16;
    raw[2] = two.y & 0xFFFFu;
    raw[3] = two.y >> 16;
#pragma unroll
    for (uint32_t i = 0; i < kPerThread; ++i) {
      valid[i] = col0 + first + i < len;
      dkey[i] = distort(raw[i]);
    }
  }
  radix_finish(s, 0, k);

  uint32_t const hi = s.pivot[0] & 0xFFu, k2 = s.pivot[0] >> 8;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    if (valid[i] && (dkey[i] >> 8) == hi) atomicAdd(&s.hist_local[1][dkey[i] & 0xFFu], 1u);
  }
  radix_send(s, 1, me);
  // Overlap round-0 per-source above-hi sums with round-1 DSMEM flight.
  {
    uint32_t const r = tid >> 4, j = tid & 15u;
    uint32_t const a0 = sum_bins_above(s.hist[0][r], hi, j);
    if (j == 0) s.above0[r] = a0;
  }
  radix_finish(s, 1, k2);

  uint32_t const lo = s.pivot[1] & 0xFFu;
  uint32_t const pivot_raw = undistort((hi << 8) | lo);
  float const pivot = bf16_bits_to_float(pivot_raw);

  // Local census and warp inclusive prefix
  uint32_t gt_bits = 0, eq_bits = 0;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    float const x = bf16_bits_to_float(raw[i]);
    gt_bits |= (valid[i] && x > pivot) ? (1u << i) : 0u;
    eq_bits |= (valid[i] && x == pivot) ? (1u << i) : 0u;
  }
  uint32_t const packed = (static_cast<uint32_t>(__popc(gt_bits)) << 16) | static_cast<uint32_t>(__popc(eq_bits));
  uint32_t packed_inc = packed;
#pragma unroll
  for (uint32_t o = 1; o < 32; o <<= 1) {
    uint32_t const t = __shfl_up_sync(0xFFFFFFFFu, packed_inc, o);
    if (lane >= o) packed_inc += t;
  }
  if (lane == 31) s.scan[warp] = packed_inc;
  __syncthreads();

  uint32_t packed_before = packed_inc - packed;
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) packed_before += w < warp ? s.scan[w] : 0u;

  bool const zero_pivot = (pivot_raw == 0x0000u || pivot_raw == 0x8000u);
  uint32_t above_before = 0, eq_total = 0, eq_before = 0, eq_take = 0, holder = 0;
  uint32_t ra = 0, rt = 0, ru = 0;

  if (!zero_pivot) {
    // s.hist[1][r][lo] and eq_take = s.pivot[1] >> 8 are already known: launch
    // holder's ranks st.async FIRST, then overlap round-1 above sums with its flight!
    eq_take = s.pivot[1] >> 8;
    uint32_t const target = eq_take - 1u;
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      uint32_t const eq = s.hist[1][r][lo];
      if (r < me) eq_before += eq;
      eq_total += eq;
      holder += (eq_total <= target) ? 1u : 0u;
    }
    uint32_t const eq_rank0 = eq_before + (packed_before & 0xFFFFu);
    if (eq_take < eq_total && holder == me) {
      uint32_t const my_eq = static_cast<uint32_t>(__popc(eq_bits));
      bool const owns = (target >= eq_rank0 && target < eq_rank0 + my_eq);
      uint32_t const owner_mask = __ballot_sync(0xFFFFFFFFu, owns);
      if (owner_mask != 0u) {
        uint32_t const owner_lane = static_cast<uint32_t>(__ffs(owner_mask) - 1);
        uint32_t cstar = 0u, s0 = 0u, s1 = 0u;
        if (owns) {
          uint32_t bits = eq_bits;
          for (uint32_t m = target - eq_rank0; m > 0u; --m) bits &= bits - 1u;
          cstar = col0 + first + static_cast<uint32_t>(__ffs(bits) - 1);
          uint32_t const vecs = (len + 7u) / 8u;
          uint32_t const per = vecs / kStockThreads;
          uint32_t const extra = vecs % kStockThreads;
          uint32_t const v = cstar / 8u;
          uint32_t start, count;
          if (v < extra * (per + 1u)) {
            start = v / (per + 1u) * (per + 1u);
            count = per + 1u;
          } else {
            start = extra * (per + 1u) + (v - extra * (per + 1u)) / per * per;
            count = per;
          }
          s0 = start * 8u;
          s1 = min((start + count) * 8u, len);
        }
        cstar = __shfl_sync(0xFFFFFFFFu, cstar, owner_lane);
        s0 = __shfl_sync(0xFFFFFFFFu, s0, owner_lane);
        s1 = __shfl_sync(0xFFFFFFFFu, s1, owner_lane);
        uint32_t const c = s0 + lane;
        bool is_eq = false;
        if (c < s1) {
          uint16_t raw_c;
          if (c < col0) {
            uint32_t const raddr = remote_addr(&s.logits[c - (col0 - kCols)], me - 1u);
            asm volatile("ld.shared::cluster.u16 %0, [%1];" : "=h"(raw_c) : "r"(raddr));
          } else if (c >= col0 + kCols) {
            uint32_t const raddr = remote_addr(&s.logits[c - (col0 + kCols)], me + 1u);
            asm volatile("ld.shared::cluster.u16 %0, [%1];" : "=h"(raw_c) : "r"(raddr));
          } else {
            raw_c = s.logits[c - col0];
          }
          is_eq = bf16_bits_to_float(raw_c) == pivot;
        }
        uint32_t const in_slice = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, is_eq)));
        uint32_t const below = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, is_eq && c < cstar)));
        uint32_t const a = target - below, u = a + in_slice;
        if (lane < kCluster) {
          st_async4(remote_addr(s.ranks, lane), make_uint4(a, u - (eq_take - a), u, 0u),
                    remote_addr(&s.round_full[2], lane));
        }
      }
    }
    // Overlap round-1 above-lo sum with s.ranks DSMEM flight.
    {
      uint32_t const r = tid >> 4, j = tid & 15u;
      uint32_t const a1 = sum_bins_above(s.hist[1][r], lo, j);
      if (j == 0) s.above[r] = s.above0[r] + a1;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      if (r < me) above_before += s.above[r];
    }
    if (eq_take < eq_total) {
      mbar_wait_cluster(&s.round_full[2], 0);
      ra = s.ranks[0];
      rt = s.ranks[1];
      ru = s.ranks[2];
    } else {
      ra = eq_total;
      rt = eq_total;
      ru = eq_total;
    }
  } else {
    // Rare zero-pivot path (+0 / -0 share float equality).
    if (tid < kCluster) {
      uint32_t tot_gt = 0, tot_eq = 0;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) {
        tot_gt += s.scan[w] >> 16;
        tot_eq += s.scan[w] & 0xFFFFu;
      }
      st_async4(remote_addr(&s.counts[me], tid), make_uint4(tot_gt, tot_eq, 0u, 0u),
                remote_addr(&s.round_full[3], tid));
    }
    mbar_wait_cluster(&s.round_full[3], 0);
    if (tid < kCluster) {
      s.above[tid] = s.counts[tid].x;
      s.equal[tid] = s.counts[tid].y;
    }
    __syncthreads();
    uint32_t above_all = 0;
#pragma unroll
    for (uint32_t r = 0; r < kCluster; ++r) {
      uint32_t const ab = s.above[r];
      uint32_t const eq = s.equal[r];
      above_all += ab;
      if (r < me) {
        above_before += ab;
        eq_before += eq;
      }
      eq_total += eq;
    }
    eq_take = k - above_all;
    uint32_t const eq_rank0 = eq_before + (packed_before & 0xFFFFu);
    if (eq_take < eq_total) {
      uint32_t const target = eq_take - 1u;
      uint32_t running = 0;
#pragma unroll
      for (uint32_t r = 0; r < kCluster; ++r) {
        running += s.equal[r];
        holder += (running <= target) ? 1u : 0u;
      }
      if (holder == me) {
        uint32_t const my_eq = static_cast<uint32_t>(__popc(eq_bits));
        bool const owns = (target >= eq_rank0 && target < eq_rank0 + my_eq);
        uint32_t const owner_mask = __ballot_sync(0xFFFFFFFFu, owns);
        if (owner_mask != 0u) {
          uint32_t const owner_lane = static_cast<uint32_t>(__ffs(owner_mask) - 1);
          uint32_t cstar = 0u, s0 = 0u, s1 = 0u;
          if (owns) {
            uint32_t bits = eq_bits;
            for (uint32_t m = target - eq_rank0; m > 0u; --m) bits &= bits - 1u;
            cstar = col0 + first + static_cast<uint32_t>(__ffs(bits) - 1);
            uint32_t const vecs = (len + 7u) / 8u;
            uint32_t const per = vecs / kStockThreads;
            uint32_t const extra = vecs % kStockThreads;
            uint32_t const v = cstar / 8u;
            uint32_t start, count;
            if (v < extra * (per + 1u)) {
              start = v / (per + 1u) * (per + 1u);
              count = per + 1u;
            } else {
              start = extra * (per + 1u) + (v - extra * (per + 1u)) / per * per;
              count = per;
            }
            s0 = start * 8u;
            s1 = min((start + count) * 8u, len);
          }
          cstar = __shfl_sync(0xFFFFFFFFu, cstar, owner_lane);
          s0 = __shfl_sync(0xFFFFFFFFu, s0, owner_lane);
          s1 = __shfl_sync(0xFFFFFFFFu, s1, owner_lane);
          uint32_t const c = s0 + lane;
          bool is_eq = false;
          if (c < s1) {
            uint16_t raw_c;
            if (c < col0) {
              uint32_t const raddr = remote_addr(&s.logits[c - (col0 - kCols)], me - 1u);
              asm volatile("ld.shared::cluster.u16 %0, [%1];" : "=h"(raw_c) : "r"(raddr));
            } else if (c >= col0 + kCols) {
              uint32_t const raddr = remote_addr(&s.logits[c - (col0 + kCols)], me + 1u);
              asm volatile("ld.shared::cluster.u16 %0, [%1];" : "=h"(raw_c) : "r"(raddr));
            } else {
              raw_c = s.logits[c - col0];
            }
            is_eq = bf16_bits_to_float(raw_c) == pivot;
          }
          uint32_t const in_slice = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, is_eq)));
          uint32_t const below = static_cast<uint32_t>(__popc(__ballot_sync(0xFFFFFFFFu, is_eq && c < cstar)));
          uint32_t const a = target - below, u = a + in_slice;
          if (lane < kCluster) {
            st_async4(remote_addr(s.ranks, lane), make_uint4(a, u - (eq_take - a), u, 0u),
                      remote_addr(&s.round_full[2], lane));
          }
        }
      }
      mbar_wait_cluster(&s.round_full[2], 0);
      ra = s.ranks[0];
      rt = s.ranks[1];
      ru = s.ranks[2];
    } else {
      ra = eq_total;
      rt = eq_total;
      ru = eq_total;
    }
  }

  uint32_t eq_rank = eq_before + (packed_before & 0xFFFFu);
  auto const taken_below = [&](uint32_t const rank) -> uint32_t {
    return min(rank, ra) + (min(rank, ru) > rt ? min(rank, ru) - rt : 0u);
  };
  uint32_t pos = above_before + (packed_before >> 16) + taken_below(eq_rank);
  uint32_t take_bits = gt_bits;
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    if ((eq_bits >> i) & 1u) {
      if (eq_rank < ra || (eq_rank >= rt && eq_rank < ru)) take_bits |= 1u << i;
      ++eq_rank;
    }
  }
  if (!trigger_after_write) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#pragma unroll
  for (uint32_t i = 0; i < kPerThread; ++i) {
    if ((take_bits >> i) & 1u) {
      uint32_t const local = first + i;
      int32_t const slot = (s.blocks[local / kBlockKeys] << 3) | static_cast<int32_t>(local & 7u);
      asm volatile("st.global.wt.s32 [%0], %1;" ::"l"(row_out + pos), "r"(slot) : "memory");
      ++pos;
    }
  }
  if (trigger_after_write) {
    if (take_bits != 0u) __threadfence();
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
}
