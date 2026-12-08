// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Adapted from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM),
// deep_gemm/include/deep_gemm/legacy/impls/sm100_mqa_logits.cuh (sm100_mqa_logits_core_impl,
// sm100_paged_mqa_logits) and deep_gemm/legacy/scheduler/sm100_paged_mqa_logits.cuh
// (SM100PagedMQALogitsScheduler) as SGLang's 2026-11-10 nightly ships them; modified by
// NVIDIA (one Q block of all of a request's rows, SPLIT_KV=128 with 192 threads, 1 math
// warpgroup + 2-stage TMEM double buffering, 64-col wide TMEM loads, EVICT_LAST Q /
// EVICT_FIRST KV TMA, direct single-request scheduling, PDL trigger, and the paged MXFP4
// path only). Its license:
//
//   MIT License
//
//   Copyright (c) 2025 DeepSeek
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.
//
// DeepGEMM's paged MXFP4 MQA logits with bf16 weights and logits (no clean, grouped rows,
// 2D context lengths), bit for bit: one Q block of Q6_ROWS rows (UMMA_N = rows * heads),
// SPLIT_KV = 128, 192 threads/CTA (1 math warpgroup + 2 specialized warps) and 2-stage
// double-buffered TMEM with 64-column wide TMEM loads.
#include <cstdint>

#include <deep_gemm/legacy/impls/sm100_mqa_logits.cuh>

#if !defined(Q6_ROWS) || !defined(Q6_PAGE_KV) || !defined(Q6_KV_STAGES)
#error "define Q6_ROWS, Q6_PAGE_KV and Q6_KV_STAGES"
#endif

namespace deep_gemm::legacy::dsv41 {

// SM100PagedMQALogitsScheduler parameterized on BLOCK_Q and SPLIT_KV.
// For a single request (batch == 1), partitions 128-token splits directly across gridDim.x
// CTAs; for multi-request batches, maps DeepGEMM's 256-token schedule_meta into SPLIT_KV splits.
template <uint32_t kNextN, uint32_t BLOCK_Q_, uint32_t SPLIT_KV, uint32_t PAGE_KV, uint32_t kSplitsPerChunk>
struct PagedScheduler {
    static constexpr bool kIsPaged = true;
    static constexpr bool kIsVarlenLayout = false;
    static constexpr bool kIsContextLens2DLayout = true;
    static constexpr uint32_t kTokensPerRequest = kNextN;
    static constexpr bool kHasPartialBlock = true;
    static constexpr uint32_t kPageKV = PAGE_KV;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    static constexpr uint32_t BLOCK_Q = BLOCK_Q_;
    static constexpr uint32_t kMetaScale = 256u / SPLIT_KV;
    static_assert(256u % SPLIT_KV == 0u, "SPLIT_KV must divide DeepGEMM's 256-token metadata split");

    using Info = sched::RequestInfo<kNextN, true, false, BLOCK_Q, SPLIT_KV, PAGE_KV>;

    uint32_t const* context_lens;
    uint32_t const* block_table;
    uint32_t block_table_stride;
    uint32_t num_q_tokens_total;

    Info cur;
    uint32_t cur_kv_split_base;
    uint32_t cur_q_block_in_request;
    uint32_t end_q_token_idx;
    uint32_t end_kv_split_idx;
    bool done;

    uint32_t cur_block_table_row;
    uint32_t cur_q_block_token_base;
    uint32_t cur_num_block_tokens;
    uint32_t cur_request_num_kv_pages;

    CUTLASS_DEVICE PagedScheduler(uint32_t const& sm_idx,
                                  uint32_t const* context_lens,
                                  uint32_t const* schedule_meta,
                                  uint32_t const* block_table,
                                  uint32_t const& block_table_stride,
                                  uint32_t const& num_q_tokens_total) {
        this->context_lens = context_lens;
        this->block_table = block_table;
        this->block_table_stride = block_table_stride;
        this->num_q_tokens_total = num_q_tokens_total;

        cur_q_block_in_request = 0u;
        if (num_q_tokens_total == kNextN) {
            cur = Info::from_q_token(0u, num_q_tokens_total, context_lens, nullptr);
            uint32_t const total_splits = cur.num_kv_splits;
            uint32_t const num_ctas = gridDim.x;
            uint32_t const base = total_splits / num_ctas;
            uint32_t const rem = total_splits % num_ctas;
            cur_kv_split_base = sm_idx * base + cute::min(sm_idx, rem);
            end_kv_split_idx = cur_kv_split_base + base + (sm_idx < rem ? 1u : 0u);
            end_q_token_idx = 0u;
            done = (cur_kv_split_base >= end_kv_split_idx);
        } else {
            auto const start = reinterpret_cast<uint2 const*>(schedule_meta)[sm_idx];
            auto const end = reinterpret_cast<uint2 const*>(schedule_meta)[sm_idx + 1u];
            end_q_token_idx = end.x;
            end_kv_split_idx = end.y * kMetaScale;
            cur_kv_split_base = start.y * kMetaScale;
            done = (start.x >= num_q_tokens_total) or
                   (start.x == end_q_token_idx and start.y >= end.y);
            if (not done) {
                cur = Info::from_q_token(start.x, num_q_tokens_total, context_lens, nullptr);
            }
        }

        cur_block_table_row = 0u;
        cur_q_block_token_base = 0u;
        cur_num_block_tokens = 1u;
        cur_request_num_kv_pages = 0u;
    }

    CUTLASS_DEVICE uint32_t get_cur_kv_split_upper() const {
        return (cur.q_token_start == end_q_token_idx)
                   ? cute::min(end_kv_split_idx, cur.num_kv_splits)
                   : cur.num_kv_splits;
    }

    template <bool kIsCompressedLogits = false>
    CUTLASS_DEVICE bool next_q_block(uint32_t& q_block_idx, uint32_t& kv_split_base, uint32_t& num_kv_splits,
                                     uint32_t* = nullptr, uint32_t* = nullptr) {
        q_block_idx = 0u;
        if (done) {
            return false;
        }

        uint32_t const upper = get_cur_kv_split_upper();
        cur_block_table_row = cur.get_block_table_row();
        uint32_t q_block_token_offset, q_block_num_tokens;
        cur.get_q_block_span(cur_q_block_in_request, q_block_token_offset, q_block_num_tokens);
        cur_q_block_token_base = cur.q_token_start + q_block_token_offset;
        cur_num_block_tokens = q_block_num_tokens;
        cur_request_num_kv_pages = cur.num_kv_pages;
        kv_split_base = cur_kv_split_base;
        uint32_t const remaining = upper - cur_kv_split_base;
        num_kv_splits = (cur.num_q_blocks == 1u)
                            ? remaining
                            : (remaining < kSplitsPerChunk ? remaining : kSplitsPerChunk);

        ++cur_q_block_in_request;
        if (cur_q_block_in_request == cur.num_q_blocks) {
            cur_q_block_in_request = 0u;
            cur_kv_split_base += num_kv_splits;
            if (cur_kv_split_base >= upper) {
                if (cur.q_token_start == end_q_token_idx) {
                    done = true;
                } else {
                    uint32_t const next_q_token = cur.q_token_start + cur.num_q_tokens;
                    cur_kv_split_base = 0u;
                    if (next_q_token >= num_q_tokens_total) {
                        done = true;
                    } else {
                        cur = Info::from_q_token(next_q_token, num_q_tokens_total, context_lens, nullptr);
                        if (cur.q_token_start == end_q_token_idx and end_kv_split_idx == 0u) {
                            done = true;
                        }
                    }
                }
            }
        }
        return true;
    }

    CUTLASS_DEVICE uint32_t get_num_block_tokens(uint32_t const&) const { return cur_num_block_tokens; }

    CUTLASS_DEVICE uint32_t get_q_tma_token_base(uint32_t const&) const { return cur_q_block_token_base; }

    CUTLASS_DEVICE uint32_t get_kv_page_coord_by_page_offset(uint32_t const& page_offset) const {
        if (page_offset >= cur_request_num_kv_pages) {
            return 0u;
        }
        auto const block_table_offset = cur_block_table_row * static_cast<uint64_t>(block_table_stride);
        return __ldg(block_table + block_table_offset + page_offset);
    }

    CUTLASS_DEVICE uint32_t get_logits_row(uint32_t const&, uint32_t const& token_idx) const {
        return cur_q_block_token_base + token_idx;
    }

    CUTLASS_DEVICE uint32_t get_logits_col(uint32_t const& kv_split_base,
                                           uint32_t const& kv_split_idx,
                                           uint32_t const& math_thread_idx) const {
        return (kv_split_base + kv_split_idx) * SPLIT_KV + math_thread_idx;
    }
};

template <uint32_t kNumHeads, uint32_t kHeadDim,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages, uint32_t kNumTmemStages,
          uint32_t kNumMathThreads,
          typename qk_dtype_t, typename logits_dtype_t, typename reduce_dtype_t, typename MakeScheduler>
CUTLASS_DEVICE void paged_core(uint32_t const logits_stride,
                               logits_dtype_t* logits,
                               cute::TmaDescriptor const& tensor_map_q,
                               cute::TmaDescriptor const& tensor_map_sf_q,
                               cute::TmaDescriptor const& tensor_map_kv,
                               cute::TmaDescriptor const& tensor_map_sf_kv,
                               cute::TmaDescriptor const& tensor_map_weights,
                               MakeScheduler const& make_scheduler) {
    constexpr bool kIsMXSF = true;
    constexpr bool kIsFP4 = cute::is_same_v<qk_dtype_t, cutlass::float_e2m1_t>;
    DG_STATIC_ASSERT(kIsFP4 and not cute::is_same_v<reduce_dtype_t, float>, "paged MXFP4 with bf16 reduce only");
    DG_STATIC_ASSERT(kNumMathThreads == 128u and kNumTmemStages == 2u, "1 math warpgroup with 2 TMEM stages");

    uint32_t const sm_idx = blockIdx.x;
    uint32_t const warp_idx = cutlass::canonical_warp_idx_sync();
    uint32_t const lane_idx = ptx::get_lane_idx();
    using scheduler_t = decltype(make_scheduler(0u));
    constexpr uint32_t kTmaWarp = 4u;
    constexpr uint32_t kMmaWarp = 5u;

    auto scheduler = make_scheduler(sm_idx);
    if (scheduler.done) {
        if (warp_idx == 0u and lane_idx == 0u) {
            asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        }
        return;
    }

    if (warp_idx == kTmaWarp and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_sf_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    static constexpr uint32_t kNumUTCCPAlignedElems = 128u;
    static constexpr uint32_t UMMA_M = 128u;
    static constexpr uint32_t BLOCK_QH = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_N = math::constexpr_align(BLOCK_QH, 8u);
    static constexpr uint32_t UMMA_K = 64u;
    static constexpr uint32_t kNumSFQ = math::constexpr_align(UMMA_N, kNumUTCCPAlignedElems);
    static constexpr uint32_t kNumSFKV = math::constexpr_align(SPLIT_KV, kNumUTCCPAlignedElems);
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim / 2u;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = BLOCK_QH * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = SPLIT_KV * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_SF_Q_SIZE_PER_STAGE = BLOCK_QH * static_cast<uint32_t>(sizeof(int32_t));
    static constexpr uint32_t SMEM_SF_KV_SIZE_PER_STAGE = kNumSFKV * static_cast<uint32_t>(sizeof(int32_t));
    static constexpr uint32_t kNumWeightBytesPerRow = math::constexpr_align(
        kNumHeads * static_cast<uint32_t>(sizeof(reduce_dtype_t)), 16u);
    static constexpr uint32_t kNumWeightElementsPerRow =
        kNumWeightBytesPerRow / static_cast<uint32_t>(sizeof(reduce_dtype_t));
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = BLOCK_Q * kNumWeightBytesPerRow;
    static constexpr uint32_t kNumMathWarps = kNumMathThreads / 32u;

    DG_STATIC_ASSERT(SPLIT_KV == UMMA_M and SPLIT_KV % kNumUTCCPAlignedElems == 0u, "SPLIT_KV must equal 128");

    using SharedStorage = layout::MQALogitsSharedStorage<kNumHeads, kHeadDim, kIsMXSF, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kNumTmemStages,
                                                         qk_dtype_t, reduce_dtype_t>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumTmemStages;
    constexpr uint32_t kNumTmemCols =
        utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFQ / 32u + kNumSFKV / 32u>();
    constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumSFQ / 32u;
    DG_STATIC_ASSERT(kNumTmemCols <= 512u, "Too many tensor memory");

    if (warp_idx == kTmaWarp) {
        if (lane_idx < kNumQStages) {
            smem.full_q_barriers[lane_idx].init(1u);
            smem.empty_q_barriers[lane_idx].init(kNumMathWarps + 1u);
        } else if (lane_idx < kNumQStages + kNumKVStages) {
            uint32_t const idx = lane_idx - kNumQStages;
            smem.full_kv_barriers[idx].init(1u);
            smem.empty_kv_barriers[idx].init(1u);
        } else if (lane_idx < kNumQStages + kNumKVStages + kNumTmemStages) {
            uint32_t const idx = lane_idx - (kNumQStages + kNumKVStages);
            smem.full_tmem_barriers[idx].init(1u);
            smem.empty_tmem_barriers[idx].init(kNumMathWarps);
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == kMmaWarp) {
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    }
    __syncthreads();
    uint32_t const tmem_base = smem.tmem_ptr_in_smem;

    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    cudaGridDependencySynchronize();

    if (warp_idx == kTmaWarp) {
        constexpr uint64_t kEvictFirst = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_FIRST);
        constexpr uint64_t kEvictLast = static_cast<uint64_t>(cute::TMA::CacheHintSm100::EVICT_LAST);
        constexpr uint32_t kPageKV = scheduler_t::kPageKV;
        constexpr uint32_t kNumPagesPerSplit = scheduler_t::kNumPagesPerSplit;
        DG_STATIC_ASSERT(kNumPagesPerSplit <= 32u, "Split spans more pages than a warp can cache");

        uint32_t cached_kv_page_base = 0u;
        uint32_t cached_kv_page_coord = 0u;
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            if (cute::elect_one_sync()) {
                smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1u);
                uint32_t const q_token_base = scheduler.get_q_tma_token_base(q_block_idx);
                tma::copy_nd<kHeadDim, BLOCK_Q * kNumHeads, 0u, qk_dtype_t, 2u, kEvictLast>(
                    &tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                    smem.smem_q[q_stage_idx], 1u, 0u, q_token_base * kNumHeads);
                tma::copy_nd<BLOCK_Q * kNumHeads, 1u, 0u, uint32_t, 2u, kEvictLast>(
                    &tensor_map_sf_q, &smem.full_q_barriers[q_stage_idx],
                    smem.smem_sf_q[q_stage_idx], 1u, 0u, q_token_base);
                tma::copy_nd<kNumWeightElementsPerRow, BLOCK_Q, 0u, reduce_dtype_t, 2u, kEvictLast>(
                    &tensor_map_weights, &smem.full_q_barriers[q_stage_idx],
                    smem.smem_weights[q_stage_idx], 1u, 0u, q_token_base);
                smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(
                    SMEM_Q_SIZE_PER_STAGE + SMEM_SF_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
            }
            __syncwarp();

            cached_kv_page_base = cute::numeric_limits<uint32_t>::max();
            #pragma unroll 1
            for (uint32_t kv_split_idx = 0u; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                uint32_t const kv_page_base = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                if (kv_page_base < cached_kv_page_base or kv_page_base + kNumPagesPerSplit > cached_kv_page_base + 32u) {
                    cached_kv_page_base = (kv_page_base / 32u) * 32u;
                    cached_kv_page_coord = scheduler.get_kv_page_coord_by_page_offset(cached_kv_page_base + lane_idx);
                }

                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                if (cute::elect_one_sync()) {
                    smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1u);
                }
                __syncwarp();

                uint32_t page_coords[kNumPagesPerSplit];
                #pragma unroll
                for (uint32_t page_idx = 0u; page_idx < kNumPagesPerSplit; ++page_idx) {
                    int32_t const src_lane = static_cast<int32_t>(kv_page_base - cached_kv_page_base + page_idx);
                    page_coords[page_idx] = __shfl_sync(0xffffffffu, cached_kv_page_coord, src_lane);
                }

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t page_idx = 0u; page_idx < kNumPagesPerSplit; ++page_idx) {
                        tma::copy_nd<kHeadDim, kPageKV, 0u, qk_dtype_t, 3u, kEvictFirst>(
                            &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_kv[kv_stage_idx] + page_idx * kPageKV * kNumQKBytesPerToken,
                            1u, 0u, 0u, page_coords[page_idx]);
                        tma::copy_nd<kPageKV, 1u, 0u, uint32_t, 2u, kEvictFirst>(
                            &tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV,
                            1u, 0u, page_coords[page_idx]);
                    }
                    smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(
                        SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kMmaWarp) {
        auto const utccp_required_smem_warp_transpose = [&](uint32_t* smem_ptr) {
            DG_STATIC_ASSERT(kNumUTCCPAlignedElems == 128u, "Invalid aligned elements");
            uint32_t values[4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                values[i] = ptx::ld_shared(smem_ptr + i * 32u + lane_idx);
            }
            __syncwarp();
            ptx::st_shared(smem_ptr + lane_idx * 4u, values[0], values[1], values[2], values[3]);
        };

        constexpr uint32_t kPackFactor = get_smem_pack_factor<qk_dtype_t>();
        constexpr uint32_t kQKSwizzleMode = kHeadDim / kPackFactor;
        using mma_op_t = ptx::SM100_MMA_MXF4_SS;
        auto const instr_desc = cute::UMMA::make_instr_desc_block_scaled<
            qk_dtype_t, qk_dtype_t, float, cutlass::float_ue8m0_t,
            UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
        auto sf_desc = mma::sm100::make_sf_desc(nullptr);

        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            #pragma unroll
            for (uint32_t i = 0u; i < kNumSFQ / kNumUTCCPAlignedElems; ++i) {
                auto* smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                utccp_required_smem_warp_transpose(smem_ptr);
            }
            cutlass::arch::fence_view_async_shared();
            #pragma unroll
            for (uint32_t i = 0u; i < kNumSFQ / kNumUTCCPAlignedElems; ++i) {
                auto* smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                if (cute::elect_one_sync()) {
                    cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, tmem_base + kTmemStartColOfSFQ + i * 4u);
                }
                __syncwarp();
            }

            #pragma unroll 1
            for (uint32_t kv_split_idx = 0u; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);

                #pragma unroll
                for (uint32_t i = 0u; i < kNumSFKV / kNumUTCCPAlignedElems; ++i) {
                    auto* smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                    utccp_required_smem_warp_transpose(smem_ptr);
                }
                cutlass::arch::fence_view_async_shared();

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < kNumSFKV / kNumUTCCPAlignedElems; ++i) {
                        auto* smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                        mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                        cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, tmem_base + kTmemStartColOfSFKV + i * 4u);
                    }

                    CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
                    uint32_t const tmem_addr = tmem_base + tmem_stage_idx * UMMA_N;
                    smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1u);
                    ptx::tcgen05_after_thread_sync();

                    #pragma unroll
                    for (uint32_t k = 0u; k < kHeadDim / UMMA_K; ++k) {
                        auto const runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(
                            instr_desc, k * kPackFactor, k * kPackFactor);
                        auto const a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0u, kHeadDim, kQKSwizzleMode>(
                            smem.smem_kv[kv_stage_idx], 0u, k * UMMA_K);
                        auto const b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0u, kHeadDim, kQKSwizzleMode>(
                            smem.smem_q[q_stage_idx], 0u, k * UMMA_K);
                        mma_op_t::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc,
                                      tmem_base + kTmemStartColOfSFKV, tmem_base + kTmemStartColOfSFQ);
                    }
                    ptx::umma_arrive_no_elect(smem.full_tmem_barriers[tmem_stage_idx]);
                }
                __syncwarp();
                cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&smem.empty_kv_barriers[kv_stage_idx]));
            }
            if (cute::elect_one_sync()) {
                smem.empty_q_barriers[q_stage_idx].arrive();
            }
        }
    } else {
        uint32_t const math_thread_idx = warp_idx * 32u + lane_idx;
        DG_STATIC_ASSERT(kNumHeads == 32u, "32 index heads");
        DG_STATIC_ASSERT(8u <= UMMA_N and UMMA_N <= 256u, "Invalid UMMA_N for MMA");
        constexpr uint32_t kNumWeightsRegPerToken = kNumHeads / 2u;
        nv_bfloat162 weights[BLOCK_Q][kNumWeightsRegPerToken];
        float accum[kNumHeads * 2u];

        uint32_t q_block_idx, kv_base, num_kv_splits;
        uint32_t seq_k_start[1], seq_k_end[1];
        while (scheduler.template next_q_block<false>(
                q_block_idx, kv_base, num_kv_splits, seq_k_start, seq_k_end)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            auto const process_q_block = [&](auto num_valid_tokens_t) {
                constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;

                #pragma unroll
                for (uint32_t i = 0u; i < kNumValidTokens; ++i) {
                    auto const* w_vec = reinterpret_cast<uint4 const*>(
                        smem.smem_weights[q_stage_idx] + i * kNumWeightElementsPerRow);
                    #pragma unroll
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        uint4 const w4 = w_vec[g];
                        weights[i][g * 4u + 0u] = *reinterpret_cast<nv_bfloat162 const*>(&w4.x);
                        weights[i][g * 4u + 1u] = *reinterpret_cast<nv_bfloat162 const*>(&w4.y);
                        weights[i][g * 4u + 2u] = *reinterpret_cast<nv_bfloat162 const*>(&w4.z);
                        weights[i][g * 4u + 3u] = *reinterpret_cast<nv_bfloat162 const*>(&w4.w);
                    }
                }

                auto const reduce_row = [&](uint32_t const row_i, float const* acc, uint32_t const kv_offset) {
                    auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
                    auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
                    #pragma unroll
                    for (uint32_t j = 0u; j < kNumHeads; j += 4u) {
                        auto const a0 = ptx::cvt_relu_bf16x2_f32(make_float2(acc[j + 0u], acc[j + 1u]));
                        auto const a1 = ptx::cvt_relu_bf16x2_f32(make_float2(acc[j + 2u], acc[j + 3u]));
                        sum_0 = __hfma2(a0, weights[row_i][j / 2u + 0u], sum_0);
                        sum_1 = __hfma2(a1, weights[row_i][j / 2u + 1u], sum_1);
                    }
                    auto const sum = __hadd2_rn(sum_0, sum_1);
                    reduce_dtype_t const reduced = __hadd_rn(sum.x, sum.y);
                    uint64_t const q_offset =
                        scheduler.get_logits_row(q_block_idx, row_i) * static_cast<uint64_t>(logits_stride);
                    logits[q_offset + kv_offset] = static_cast<logits_dtype_t>(reduced);
                };

                #pragma unroll 1
                for (uint32_t kv_split_idx = 0u; kv_split_idx < num_kv_splits; ++kv_split_idx) {
                    uint32_t const kv_offset = scheduler.get_logits_col(kv_base, kv_split_idx, math_thread_idx);

                    CUTE_TIE_DECL(tmem_pipeline.advance(1u), tmem_stage_idx, tmem_phase);
                    smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                    ptx::tcgen05_after_thread_sync();

                    #pragma unroll
                    for (uint32_t i = 0u; i < kNumValidTokens; i += 2u) {
                        uint32_t const tmem_addr = tmem_base + tmem_stage_idx * UMMA_N + i * kNumHeads;
                        if (i + 1u < kNumValidTokens) {
                            ptx::tmem_load_32dp32b<64u>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                            cutlass::arch::fence_view_async_tmem_load();
                            if (i + 2u >= kNumValidTokens) {
                                ptx::tcgen05_before_thread_sync();
                                if (cute::elect_one_sync()) {
                                    smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                                }
                            }
                            reduce_row(i, accum, kv_offset);
                            reduce_row(i + 1u, accum + kNumHeads, kv_offset);
                        } else {
                            ptx::tmem_load_32dp32b<32u>(tmem_addr, reinterpret_cast<uint32_t*>(accum));
                            cutlass::arch::fence_view_async_tmem_load();
                            ptx::tcgen05_before_thread_sync();
                            if (cute::elect_one_sync()) {
                                smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                            }
                            reduce_row(i, accum, kv_offset);
                        }
                    }
                }
            };

            dispatch_num_block_tokens<BLOCK_Q>(scheduler.get_num_block_tokens(q_block_idx), process_q_block);

            cutlass::arch::fence_view_async_shared();
            if (cute::elect_one_sync()) {
                smem.empty_q_barriers[q_stage_idx].arrive();
            }
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0u).sync();
        if (warp_idx == 0u) {
            cute::TMEM::Allocator1Sm().free(tmem_base, kNumTmemCols);
            if (lane_idx == 0u) {
                asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
            }
        }
    }
}

constexpr uint32_t kRows = Q6_ROWS;
constexpr uint32_t kHeads = 32u;
constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kSplitKV = 128u;
constexpr uint32_t kQStages = 1u;
constexpr uint32_t kKVStages = Q6_KV_STAGES;
constexpr uint32_t kMathThreads = 128u;
constexpr uint32_t kUmmaN = math::constexpr_align(kRows * kHeads, 8u);
constexpr uint32_t kTmemStages = 2u;
DG_STATIC_ASSERT(kRows >= 1u and kRows * kHeads <= 256u, "one Q block of at most 256 row-heads");

using Storage = layout::MQALogitsSharedStorage<kHeads, kHeadDim, true, kRows, kSplitKV,
                                               kQStages, kKVStages, kTmemStages,
                                               cutlass::float_e2m1_t, __nv_bfloat16>;

}  // namespace deep_gemm::legacy::dsv41

extern "C" __device__ uint32_t const dsv41_paged_logits_q6_smem = sizeof(deep_gemm::legacy::dsv41::Storage);

extern "C" __global__ __launch_bounds__(192, 1)
void dsv41_paged_logits_q6(uint32_t const num_q_tokens_total,
                           uint32_t const logits_stride, uint32_t const block_table_stride,
                           uint32_t const* context_lens, cutlass::bfloat16_t* logits,
                           uint32_t const* block_table, uint32_t const* schedule_meta,
                           cute::TmaDescriptor const __grid_constant__ tensor_map_q,
                           cute::TmaDescriptor const __grid_constant__ tensor_map_sf_q,
                           cute::TmaDescriptor const __grid_constant__ tensor_map_kv,
                           cute::TmaDescriptor const __grid_constant__ tensor_map_sf_kv,
                           cute::TmaDescriptor const __grid_constant__ tensor_map_weights) {
    using namespace deep_gemm::legacy::dsv41;
    auto const make_scheduler = [&](uint32_t const& sm_idx) {
        return PagedScheduler<kRows, kRows, kSplitKV, Q6_PAGE_KV, 16u>(
            sm_idx, context_lens, schedule_meta, block_table, block_table_stride, num_q_tokens_total);
    };
    paged_core<kHeads, kHeadDim, kRows, kSplitKV, kQStages, kKVStages, kTmemStages,
               kMathThreads, cutlass::float_e2m1_t, cutlass::bfloat16_t, __nv_bfloat16,
               decltype(make_scheduler)>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}
