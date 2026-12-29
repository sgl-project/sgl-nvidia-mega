// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// PyTorch C++/CUDA extension for fused 1-shot rotating-sentinel AR + mHC Boundary & AR + RMSNorm
// with IPC P2P ring handle setup on GB300 SM103 (TP2 & TP4).

#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <vector>

#include "oneshot_ar_mhc_sm103.cuh"

namespace {

inline int pick_splits_k_oneshot(int M) {
    if (M <= 8)  return 32;
    if (M <= 16) return 16;
    if (M <= 32) return 8;
    return 4;
}

// ---- Cluster AR+mHC path (KERNEL 3 / 3R). Default off; every variant is bit-identical to KERNEL 1 at
// splits_k 32 (M <= 8 with the default split pick).
//   SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER=1        enable (needs PDL; M <= the co-resident 16-CTA cluster count,
//                                              7 on GB300, and M <= 8)
//   SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1      launch_dependents right after the PDL wait
//   SGLANG_NVIDIA_MEGA_ARMHC_PUSH_TAIL=1      DSMEM push tail (no cluster barrier before CTA 0's tail)
//   SGLANG_NVIDIA_MEGA_ARMHC_XFIRST=1         with PUSH_TAIL + EARLY_PDL: local-partial loads before the
//                                              row_steps acquire load
//   SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL=1  with XFIRST + PUSH_TAIL + EARLY_PDL (world size 4 and 8): shorter
//                                              post-exchange chain (head parameters loaded before the PDL wait,
//                                              early row_steps store, R_new streams on 4 warps, CTA-0 tail on
//                                              256 threads)
//   SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_RPC_MAX_M=0  largest M routed to the multi-row cluster kernel (KERNEL 3R,
//                                              RPC = ceil(M / co-resident clusters) rows per cluster, 2..4)
//                                              when M is above the RPC=1 limit; 0 = off. Bit-identical to
//                                              KERNEL 3 run on <= 7-row pieces (not to KERNEL 1 above M = 8,
//                                              where KERNEL 1 uses splits_k 16/8).
// set_ar_mhc_cluster_mode() / set_ar_mhc_cluster_rpc() override the env at runtime (tests and benchmarks).
struct ClusterMode {
    bool init = false;
    int enabled = 0;
    int flags = 0;        // oneshot_ar_mhc::kClFlag* bits
    int max_m = 8;        // largest M on the RPC=1 kernel (also capped by max_active)
    int prepared_ws = 0;  // world size whose instantiations got their cluster attribute
    int max_active = 0;
    int rpc_max_m = 0;    // multi-row cluster kernel ceiling (0 = off)
    int max_active_rpc = 0;
};
static ClusterMode g_cl;

static int env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return dflt;
    return std::atoi(v);
}

static void cluster_mode_init() {
    if (g_cl.init) return;
    g_cl.init = true;
    g_cl.enabled = env_int("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER", 0);
    const int early = env_int("SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL", 0);
    const int push = env_int("SGLANG_NVIDIA_MEGA_ARMHC_PUSH_TAIL", 0);
    const int xfirst = env_int("SGLANG_NVIDIA_MEGA_ARMHC_XFIRST", 0);
    const int par_tail = env_int("SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL", 0);
    TORCH_CHECK(!par_tail || (early && push && xfirst),
                "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL=1 needs SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1, "
                "SGLANG_NVIDIA_MEGA_ARMHC_PUSH_TAIL=1 and SGLANG_NVIDIA_MEGA_ARMHC_XFIRST=1");
    g_cl.flags = (early ? oneshot_ar_mhc::kClFlagEarlyPdl : 0) | (push ? oneshot_ar_mhc::kClFlagPushTail : 0) |
                 (xfirst ? oneshot_ar_mhc::kClFlagXFirst : 0) | (par_tail ? oneshot_ar_mhc::kClFlagParallelTail : 0);
    g_cl.rpc_max_m = env_int("SGLANG_NVIDIA_MEGA_ARMHC_CLUSTER_RPC_MAX_M", 0);
}

static void cluster_prepare(int world_size) {
    TORCH_CHECK(world_size != 2 || !(g_cl.flags & oneshot_ar_mhc::kClFlagParallelTail),
                "oneshot_ar_mhc: the parallel tail (SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL) needs world size 4 or 8");
    g_cl.max_active = oneshot_ar_mhc::prepare_cluster_path(world_size);
    g_cl.max_active_rpc = oneshot_ar_mhc::prepare_cluster_rpc_path(world_size);
    g_cl.prepared_ws = world_size;
}

struct IpcRingState {
    int rank = 0;
    int world_size = 0;
    int max_m = 0;
    int64_t slot_stride_u4 = 0;
    int64_t lane_stride_u4 = 0;
    uint4* my_buf = nullptr;
    void* owned_my_buf = nullptr;
    uint4* peer_buf[3] = {nullptr, nullptr, nullptr};
    std::vector<void*> opened_ptrs;
    // TP8 MNNVL ring (world_size 8; memory owned by the Python side's fabric/multicast allocation)
    uint4* mc_buf = nullptr;
    uint4* peer8[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
};

static void fill_ring_ptrs(oneshot_ar_mhc::OneshotArMhcParams& p, const IpcRingState& st) {
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.mc_buf = st.mc_buf;
    for (int r = 0; r < 8; ++r) p.peer8[r] = st.peer8[r];
    p.rank = st.rank;
}

static IpcRingState g_rings[4];  // support multiple independent rings (e.g. mHC vs eh_proj)

__global__ void fill_sentinel_u32_kernel(uint32_t* ptr, int64_t n_u32) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u32) ptr[idx] = oneshot_ar_mhc::kSentU32;
}

}  // namespace


// Deferred-Sinkhorn flags for the NEXT boundary launch on this thread (bit0 comb_in_raw,
// bit1 comb_out_raw); consumed (reset to 0) by that launch. Raw comb needs the cluster path.
static int g_next_comb_flags = 0;

// Rows per cluster for this launch: 1 = KERNEL 3, 2..4 = KERNEL 3R, 0 = not the cluster path.
static int cluster_rpc(int M, int world_size, bool use_pdl, int64_t splits_k_override) {
    cluster_mode_init();
    if (!(g_cl.enabled && use_pdl && (splits_k_override <= 0 || splits_k_override == 32))) return 0;
    if (M > g_cl.max_m && M > g_cl.rpc_max_m) return 0;
    if (g_cl.prepared_ws != world_size) {
        // First use is expected outside graph capture (warmup); prepare is idempotent.
        cluster_prepare(world_size);
    }
    // One 16-CTA cluster per row: rows beyond the co-resident cluster count would serialize.
    if (M <= g_cl.max_m && g_cl.max_active > 0 && M <= g_cl.max_active) return 1;
    if (M <= g_cl.rpc_max_m && g_cl.max_active_rpc > 0) {
        const int rpc = (M + g_cl.max_active_rpc - 1) / g_cl.max_active_rpc;
        if (rpc >= 2 && rpc <= 4) return rpc;
    }
    return 0;
}

static bool cluster_path_ok(int M, int world_size, bool use_pdl, int64_t splits_k_override) {
    return cluster_rpc(M, world_size, use_pdl, splits_k_override) > 0;
}

static cudaError_t dispatch_ar_mhc(
    const oneshot_ar_mhc::OneshotArMhcParams& p_in, const IpcRingState& st, int64_t splits_k_override,
    bool use_pdl, cudaStream_t stream, int deferred_mode) {
    oneshot_ar_mhc::OneshotArMhcParams p = p_in;
    const int cf = g_next_comb_flags;
    g_next_comb_flags = 0;
    const int rpc = cluster_rpc(p.M, st.world_size, use_pdl, splits_k_override);
    if (st.world_size == 8 && rpc < 1) {
        g_next_comb_flags = 0;
        TORCH_CHECK(false, "oneshot_ar_mhc TP8 ring: no cluster path for M=", p.M, " (RPC=1 or RPC 2..4)");
    }
    if (rpc > 0) {
        p.comb_in_raw = cf & 1;
        p.comb_out_raw = (cf >> 1) & 1;
        if (rpc > 1) {
            return oneshot_ar_mhc::launch_oneshot_ar_mhc_cluster_rpc(p, st.world_size, g_cl.flags, rpc, stream,
                                                                     deferred_mode);
        }
        return oneshot_ar_mhc::launch_oneshot_ar_mhc_cluster(p, st.world_size, g_cl.flags, stream, deferred_mode);
    }
    TORCH_CHECK(cf == 0, "oneshot_ar_mhc: raw (deferred-Sinkhorn) comb requested but the cluster path is off for M=", p.M);
    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(p.M);
    return oneshot_ar_mhc::launch_oneshot_ar_mhc(p, st.world_size, splits_k, use_pdl, stream, deferred_mode);
}

void set_ar_mhc_next_comb_flags(int64_t flags) { g_next_comb_flags = static_cast<int>(flags & 3); }

bool ar_mhc_cluster_will_run(int64_t m, int64_t world_size, bool use_pdl) {
    return cluster_path_ok(static_cast<int>(m), static_cast<int>(world_size), use_pdl, 0);
}

// raw [M,16] FP32 comb logits (comb_out_raw) -> Sinkhorn comb, bit-identical to the in-kernel result.
void finalize_raw_comb(torch::Tensor raw, torch::Tensor out, double hc_eps) {
    TORCH_CHECK(raw.is_cuda() && raw.scalar_type() == torch::kFloat32 && raw.is_contiguous() && raw.numel() % 16 == 0);
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat32 && out.is_contiguous() && out.numel() == raw.numel());
    const int m = static_cast<int>(raw.numel() / 16);
    if (m == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    oneshot_ar_mhc::finalize_raw_comb_kernel<<<m, 32, 0, stream>>>(raw.data_ptr<float>(), out.data_ptr<float>(),
                                                                  static_cast<float>(hc_eps));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "finalize_raw_comb launch failed");
}

// mode < 0 leaves that field unchanged. Returns {enabled, flags, max_m, max_active_clusters}.
std::vector<int64_t> set_ar_mhc_cluster_mode(int64_t enabled, int64_t flags, int64_t max_m, int64_t world_size) {
    cluster_mode_init();
    if (enabled >= 0) g_cl.enabled = static_cast<int>(enabled);
    if (flags >= 0) g_cl.flags = static_cast<int>(flags);
    if (max_m >= 0) g_cl.max_m = static_cast<int>(max_m);
    if (world_size == 2 || world_size == 4 || world_size == 8) cluster_prepare(static_cast<int>(world_size));
    return {g_cl.enabled, g_cl.flags, g_cl.max_m, g_cl.max_active};
}

// Multi-row cluster kernel ceiling (rpc_max_m < 0 leaves it). Returns {rpc_max_m, max_active_rpc}.
std::vector<int64_t> set_ar_mhc_cluster_rpc(int64_t rpc_max_m) {
    cluster_mode_init();
    if (rpc_max_m >= 0) g_cl.rpc_max_m = static_cast<int>(rpc_max_m);
    return {g_cl.rpc_max_m, g_cl.max_active_rpc};
}

// Rows per cluster the dispatch picks for M (0 = not the cluster path).
int64_t ar_mhc_cluster_rpc_for(int64_t m, int64_t world_size, bool use_pdl) {
    return cluster_rpc(static_cast<int>(m), static_cast<int>(world_size), use_pdl, 0);
}

// {max_active (RPC=1 kernels), max_active_rpc (RPC 2..4 kernels)} for world_size (prepares it).
std::vector<int64_t> ar_mhc_cluster_max_active(int64_t world_size) {
    cluster_mode_init();
    if (g_cl.prepared_ws != static_cast<int>(world_size)) cluster_prepare(static_cast<int>(world_size));
    return {g_cl.max_active, g_cl.max_active_rpc};
}

torch::Tensor alloc_ipc_ring_buf(int64_t ring_id, int64_t world_size, int64_t max_m) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(world_size == 2 || world_size == 4, "world_size must be 2 or 4");
    IpcRingState& st = g_rings[ring_id];
    if (st.owned_my_buf != nullptr) {
        cudaFree(st.owned_my_buf);
        st.owned_my_buf = nullptr;
    }
    const int64_t lanes = (world_size == 2) ? 1 : 3;
    const int64_t n_u4 = 4 * lanes * max_m * oneshot_ar_mhc::kRowVecs;
    const size_t n_bytes = static_cast<size_t>(n_u4) * sizeof(uint4);
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, n_bytes);
    TORCH_CHECK(err == cudaSuccess, "cudaMalloc failed: ", cudaGetErrorString(err));
    // Initialize all 4 slots to -0.0bf16 sentinel (0x80008000)
    const int64_t n_u32 = n_u4 * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((n_u32 + threads - 1) / threads);
    fill_sentinel_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(ptr), n_u32);
    err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "fill_sentinel sync failed: ", cudaGetErrorString(err));

    st.owned_my_buf = ptr;
    st.my_buf = reinterpret_cast<uint4*>(ptr);

    cudaIpcMemHandle_t handle{};
    err = cudaIpcGetMemHandle(&handle, ptr);
    TORCH_CHECK(err == cudaSuccess, "cudaIpcGetMemHandle failed: ", cudaGetErrorString(err));
    auto out = torch::empty({static_cast<int64_t>(sizeof(cudaIpcMemHandle_t))}, torch::kUInt8);
    std::memcpy(out.data_ptr<uint8_t>(), &handle, sizeof(cudaIpcMemHandle_t));
    return out;
}

void init_ipc_ring(
    int64_t ring_id,
    int64_t rank,
    int64_t world_size,
    int64_t max_m,
    const std::vector<torch::Tensor>& all_handles) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(world_size == 2 || world_size == 4, "world_size must be 2 or 4");
    TORCH_CHECK(static_cast<int64_t>(all_handles.size()) == world_size, "need world_size handles");

    IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.owned_my_buf != nullptr, "call alloc_ipc_ring_buf first");
    for (void* ptr : st.opened_ptrs) {
        if (ptr != nullptr) cudaIpcCloseMemHandle(ptr);
    }
    st.opened_ptrs.clear();

    // Enable P2P access with all visible peers on tray
    int dev = 0;
    int num_devs = 0;
    cudaGetDevice(&dev);
    cudaGetDeviceCount(&num_devs);
    for (int peer = 0; peer < num_devs; ++peer) {
        if (peer == dev) continue;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, dev, peer);
        if (can) {
            cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
            if (e != cudaSuccess) cudaGetLastError();
        }
    }

    st.rank = static_cast<int>(rank);
    st.world_size = static_cast<int>(world_size);
    st.max_m = static_cast<int>(max_m);
    st.my_buf = reinterpret_cast<uint4*>(st.owned_my_buf);
    st.lane_stride_u4 = static_cast<int64_t>(max_m) * oneshot_ar_mhc::kRowVecs;
    st.slot_stride_u4 = (world_size == 2) ? st.lane_stride_u4 : (3 * st.lane_stride_u4);

    // Open remote peers in cyclic send order: (rank + 1) % W, (rank + 2) % W, ...
    for (int d = 1; d < world_size; ++d) {
        int peer_rank = (st.rank + d) % st.world_size;
        const auto& h_t = all_handles[peer_rank].cpu().contiguous();
        TORCH_CHECK(h_t.numel() == sizeof(cudaIpcMemHandle_t), "bad IPC handle size");
        cudaIpcMemHandle_t handle{};
        std::memcpy(&handle, h_t.data_ptr<uint8_t>(), sizeof(cudaIpcMemHandle_t));
        void* peer_ptr = nullptr;
        cudaError_t err = cudaIpcOpenMemHandle(&peer_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
        TORCH_CHECK(err == cudaSuccess, "cudaIpcOpenMemHandle failed for peer ", peer_rank, ": ", cudaGetErrorString(err));
        st.peer_buf[d - 1] = reinterpret_cast<uint4*>(peer_ptr);
        st.opened_ptrs.push_back(peer_ptr);
    }
}

// TP8 (2 trays) ring for the cluster AR+mHC kernels on an MNNVL fabric allocation made by the caller
// (torch symmetric memory or FlashInfer McastGPUBuffer): peer_ptrs[r] = rank r's ring (unicast mapping),
// mcast_ptr = its multicast mapping (0: unicast stores). Layout [4 slots][8 lanes][max_m][512] uint4.
int64_t mnnvl8_ring_bytes(int64_t max_m) {
    return 4 * 8 * max_m * oneshot_ar_mhc::kRowVecs * static_cast<int64_t>(sizeof(uint4));
}

void init_mnnvl8_ring(int64_t ring_id, int64_t rank, int64_t max_m, const std::vector<int64_t>& peer_ptrs,
                      int64_t mcast_ptr) {
    TORCH_CHECK(ring_id >= 0 && ring_id < 4, "ring_id out of range");
    TORCH_CHECK(rank >= 0 && rank < 8 && peer_ptrs.size() == 8, "need rank in [0, 8) and 8 peer pointers");
    IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.owned_my_buf == nullptr, "ring already holds an IPC buffer");
    for (int r = 0; r < 8; ++r) {
        TORCH_CHECK(peer_ptrs[r] != 0 && peer_ptrs[r] % 16 == 0, "bad peer ptr at rank ", r);
        st.peer8[r] = reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_ptrs[r]));
    }
    TORCH_CHECK(mcast_ptr % 16 == 0, "bad multicast ptr");
    st.mc_buf = reinterpret_cast<uint4*>(static_cast<uintptr_t>(mcast_ptr));
    st.rank = static_cast<int>(rank);
    st.world_size = 8;
    st.max_m = static_cast<int>(max_m);
    st.my_buf = st.peer8[rank];
    st.lane_stride_u4 = static_cast<int64_t>(max_m) * oneshot_ar_mhc::kRowVecs;
    st.slot_stride_u4 = 8 * st.lane_stride_u4;
    const int64_t n_u32 = 4 * 8 * st.lane_stride_u4 * 4;
    const int threads = 256;
    const int blocks = static_cast<int>((n_u32 + threads - 1) / threads);
    fill_sentinel_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(st.my_buf), n_u32);
    cudaError_t err = cudaDeviceSynchronize();
    TORCH_CHECK(err == cudaSuccess, "init_mnnvl8_ring sync failed: ", cudaGetErrorString(err));
}

void oneshot_ar_mhc_run(
    int64_t ring_id,
    const torch::Tensor& x_local,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(x_local.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8, "ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    fill_ring_ptrs(p, st);
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = dispatch_ar_mhc(p, st, splits_k_override, use_pdl, stream, 0);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc failed: ", cudaGetErrorString(err));
}

void oneshot_deferred_moe_ar_mhc_run(
    int64_t ring_id,
    const torch::Tensor& routed_output,
    const torch::Tensor& expert_weights,
    const torch::Tensor& permuted_indices,
    const c10::optional<torch::Tensor>& shared_output,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(expert_weights.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8, "ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int top_k = static_cast<int>(expert_weights.size(1));
    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = nullptr;
    p.moe_routed = reinterpret_cast<const __nv_bfloat16*>(routed_output.data_ptr<at::BFloat16>());
    p.moe_weights_fp32 = (expert_weights.scalar_type() == torch::kFloat32) ? 1 : 0;
    p.moe_weights = p.moe_weights_fp32
        ? static_cast<const void*>(expert_weights.data_ptr<float>())
        : static_cast<const void*>(expert_weights.data_ptr<at::BFloat16>());
    p.moe_perm_idx = permuted_indices.data_ptr<int32_t>();
    p.moe_shared = (shared_output.has_value() && shared_output->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(shared_output->data_ptr<at::BFloat16>())
        : nullptr;
    p.moe_top_k = top_k;
    p.moe_weights_row_stride = static_cast<int>(expert_weights.stride(0));
    p.moe_perm_row_stride = static_cast<int>(permuted_indices.stride(0));
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    fill_ring_ptrs(p, st);
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = dispatch_ar_mhc(p, st, splits_k_override, use_pdl, stream, 1);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc(deferred_moe) failed: ", cudaGetErrorString(err));
}

void oneshot_deferred_fp32_ar_mhc_run(
    int64_t ring_id,
    torch::Tensor& moe_fp32,
    const c10::optional<torch::Tensor>& shared_output,
    const torch::Tensor& residual,
    const torch::Tensor& prev_post,
    const torch::Tensor& prev_comb,
    const torch::Tensor& hc_fn,
    const torch::Tensor& hc_scale,
    const torch::Tensor& hc_base,
    const torch::Tensor& norm_weight,
    torch::Tensor& residual_out,
    torch::Tensor& x_normed,
    torch::Tensor& next_post,
    torch::Tensor& next_comb,
    torch::Tensor& part_ws,
    torch::Tensor& tickets,
    torch::Tensor& row_steps,
    double rms_eps,
    double hc_eps,
    double norm_eps,
    double hc_post_mult,
    int64_t splits_k_override,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(moe_fp32.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4 || st.world_size == 8, "ring not initialized");
    TORCH_CHECK(M <= st.max_m && M <= 32, "M exceeds max_m or 32");
    TORCH_CHECK(moe_fp32.scalar_type() == torch::kFloat32, "moe_fp32 must be fp32");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const int splits_k = (splits_k_override > 0) ? static_cast<int>(splits_k_override) : pick_splits_k_oneshot(M);

    oneshot_ar_mhc::OneshotArMhcParams p{};
    p.x_local = nullptr;
    p.moe_fp32 = moe_fp32.data_ptr<float>();
    p.moe_shared = (shared_output.has_value() && shared_output->defined())
        ? reinterpret_cast<const __nv_bfloat16*>(shared_output->data_ptr<at::BFloat16>())
        : nullptr;
    p.residual = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    p.prev_post = prev_post.data_ptr<float>();
    p.prev_comb = prev_comb.data_ptr<float>();
    p.hc_fn = hc_fn.data_ptr<float>();
    p.hc_scale = hc_scale.data_ptr<float>();
    p.hc_base = hc_base.data_ptr<float>();
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.residual_out = reinterpret_cast<__nv_bfloat16*>(residual_out.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.next_post = next_post.data_ptr<float>();
    p.next_comb = next_comb.data_ptr<float>();
    p.part_ws = part_ws.data_ptr<float>();
    p.tickets = reinterpret_cast<uint32_t*>(tickets.data_ptr<int32_t>());
    fill_ring_ptrs(p, st);
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.M = M;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.rms_eps = static_cast<float>(rms_eps);
    p.hc_eps = static_cast<float>(hc_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.hc_post_mult = static_cast<float>(hc_post_mult);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = dispatch_ar_mhc(p, st, splits_k_override, use_pdl, stream, 2);
    TORCH_CHECK(err == cudaSuccess, "launch_oneshot_ar_mhc(deferred_fp32) failed: ", cudaGetErrorString(err));
}

void oneshot_ar_rmsnorm_run(
    int64_t ring_id,
    const torch::Tensor& x_local,
    const c10::optional<torch::Tensor>& residual_in,
    const torch::Tensor& norm_weight,
    torch::Tensor& x_normed,
    const c10::optional<torch::Tensor>& residual_out,
    torch::Tensor& row_steps,
    double norm_eps,
    bool use_pdl,
    int64_t deadline_ns) {
    const int M = static_cast<int>(x_local.size(0));
    if (M == 0) { g_next_comb_flags = 0; return; }

    const IpcRingState& st = g_rings[ring_id];
    TORCH_CHECK(st.world_size == 2 || st.world_size == 4, "ring not initialized");
    TORCH_CHECK(M <= st.max_m, "M exceeds max_m");
    TORCH_CHECK(deadline_ns > 0, "deadline_ns must be > 0");

    const bool has_res = residual_in.has_value();
    oneshot_ar_mhc::ArRmsNormParams p{};
    p.x_local = reinterpret_cast<const __nv_bfloat16*>(x_local.data_ptr<at::BFloat16>());
    p.residual_in = has_res ? reinterpret_cast<const __nv_bfloat16*>(residual_in->data_ptr<at::BFloat16>()) : nullptr;
    p.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr<at::BFloat16>());
    p.x_normed = reinterpret_cast<__nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    p.residual_out = has_res ? reinterpret_cast<__nv_bfloat16*>(residual_out->data_ptr<at::BFloat16>()) : nullptr;
    p.my_buf = st.my_buf;
    p.peer_buf[0] = st.peer_buf[0];
    p.peer_buf[1] = st.peer_buf[1];
    p.peer_buf[2] = st.peer_buf[2];
    p.row_steps = reinterpret_cast<uint32_t*>(row_steps.data_ptr<int32_t>());
    p.slot_stride_u4 = st.slot_stride_u4;
    p.lane_stride_u4 = st.lane_stride_u4;
    p.deadline_ns = static_cast<unsigned long long>(deadline_ns);
    p.norm_eps = static_cast<float>(norm_eps);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = oneshot_ar_mhc::launch_ar_rmsnorm(p, M, st.world_size, has_res, use_pdl, stream);
    TORCH_CHECK(err == cudaSuccess, "launch_ar_rmsnorm failed: ", cudaGetErrorString(err));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alloc_ipc_ring_buf", &alloc_ipc_ring_buf, "Allocate cudaMalloc IPC ring buffer and return handle");
    m.def("init_ipc_ring", &init_ipc_ring, "Initialize P2P rotating-sentinel IPC ring");
    m.def("oneshot_ar_mhc_run", &oneshot_ar_mhc_run, "Fused 1-shot AR + mHC Boundary");
    m.def("oneshot_deferred_moe_ar_mhc_run", &oneshot_deferred_moe_ar_mhc_run, "Fused Deferred MoE Finalize + AR + mHC Boundary");
    m.def("oneshot_deferred_fp32_ar_mhc_run", &oneshot_deferred_fp32_ar_mhc_run, "Fused Deferred FP32 Zero + Shared + AR + mHC Boundary");
    m.def("set_ar_mhc_next_comb_flags", &set_ar_mhc_next_comb_flags, "deferred-Sinkhorn flags for the next boundary launch");
    m.def("mnnvl8_ring_bytes", &mnnvl8_ring_bytes, "bytes of the TP8 cluster ring for max_m");
    m.def("init_mnnvl8_ring", &init_mnnvl8_ring, "(ring_id, rank, max_m, peer_ptrs[8], mcast_ptr) TP8 cluster ring");
    m.def("ar_mhc_cluster_will_run", &ar_mhc_cluster_will_run, "(m, world_size, use_pdl) -> cluster path taken");
    m.def("finalize_raw_comb", &finalize_raw_comb, "raw comb logits -> Sinkhorn comb");
    m.def("ar_mhc_cluster_max_active", &ar_mhc_cluster_max_active, "(world_size) -> [max_active, max_active_rpc]");
    m.def("set_ar_mhc_cluster_rpc", &set_ar_mhc_cluster_rpc, "(rpc_max_m) -> [rpc_max_m, max_active_rpc]");
    m.def("ar_mhc_cluster_rpc_for", &ar_mhc_cluster_rpc_for, "(m, world_size, use_pdl) -> rows per cluster");
    m.def("set_ar_mhc_cluster_mode", &set_ar_mhc_cluster_mode,
          "(enabled, flags, max_m, world_size) -> [enabled, flags, max_m, max_active_clusters]");
    m.def("oneshot_ar_rmsnorm_run", &oneshot_ar_rmsnorm_run, "Fused 1-shot AR + RMSNorm(4096)");
}
