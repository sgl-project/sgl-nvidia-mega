# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""agx: one-shot push all-gather for GroupCoordinator._all_gather_into_tensor on SM100 (GB300).

Replaces NCCL for the small and medium all-gathers of the TP group in decode, among them the DFlash candidate top-k
fallback (two tp_group.all_gather calls of [N, K] fp32 values / int64 ids inside the draft graph) and the eager
verify-logits gather (LogitsProcessor._gather_softcap_fused: fp32 [N, V / tp]), plus any other all_gather /
all_gather_into_tensor on the TP group that fits the workspace.

Kernel (raw 16 B copies, any dtype, bit-exact): block b pushes its slice of this rank's shard into slot ``rank`` of every
peer's symmetric buffer (plain v4 stores) and into its own output; __syncthreads; threads q < W fence.sc.sys and store
the epoch into flag[rank][b] at peer q; warp q (lane 0) polls flag[q][b] >= epoch on this rank's buffer
(ld.acquire.sys; one warp per source); __syncthreads; the block copies slot q, slice b, of every peer into the output
(ld.relaxed.sys). Flags carry a monotonic 32-bit epoch (never cleared); data is double-buffered by epoch parity, which
is safe because a peer two epochs ahead has received this rank's next-epoch flags, so this rank has finished reading.
64-bit in-kernel epoch commit (the upper word advances once every block has committed), PDL wait / trigger. The grid is
at most min(MAX_BLOCKS, SMs, occupancy) blocks, so it is fully co-resident (block b on every rank only waits on block b
of its peers, after its own push).

Hooks (HookRegistry AROUND):
  GroupCoordinator.__init__: after the stock init, on the TP group with a world size in AGX_WORLDS on SM100,
    JIT-build the kernel, allocate data 2 x W x CH bytes + flags W x FB u32 in torch symm_mem on the group's
    cpu_group, and MIN-all-reduce an ok flag so every rank takes the same path.
  GroupCoordinator._all_gather_into_tensor: contiguous input / output, output bytes == W x input bytes, input bytes a
    multiple of 16 and 16 B aligned, input bytes <= CH -> agx; everything else -> stock.

Env (read at import): AGX=1 enables (dtail1 also requires it); AGX_WORLDS (comma list of TP world sizes, default 16);
AGX_BUILD (JIT build directory). The workspace holds MAX_TOTAL_BYTES per call (CH = MAX_TOTAL_BYTES / W).
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("agx_plugin")

_ON = os.environ.get("AGX", "0") == "1"
_WORLDS = {int(x) for x in os.environ.get("AGX_WORLDS", "16").split(",") if x}
_BUILD = os.environ.get("AGX_BUILD", f"/tmp/agx_ext_{os.getuid()}")
GROUPS = {"tp"}  # GroupCoordinator unique_name prefixes served
MAX_TOTAL_BYTES = 32 << 20  # gathered bytes per call the workspace holds
MAX_BLOCKS = 132  # grid cap (<= one block per SM on GB300)
VECS_PER_BLOCK = 64  # 16 B vectors per block before the grid grows
FB = 264  # flag slots per source (>= any grid)

_STATE = {}  # id(GroupCoordinator) -> _State
_EXT = None
_calls = [0]

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>

struct Ptrs { unsigned long long p[16]; };

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" :::); }
__device__ __forceinline__ uint4 ld_rlx_v4(const void* a) {
  uint4 v; asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ unsigned ld_acq_u32(const unsigned* a) {
  unsigned v; asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ void st_rlx_u32(unsigned* a, unsigned v) {
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" :: "l"(a), "r"(v) : "memory");
}
__device__ __forceinline__ void red_add_gpu_u64(unsigned long long* a, unsigned long long v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ void epoch_commit(unsigned long long* c) {
  if (threadIdx.x == 0) red_add_gpu_u64(c, blockIdx.x == 0 ? (1ull << 32) - (gridDim.x - 1) : 1ull);
}

// data[q]: 2 phases x [W slots][CH bytes]; flags[q]: [W src][FB] u32 epochs. blockDim >= 32 * W.
template <int W>
__global__ void __launch_bounds__(512) agx_k(const __grid_constant__ Ptrs data, const __grid_constant__ Ptrs flags,
    const uint4* __restrict__ in, uint4* __restrict__ out, long nvec, long CH, int rank, unsigned long long* ctr, int fb) {
  pdl_wait();
  const unsigned long long c0 = *ctr;
  const unsigned ep = (unsigned)(c0 >> 32) + 1u;
  const long base = (long)((c0 >> 32) & 1ull) * W * CH;
  const long per = (nvec + gridDim.x - 1) / gridDim.x;
  const long b0 = (long)blockIdx.x * per;
  const long n = max(0L, min(nvec, b0 + per) - b0);
  const int t = threadIdx.x;
  // A. push my slice to slot `rank` of every peer, and to my own output
  for (long v = b0 + t; v < b0 + n; v += blockDim.x) {
    const uint4 x = in[v];
    out[(long)rank * nvec + v] = x;
#pragma unroll
    for (int k = 1; k < W; ++k) {
      const int q = (rank + k) % W;
      *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(data.p[q]) + base + (long)rank * CH + v * 16) = x;
    }
  }
  __syncthreads();
  // B. release: thread q -> flag[rank][b] at peer q (fence covers the whole block's stores via the barrier)
  if (t < W && t != rank) {
    __threadfence_system();
    st_rlx_u32(reinterpret_cast<unsigned*>(flags.p[t]) + (long)rank * fb + blockIdx.x, ep);
  }
  // C. acquire: warp q polls source q (one spinning lane per warp, one source per warp)
  {
    const int wq = t >> 5;
    if (wq < W && wq != rank && (t & 31) == 0) {
      const unsigned* f = reinterpret_cast<const unsigned*>(flags.p[rank]) + (long)wq * fb + blockIdx.x;
      while ((int)(ld_acq_u32(f) - ep) < 0) {}
    }
  }
  __syncthreads();
  // D. copy every peer's slice b out of my buffer
  const unsigned char* mine = reinterpret_cast<const unsigned char*>(data.p[rank]) + base;
  for (long e = t; e < n * W; e += blockDim.x) {
    const int q = (int)(e / n);
    if (q == rank) continue;
    const long v = b0 + (e - (long)q * n);
    out[(long)q * nvec + v] = ld_rlx_v4(mine + (long)q * CH + v * 16);
  }
  pdl_trigger();
  __syncthreads();
  epoch_commit(ctr);
}

static Ptrs mk(const std::vector<int64_t>& v) {
  Ptrs p; for (size_t i = 0; i < 16; ++i) p.p[i] = i < v.size() ? (unsigned long long)v[i] : 0ull; return p;
}
template <typename K, typename... A>
static void launch(K k, int g, int b, A... a) {
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = g; cfg.blockDim = b; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, k, a...) == cudaSuccess, "agx launch");
}
void ag(std::vector<int64_t> data, std::vector<int64_t> flags, int64_t in, int64_t out, int64_t nbytes, int64_t ch,
        int rank, int64_t ctr, int blocks, int fb) {
  const int W = data.size(); const long nvec = nbytes / 16;
  TORCH_CHECK(blocks >= 1 && blocks <= fb, "agx: blocks");
  if (W == 16) launch(agx_k<16>, blocks, 512, mk(data), mk(flags), (const uint4*)in, (uint4*)out, nvec, (long)ch, rank,
                      (unsigned long long*)ctr, fb);
  else if (W == 8) launch(agx_k<8>, blocks, 512, mk(data), mk(flags), (const uint4*)in, (uint4*)out, nvec, (long)ch, rank,
                          (unsigned long long*)ctr, fb);
  else if (W == 4) launch(agx_k<4>, blocks, 512, mk(data), mk(flags), (const uint4*)in, (uint4*)out, nvec, (long)ch, rank,
                          (unsigned long long*)ctr, fb);
  else TORCH_CHECK(false, "agx: W");
}
int64_t occ(int W) {
  int o = 0, dev = 0, nsm = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  TORCH_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  cudaError_t r;
  if (W == 16) { r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, agx_k<16>, 512, 0); }
  else if (W == 8) { r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, agx_k<8>, 512, 0); }
  else { r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, agx_k<4>, 512, 0); }
  TORCH_CHECK(r == cudaSuccess, "agx occupancy");
  return (int64_t)o * nsm;
}
int64_t nsm() {
  int dev = 0, n = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  TORCH_CHECK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  return n;
}
"""
CPP_SRC = r"""
#include <vector>
#include <stdint.h>
void ag(std::vector<int64_t> data, std::vector<int64_t> flags, int64_t in, int64_t out, int64_t nbytes, int64_t ch,
        int rank, int64_t ctr, int blocks, int fb);
int64_t occ(int W);
int64_t nsm();
"""


class _State:
    def __init__(self, W, rank, data, hd, dptrs, flags, hf, fptrs, ch, ctr, cap):
        self.W, self.rank = W, rank
        self.data, self.hd, self.dptrs = data, hd, dptrs
        self.flags, self.hf, self.fptrs = flags, hf, fptrs
        self.ch, self.ctr, self.cap = ch, ctr, cap


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        os.makedirs(_BUILD, exist_ok=True)
        _EXT = load_inline(
            "agx_ext",
            CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["ag", "occ", "nsm"],
            extra_cuda_cflags=["-O3", "-arch=sm_103a", "-std=c++20"],
            build_directory=_BUILD,
        )
    return _EXT


def blocks_for(nbytes, cap):
    nvec = nbytes // 16
    return max(1, min(cap, (nvec + VECS_PER_BLOCK - 1) // VECS_PER_BLOCK))


def make_state(W, rank, device, group):
    """Allocate + rendezvous the workspace on `group` (a torch ProcessGroup). Collective over the group."""
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    ext = _ext()
    ch = (MAX_TOTAL_BYTES + W - 1) // W
    ch = (ch + 4095) // 4096 * 4096
    cap = min(MAX_BLOCKS, FB, int(ext.nsm()), int(ext.occ(W)))
    data = symm_mem.empty(2 * W * ch, dtype=torch.uint8, device=device)
    hd = symm_mem.rendezvous(data, group=group)
    flags = symm_mem.empty(W * FB, dtype=torch.int32, device=device)
    hf = symm_mem.rendezvous(flags, group=group)
    flags.zero_()
    ctr = torch.zeros(2, dtype=torch.int64, device=device)
    torch.cuda.synchronize(device)
    dist.barrier(group=group)
    return _State(
        W,
        rank,
        data,
        hd,
        [int(hd.buffer_ptrs[q]) for q in range(W)],
        flags,
        hf,
        [int(hf.buffer_ptrs[q]) for q in range(W)],
        ch,
        ctr,
        cap,
    )


def ag_into(st, output, input):
    nb = input.numel() * input.element_size()
    b = blocks_for(nb, st.cap)
    _EXT.ag(
        st.dptrs,
        st.fptrs,
        input.data_ptr(),
        output.data_ptr(),
        nb,
        st.ch,
        st.rank,
        st.ctr.data_ptr(),
        b,
        FB,
    )
    return b


def fits(st, output, input):
    nb = input.numel() * input.element_size()
    return (
        0 < nb <= st.ch
        and nb % 16 == 0
        and input.is_cuda
        and input.is_contiguous()
        and output.is_contiguous()
        and output.numel() * output.element_size() == st.W * nb
        and input.data_ptr() % 16 == 0
        and output.data_ptr() % 16 == 0
    )


def _init_around(original_fn, self, *args, **kwargs):
    original_fn(self, *args, **kwargs)
    name = str(getattr(self, "unique_name", "")).split(":")[0]
    W = getattr(self, "world_size", 0)
    if name not in GROUPS or W not in _WORLDS or getattr(self, "device", None) is None:
        return
    import torch
    import torch.distributed as dist

    if (
        torch.version.hip
        or getattr(self.device, "type", "") != "cuda"
        or torch.cuda.get_device_capability(self.device)[0] != 10
    ):
        return
    ok = 1
    try:
        _STATE[id(self)] = make_state(
            W, self.rank_in_group, self.device, self.cpu_group
        )
    except Exception as e:  # noqa: BLE001
        ok = 0
        _STATE.pop(id(self), None)
        logger.warning(
            "agx: setup failed (%s: %s); stock path", type(e).__name__, str(e)[-600:]
        )
    # every rank must take the same path: enable only if all ranks set up
    flag = torch.tensor([ok], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.cpu_group)
    if int(flag.item()) != 1:
        if _STATE.pop(id(self), None) is not None or ok:
            logger.warning("agx: a peer failed setup; stock path on this rank too")
        return
    st = _STATE[id(self)]
    logger.warning(
        "agx: 1-shot push AG ENABLED on %s w%d (rank %d, all ranks set up; <= %d B per rank, max blocks %d)",
        self.unique_name,
        W,
        self.rank_in_group,
        st.ch,
        st.cap,
    )


def _ag_around(original_fn, self, output, input, *args, **kwargs):
    st = _STATE.get(id(self))
    if st is not None and not args and not kwargs and fits(st, output, input):
        b = ag_into(st, output, input)
        if _calls[0] == 0:
            logger.warning(
                "agx: first agx call (%d B per rank, %s, %d blocks)",
                input.numel() * input.element_size(),
                str(input.dtype),
                b,
            )
        _calls[0] += 1
        return None
    return original_fn(self, output, input, *args, **kwargs)


def register():
    if not _ON:
        logger.info("agx: AGX!=1, plugin inert")
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    base = "sglang.srt.distributed.parallel_state.GroupCoordinator"
    HookRegistry.register(base + ".__init__", _init_around, HookType.AROUND)
    HookRegistry.register(
        base + "._all_gather_into_tensor", _ag_around, HookType.AROUND
    )
    logger.warning(
        "agx: hooks registered (groups %s, worlds %s, <= %d B total, max blocks %d)",
        sorted(GROUPS),
        sorted(_WORLDS),
        MAX_TOTAL_BYTES,
        MAX_BLOCKS,
    )
