# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""car16x: w16 bf16 all-reduce on the ar2x Lamport two-shot push kernel (GB300 NVL72, TEP16 / TP16).

Kernel: RS push (each thread pushes one 16 B vector to its owner), block-transposed RS wait (warp q polls source q for
32 consecutive vectors, one slot per lane), fp32 rank-order reduce on the owner, bf16 round, AG push of the result to
every peer, per-element AG drain. -0 bf16 sentinel (inputs' -0 is stored as +0, as in SGLang's push kernels), two
phases selected by an in-kernel 64-bit epoch commit, PDL. Numerics: the owner sums the W partials in fp32 in rank order
from 0 and rounds once, the order SGLang's 1shot / 2shot push kernels use, and broadcasts it (all ranks
bit-identical).

Hooks (HookRegistry AROUND):
  CustomAllReduceV2.__init__: after the stock init, world == WORLD on SM100, JIT-build the kernel and allocate a torch
    symm_mem workspace of 4 x W x CH bytes (CH = _MAX / W) on the communicator's group; MIN-all-reduce an ok flag so
    every rank takes the same path.
  CustomAllReduceV2.custom_all_reduce: bf16, contiguous, _MIN <= bytes <= _MAX, bytes a multiple of 16 W -> ar2x into
    a fresh tensor; everything else -> stock.
The grid is capped at MAX_BLOCKS (<= one block per SM) so the Lamport grid is always fully resident next to other
kernels. car16 still sets the stock table above _MAX.

Env: CAR16X_BUILD (JIT build directory, built once per node).

draft2 reads ``BYPASS``, ``_STATE`` (id(CustomAllReduceV2) -> _State with ``ptrs``, ``ch``, ``ctr``), ``_MIN`` and
``_MAX``.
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


logger = logging.getLogger("car16x_plugin")

WORLD = 16
_MIN = 96 * 1024  # smallest all-reduce (bytes) served
_MAX = 2048 * 1024  # largest all-reduce (bytes) served; sizes the workspace
MAX_BLOCKS = 132
_BUILD = os.environ.get("CAR16X_BUILD", f"/tmp/car16x_ext_{os.getuid()}")

BYPASS = False  # tests only: route every call to the stock path
_STATE = {}  # id(CustomAllReduceV2) -> _State
_EXT = None
_calls = [0]

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

struct Ptrs { unsigned long long p[16]; };

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" :::); }
__device__ __forceinline__ void st_rlx_v4(void* a, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld_rlx_v4(const void* a) {
  uint4 v; asm volatile("ld.relaxed.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ uint4 clear_negzero(uint4 v) {
  unsigned* w = reinterpret_cast<unsigned*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    unsigned lo = w[i] & 0xffffu, hi = w[i] >> 16;
    if (lo == 0x8000u) lo = 0; if (hi == 0x8000u) hi = 0;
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
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(a), "l"(v) : "memory");
}
// 64-bit epoch: the upper word advances by exactly 1 once every block of the launch has committed.
__device__ __forceinline__ void epoch_commit(unsigned long long* c) {
  if (threadIdx.x == 0) red_add_gpu_u64(c, blockIdx.x == 0 ? (1ull << 32) - (gridDim.x - 1) : 1ull);
}
__device__ __forceinline__ long rr_tid() {
  const unsigned w = threadIdx.x / 32, l = threadIdx.x % 32;
  return ((long)blockIdx.x + (long)gridDim.x * w) * 32 + l;
}

// ws[q] (per rank, symmetric): phase p in {0,1}: RS region [W][CH] then AG region [W][CH]. blockDim == 32 * W.
template <int W>
__global__ void __launch_bounds__(32 * W) car16x_ar_k(const __grid_constant__ Ptrs ws, const uint4* __restrict__ in,
    uint4* __restrict__ out, long nvec, long CH, int rank, unsigned long long* ctr) {
  pdl_wait();
  const unsigned phase = (unsigned)(*ctr >> 32) & 1u;
  const long tid = rr_tid(), nth = (long)gridDim.x * blockDim.x;
  const long chunk = nvec / W;
  const long base = (long)phase * 2 * W * CH;
  const long rs_off = base, ag_off = base + (long)W * CH;
  // A. reduce-scatter push: my partial of chunk q -> rank q, RS slot src = rank
  for (long v = tid; v < nvec; v += nth) {
    const int q = (int)(v / chunk);
    if (q == rank) continue;
    const long j = v - (long)q * chunk;
    st_rlx_v4(reinterpret_cast<unsigned char*>(ws.p[q]) + rs_off + (long)rank * CH + j * 16, clear_negzero(in[v]));
  }
  const uint4 empty = make_uint4(0x80008000u, 0x80008000u, 0x80008000u, 0x80008000u);
  unsigned char* mine = reinterpret_cast<unsigned char*>(ws.p[rank]);
  // B. block transpose: warp q polls source q for 32 consecutive j, warp 0 reduces in rank order, warp q pushes to q
  __shared__ uint4 sm[W][32];
  __shared__ uint4 so[32];
  const int t = threadIdx.x, q = t >> 5, jj = t & 31;
  for (long j0 = (long)blockIdx.x * 32; j0 < chunk; j0 += (long)gridDim.x * 32) {
    const long j = j0 + jj;
    if (j < chunk) {
      uint4 x;
      if (q == rank) {
        x = clear_negzero(in[(long)rank * chunk + j]);
      } else {
        unsigned char* s = mine + rs_off + (long)q * CH + j * 16;
        do { x = ld_rlx_v4(s); } while (has_negzero(x));
        *reinterpret_cast<uint4*>(s) = empty;
      }
      sm[q][jj] = x;
    }
    __syncthreads();
    if (t < 32 && j0 + t < chunk) {
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int q2 = 0; q2 < W; ++q2) {
        const uint4 xq = sm[q2][t];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&xq);
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] += __bfloat162float(b[i]);
      }
      uint4 o; __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
      for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(acc[i]);
      o = clear_negzero(o);
      out[(long)rank * chunk + j0 + t] = o;
      so[t] = o;
    }
    __syncthreads();
    if (q != rank && j < chunk)
      st_rlx_v4(reinterpret_cast<unsigned char*>(ws.p[q]) + ag_off + (long)rank * CH + j * 16, so[jj]);
  }
  // C. drain the reduced chunks of the peers (one element per thread)
  for (long e = tid; e < chunk * W; e += nth) {
    const int qq = (int)(e / chunk); const long j = e - (long)qq * chunk;
    if (qq == rank) continue;
    unsigned char* s = mine + ag_off + (long)qq * CH + j * 16;
    uint4 x;
    do { x = ld_rlx_v4(s); } while (has_negzero(x));
    out[(long)qq * chunk + j] = x;
    *reinterpret_cast<uint4*>(s) = empty;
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
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, k, a...) == cudaSuccess, "car16x launch");
}
void ar(std::vector<int64_t> ws, int64_t in, int64_t out, int64_t nbytes, int64_t ch, int rank, int64_t ctr, int blocks) {
  const int W = ws.size(); const long nvec = nbytes / 16;
  if (W == 16) launch(car16x_ar_k<16>, blocks, 512, mk(ws), (const uint4*)in, (uint4*)out, nvec, (long)ch, rank,
                      (unsigned long long*)ctr);
  else if (W == 8) launch(car16x_ar_k<8>, blocks, 256, mk(ws), (const uint4*)in, (uint4*)out, nvec, (long)ch, rank,
                          (unsigned long long*)ctr);
  else TORCH_CHECK(false, "car16x: W");
}
int64_t occ(int W) {
  int o = 0, dev = 0, nsm = 0;
  TORCH_CHECK(cudaGetDevice(&dev) == cudaSuccess);
  TORCH_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
  cudaError_t r;
  if (W == 16) { r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, car16x_ar_k<16>, 512, 0); }
  else { r = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, car16x_ar_k<8>, 256, 0); }
  TORCH_CHECK(r == cudaSuccess, "car16x occupancy");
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
void ar(std::vector<int64_t> ws, int64_t in, int64_t out, int64_t nbytes, int64_t ch, int rank, int64_t ctr, int blocks);
int64_t occ(int W);
int64_t nsm();
"""


class _State:
    def __init__(self, buf, handle, ptrs, ch, ctr, cap):
        self.buf, self.handle, self.ptrs, self.ch, self.ctr, self.cap = (
            buf,
            handle,
            ptrs,
            ch,
            ctr,
            cap,
        )


def _ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline

        os.makedirs(_BUILD, exist_ok=True)
        _EXT = load_inline(
            "car16x_ext",
            CPP_SRC,
            cuda_sources=CUDA_SRC,
            functions=["ar", "occ", "nsm"],
            extra_cuda_cflags=["-O3", "-arch=sm_103a", "-std=c++20"],
            build_directory=_BUILD,
        )
    return _EXT


def _blocks(nb, cap):
    b = 16 if nb <= (64 << 10) else 64 if nb <= (256 << 10) else 132
    return max(1, min(b, cap))


def _setup(ca):
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    W = ca.world_size
    ch = (_MAX + W - 1) // W
    ch = (ch + 4095) // 4096 * 4096
    ext = _ext()
    cap = min(MAX_BLOCKS, int(ext.nsm()), int(ext.occ(W)))
    buf = symm_mem.empty(4 * W * ch // 2, dtype=torch.bfloat16, device=ca.device)
    h = symm_mem.rendezvous(buf, group=ca.group)
    ptrs = [int(h.buffer_ptrs[q]) for q in range(W)]
    buf.view(torch.int16).fill_(-32768)
    ctr = torch.zeros(2, dtype=torch.int64, device=ca.device)
    torch.cuda.synchronize(ca.device)
    dist.barrier(group=ca.group)
    _STATE[id(ca)] = _State(buf, h, ptrs, ch, ctr, cap)
    logger.info(
        "car16x: rank %d set up: bf16 %d..%d B, ws %d MiB, max blocks %d",
        ca.rank,
        _MIN,
        _MAX,
        4 * W * ch >> 20,
        cap,
    )


def _init_around(original_fn, self, *args, **kwargs):
    original_fn(self, *args, **kwargs)
    if getattr(self, "disabled", True) or getattr(self, "world_size", 0) != WORLD:
        return
    import torch
    import torch.distributed as dist

    if torch.version.hip or torch.cuda.get_device_capability(self.device)[0] != 10:
        return
    ok = 1
    try:
        _setup(self)
    except Exception as e:  # noqa: BLE001
        ok = 0
        logger.warning(
            "car16x: setup failed (%s: %s); stock path", type(e).__name__, str(e)[-600:]
        )
    # all ranks must take the same path (a rank on ar2x and a rank on stock would hang): enable only if every rank set up
    on_gpu = str(dist.get_backend(self.group)).lower() == "nccl"
    flag = torch.tensor(
        [ok], dtype=torch.int32, device=self.device if on_gpu else "cpu"
    )
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.group)
    if int(flag.item()) != 1:
        if _STATE.pop(id(self), None) is not None or ok:
            logger.warning("car16x: a peer failed setup; stock path on this rank too")
        return
    logger.warning(
        "car16x: ar2x w%d ENABLED (rank %d, all ranks set up)",
        self.world_size,
        self.rank,
    )


def _car_around(original_fn, self, input, *args, **kwargs):
    st = _STATE.get(id(self))
    if st is not None and not BYPASS and not args and not kwargs:
        import torch

        nb = input.numel() * input.element_size()
        if (
            input.dtype == torch.bfloat16
            and _MIN <= nb <= _MAX
            and nb % (16 * self.world_size) == 0
            and input.is_contiguous()
            and input.data_ptr() % 16 == 0
        ):
            out = torch.empty_like(input)
            _EXT.ar(
                st.ptrs,
                input.data_ptr(),
                out.data_ptr(),
                nb,
                st.ch,
                self.rank,
                st.ctr.data_ptr(),
                _blocks(nb, st.cap),
            )
            if _calls[0] == 0:
                logger.warning(
                    "car16x: first ar2x call (%d B, %d blocks)", nb, _blocks(nb, st.cap)
                )
            _calls[0] += 1
            return out
    return original_fn(self, input, *args, **kwargs)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    base = "sglang.srt.distributed.device_communicators.custom_all_reduce_v2.CustomAllReduceV2"
    HookRegistry.register(base + ".__init__", _init_around, HookType.AROUND)
    HookRegistry.register(base + ".custom_all_reduce", _car_around, HookType.AROUND)
    logger.warning(
        "car16x: hooks registered (world %d, bf16 %d..%d B, max blocks %d)",
        WORLD,
        _MIN,
        _MAX,
        MAX_BLOCKS,
    )
