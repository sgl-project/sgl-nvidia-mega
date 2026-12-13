# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""E1-R: SGLang's ``norm_fp4_quant`` (MuseSpark expert-input RMS norm + static NVFP4 quant) rebuilt for the expert
kernel's early start, from the container's own source with three text edits (bitwise the stock kernel's bytes):

* PDLTriggerSecondary moved to right after PDLWaitPrimary: the expert kernel launches as soon as the
  all-gather is done, overlapping its prologue with the quantization;
* ``run_quant_static_gated(..., gate, epoch, mode)``: one extra CTA holds the trigger until the router has completed
  (mode 2: ``gate`` is the RK-PUB ctl row, ready[b][q] == ctl[0]) or the tagged ids are published (mode 1: ``gate`` is the
  tag words, ``epoch`` CTA 0's counter). The expert kernel (1 CTA/SM on every SM) spins on route_pub's tags; without the
  gate it can be resident before the router (full-SMEM split-K clusters) got SMs and deadlock.
* the row CTAs are unchanged: the gate never delays the quantization.

The edited source is written to ``<TORCH_EXTENSIONS_DIR, else tempfile.gettempdir()>/dmoe6_jitsrc/`` and JIT-built
from there.
"""

from __future__ import annotations

import os
import tempfile

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "kernels/jit/utils/compile/paths.py": ("KERNEL_PATH",),
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py": ("_num_threads",),
}


GATE_SRC = r"""
  // DMOE-6 E1-R v2 gate. The expert kernel (our PDL dependent, 1 CTA/SM on every SM) spins on route_pub's tagged ids,
  // so it must not start while their producer chain (the router: full-SMEM split-K clusters, then route_pub) could still
  // be starved of SMs. With a gate, one extra CTA (blockIdx.x == num_rows) holds the trigger until the producer is far
  // enough: gate_ready (RK-PUB ready words ready[b][q] == ctl[0], the router has completed) or gate_tags (the row tags
  // carry epoch[0] + 1, the ids are published). The row CTAs trigger right after the wait and quantize as before, so
  // the gate never delays fp4_quant's own stores. Bounded (2 ms) as a last resort.
  if ((params.gate_tags != nullptr || params.gate_ready != nullptr) && row == params.num_rows) {
    const int nrows = params.num_rows;
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    if (params.gate_ready != nullptr) {
      const int nw = ((nrows + 7) / 8) * 4;
      if (static_cast<int>(threadIdx.x) < nw) {
        unsigned int e, v;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(e) : "l"(params.gate_ready));
        const unsigned int* w = params.gate_ready + 4 + threadIdx.x;
        while (true) {
          asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(w));
          if (v == e) break;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
          if (t - t0 > 2000000ull) {
            if (params.gate_err != nullptr) atomicAdd(params.gate_err + 2, 1u);  // err[2]: gate timeouts
            break;
          }
        }
      }
    } else {
      unsigned int e;
      asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(e) : "l"(params.gate_epoch));
      e += 1u;
      if (e == 0u) e = 1u;
      for (int i = threadIdx.x; i < nrows * 8; i += blockDim.x) {
        unsigned long long v;
        const unsigned long long* w = params.gate_tags + i;
        while (true) {
          asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(w));
          if (static_cast<unsigned int>(v >> 32) == e) break;
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
          if (t - t0 > 2000000ull) {
            if (params.gate_err != nullptr) atomicAdd(params.gate_err + 2, 1u);  // err[2]: gate timeouts
            break;
          }
        }
      }
    }
    __syncthreads();
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
"""


def module(hidden: int):
    """SGLang's norm_fp4_quant with PDLTriggerSecondary moved to right after PDLWaitPrimary, plus
    ``run_quant_static_gated``: the trigger also waits for the router (``GATE_SRC``)."""
    import sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant as M
    from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    src = (KERNEL_PATH / "csrc/muse_spark/norm_fp4_quant.cuh").read_text()
    trig, wait = "PDLTriggerSecondary<kUsePDL>();", "PDLWaitPrimary<kUsePDL>();"
    assert src.count(trig) == 1 and src.count(wait) == 1
    src = src.replace(trig, "/* DMOE-6: trigger moved after the wait */").replace(
        wait, wait + GATE_SRC + "\n  " + trig
    )
    fld = "  int num_rows;\n};"
    assert src.count(fld) == 1
    src = src.replace(
        fld,
        "  int num_rows;\n  const unsigned long long* gate_tags;\n  const unsigned int* gate_epoch;\n"
        "  const unsigned int* gate_ready;\n  unsigned int* gate_err;\n};",
    )
    # run -> run_impl(.., gate_tags, gate_epoch); run and run_gated call it
    sig = "  static void\n  run(const tvm::ffi::TensorView x,"
    assert src.count(sig) == 1
    src = src.replace(
        sig,
        "  static void\n  run_impl(const void* gate_tags, const void* gate_epoch, const void* gate_ready, void* gate_err, "
        "const tvm::ffi::TensorView x,",
    )
    ini = "        .num_rows = num_rows,\n"
    assert src.count(ini) == 1
    src = src.replace(
        ini,
        ini
        + "        .gate_tags = static_cast<const unsigned long long*>(gate_tags),\n"
        "        .gate_epoch = static_cast<const unsigned int*>(gate_epoch),\n"
        "        .gate_ready = static_cast<const unsigned int*>(gate_ready),\n"
        "        .gate_err = static_cast<unsigned int*>(gate_err),\n",
    )
    grid = "    const auto grid = static_cast<unsigned>(num_rows);\n"
    assert src.count(grid) == 1
    src = src.replace(
        grid,
        "    const auto grid = static_cast<unsigned>(num_rows + ((gate_tags || gate_ready) ? 1 : 0));\n",
    )
    tail = "\n};\n\n}  // namespace sglang"
    assert src.count(tail) == 1
    wrap = """
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
                  const tvm::ffi::Optional<tvm::ffi::TensorView> normed_out,
                  const tvm::ffi::Optional<tvm::ffi::TensorView> fp4_out,
                  const tvm::ffi::Optional<tvm::ffi::TensorView> sf_out,
                  const tvm::ffi::Optional<tvm::ffi::TensorView> per_token_scale,
                  const tvm::ffi::Optional<tvm::ffi::TensorView> global_scale, double eps, double global_scale_inv) {
    run_impl(nullptr, nullptr, nullptr, nullptr, x, weight, normed_out, fp4_out, sf_out, per_token_scale, global_scale, eps,
             global_scale_inv);
  }
  static void run_gated(const tvm::ffi::TensorView x, const tvm::ffi::Optional<tvm::ffi::TensorView> weight,
                        const tvm::ffi::Optional<tvm::ffi::TensorView> normed_out,
                        const tvm::ffi::Optional<tvm::ffi::TensorView> fp4_out,
                        const tvm::ffi::Optional<tvm::ffi::TensorView> sf_out,
                        const tvm::ffi::Optional<tvm::ffi::TensorView> per_token_scale,
                        const tvm::ffi::Optional<tvm::ffi::TensorView> global_scale, double eps,
                        double global_scale_inv, const tvm::ffi::TensorView gate_tags,
                        const tvm::ffi::TensorView gate_epoch, const tvm::ffi::TensorView gate_err,
                        int64_t gate_mode) {
    // gate_mode 1: tags + epoch (ids published); 2: gate_tags is the RK-PUB ctl row (int32 [144], router completed).
    // gate_err int32 [>= 3]: err[2] += 1 per gate thread that hit the 2 ms deadline.
    if (gate_mode == 2) {
      run_impl(nullptr, nullptr, gate_tags.data_ptr(), gate_err.data_ptr(), x, weight, normed_out, fp4_out, sf_out, per_token_scale,
               global_scale, eps, global_scale_inv);
    } else {
      run_impl(gate_tags.data_ptr(), gate_epoch.data_ptr(), nullptr, gate_err.data_ptr(), x, weight, normed_out, fp4_out, sf_out,
               per_token_scale, global_scale, eps, global_scale_inv);
    }
  }"""
    src = src.replace(tail, wrap + tail)
    d = os.path.join(
        os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir(), "dmoe6_jitsrc"
    )
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "norm_fp4_quant_early_g3.cuh")
    # every rank of a server writes the same text: write a private copy, then rename it into place (atomic)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(src)
    os.replace(tmp, path)
    threads = M._num_threads(hidden)
    args = make_cpp_args(hidden, threads, is_arch_support_pdl())
    mod = load_jit(
        "dmoe6_norm_fp4_quant_early_g3",
        *args,
        cuda_files=[path],
        cuda_wrappers=[
            (
                "run_quant_static",
                f"MuseSparkNormFp4Quant<{args}, true, false, true>::run",
            ),
            (
                "run_quant_static_gated",
                f"MuseSparkNormFp4Quant<{args}, true, false, true>::run_gated",
            ),
        ],
    )
    return mod


_MOD = {}


def quant(
    x: torch.Tensor,
    weight,
    eps: float,
    global_scale: torch.Tensor,
    gate=None,
    epoch=None,
    mode: int = 0,
    err=None,
):
    """``fused_norm_fp4_quant_static(x, weight, eps, global_scale)`` with the early trigger; ``mode`` 1/2 gates it
    (see the module docstring; ``err`` int32 [>= 3] counts gate timeouts in err[2], by default the persistent
    experts' per-device counter). Returns ``(fp4 [M, K/2] u8, sf [M, K/16] u8)``."""
    m, hidden = x.shape
    mod = _MOD.get(hidden)
    if mod is None:
        mod = _MOD[hidden] = module(hidden)
    fp4 = torch.empty(m, hidden // 2, dtype=torch.uint8, device=x.device)
    sf = torch.empty(m, hidden // 16, dtype=torch.uint8, device=x.device)
    if m == 0:
        return fp4, sf
    gs = global_scale.reshape(1)
    if mode:
        if epoch is None:
            epoch = gate
        if err is None:
            from .persistent_experts import _route_errors

            err = _route_errors(x.device)
        mod.run_quant_static_gated(
            x,
            weight,
            None,
            fp4,
            sf,
            None,
            gs,
            float(eps),
            0.0,
            gate,
            epoch,
            err,
            int(mode),
        )
    else:
        mod.run_quant_static(x, weight, None, fp4, sf, None, gs, float(eps), 0.0)
    return fp4, sf
