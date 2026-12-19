# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""E1-R: SGLang's ``norm_fp4_quant`` (MuseSpark expert-input RMS norm + static NVFP4 quant) in its early-trigger form
(``fused_norm_fp4_quant_static_early``), bitwise the stock kernel's bytes:

* PDLTriggerSecondary right after PDLWaitPrimary: the expert kernel launches as soon as the all-gather is done,
  overlapping its prologue with the quantization;
* ``gate_mode`` 1 / 2: one extra CTA holds the trigger until the router has completed (mode 2: ``gate`` is the RK-PUB
  ctl row, ready[b][q] == ctl[0]) or the tagged ids are published (mode 1: ``gate`` is the tag words, ``gate_epoch``
  CTA 0's counter). The expert kernel (1 CTA/SM on every SM) spins on route_pub's tags; without the gate it can be
  resident before the router (full-SMEM split-K clusters) got SMs and deadlock. The gate waits at most 2 ms and then
  counts a timeout in ``gate_err[2]``;
* the row CTAs are unchanged: the gate never delays the quantization.
"""

from __future__ import annotations

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py": (
        "fused_norm_fp4_quant_static_early",
        "fused_norm_fp4_quant_static_early(gate_mode)",
        "fused_norm_fp4_quant_static_early(gate)",
        "fused_norm_fp4_quant_static_early(gate_epoch)",
        "fused_norm_fp4_quant_static_early(gate_err)",
    ),
}
# These names land with sglang PR <S19b>; until then the contract test reports them as pending
SGLANG_REQUIRES = {
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py:fused_norm_fp4_quant_static_early": "sglang PR <S19b>",
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py:fused_norm_fp4_quant_static_early(gate_mode)": "sglang PR <S19b>",
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py:fused_norm_fp4_quant_static_early(gate)": "sglang PR <S19b>",
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py:fused_norm_fp4_quant_static_early(gate_epoch)": "sglang PR <S19b>",
    "kernels/ops/layernorm/muse_spark_rmsnorm_nvfp4_quant.py:fused_norm_fp4_quant_static_early(gate_err)": "sglang PR <S19b>",
}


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
    from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import (
        fused_norm_fp4_quant_static_early,
    )

    if not mode:
        return fused_norm_fp4_quant_static_early(x, weight, eps, global_scale)
    if epoch is None:
        epoch = gate
    if err is None:
        from .persistent_experts import _route_errors

        err = _route_errors(x.device)
    return fused_norm_fp4_quant_static_early(
        x,
        weight,
        eps,
        global_scale,
        gate_mode=int(mode),
        gate=gate,
        gate_epoch=epoch,
        gate_err=err,
    )
