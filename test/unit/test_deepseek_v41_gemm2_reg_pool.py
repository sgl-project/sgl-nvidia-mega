# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot gemm2_reg_pool on CPU: needs gemm2_pipe, and asks the MoE build (target and draft)
for the pipelined GEMM2 at the 96-register cap. The kernels are checked bit for bit in
test/kernels/test_deepseek_v41_moe_gemm2_pipe.py (build "pool")."""

from sgl_nvidia_mega.deepseek_v41 import moe, runtime
from sgl_nvidia_mega.deepseek_v41.sm103.moe import routed_expert_gemm as reg


def test_the_slot_needs_gemm2_pipe(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"moe", "gemm2_reg_pool"}))
    assert any("needs slot 'gemm2_pipe'" in r for r in runtime.slot_reasons())
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset({"moe", "gemm2_pipe", "gemm2_reg_pool"})
    )
    assert runtime.slot_reasons() == []


def test_gemm2_options():
    assert moe.gemm2_options(set()) == dict(
        gemm2_pipe=False, gemm2_registers=0, gemm2_k128=False
    )
    assert moe.gemm2_options({"gemm2_pipe"}) == dict(
        gemm2_pipe=True, gemm2_registers=0, gemm2_k128=False
    )
    assert moe.gemm2_options({"gemm2_reg_pool"}) == dict(
        gemm2_pipe=False, gemm2_registers=0, gemm2_k128=False
    )
    assert moe.gemm2_options({"gemm2_pipe", "gemm2_reg_pool"}) == dict(
        gemm2_pipe=True, gemm2_registers=96, gemm2_k128=False
    )
    assert moe.gemm2_options({"gemm2_pipe", "gemm2_k128_3cta"}) == dict(
        gemm2_pipe=True, gemm2_registers=0, gemm2_k128=True
    )
    assert moe.gemm2_options(
        {"gemm2_pipe", "gemm2_reg_pool", "gemm2_k128_3cta"}
    ) == dict(gemm2_pipe=True, gemm2_registers=96, gemm2_k128=True)


def test_the_cap_replaces_the_launch_bound():
    source = 'extern "C" __global__ __launch_bounds__(512, 1) void k() {}'
    assert reg.register_pool(source, 96) == (
        'extern "C" __global__ __maxnreg__(96) void k() {}'
    )


def test_gemm2_k128_dispatch_boundaries():
    assert not reg.gemm2_k128_applies(reg.GEMM2_K128_MIN_CTAS - 1)
    assert reg.gemm2_k128_applies(reg.GEMM2_K128_MIN_CTAS)
    assert reg.gemm2_k128_applies(reg.GEMM2_K128_MAX_CTAS)
    assert not reg.gemm2_k128_applies(reg.GEMM2_K128_MAX_CTAS + 1)
    # 1-row decode (top_k=6 -> 6 CTAs) is outside K128; 5-row draft (15 CTAs) and
    # 6-row verify (36 CTAs) are inside.
    assert not reg.gemm2_k128_applies(reg.max_ctas(1, 6, 192))
    assert reg.gemm2_k128_applies(reg.max_ctas(5, 3, 128))
    assert reg.gemm2_k128_applies(reg.max_ctas(6, 6, 192))


def test_gemm1_2cta_dispatch_boundaries():
    assert not reg.gemm1_2cta_applies(reg.GEMM1_2CTA_MIN_CTAS - 1)
    assert reg.gemm1_2cta_applies(reg.GEMM1_2CTA_MIN_CTAS)
    assert not reg.gemm1_2cta_applies(reg.max_ctas(1, 6, 192))
    assert not reg.gemm1_2cta_applies(reg.max_ctas(2, 6, 192))
    assert reg.gemm1_2cta_applies(reg.max_ctas(3, 6, 192))
    assert reg.gemm1_2cta_applies(reg.max_ctas(6, 6, 192))
    assert reg.gemm1_2cta_applies(reg.max_ctas(48, 6, 192))


def test_gemm1_2cta_smem_budget():
    # GB300 (SM103) max dynamic SMEM per SM is 227 KiB (232,448 B).
    # Two gemm1_2cta CTAs co-reside on one SM.
    assert reg.GEMM1_2CTA_SMEM_BYTES == 111616
    assert 2 * reg.GEMM1_2CTA_SMEM_BYTES <= 227 * 1024


def test_gemm2_k128_smem_budget():
    # Two 6-stage gemm2_k128 CTAs co-reside on one GB300 (SM103) SM.
    assert reg.GEMM2_K128_SMEM_BYTES == 111616
    assert 2 * reg.GEMM2_K128_SMEM_BYTES <= 227 * 1024
