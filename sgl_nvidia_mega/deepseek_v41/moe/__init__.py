# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MoE step over a layer's MoE block weights (owner: MoE lane): router gate,
top-k, the routed experts (the GEMM pair at 1-48 rows, else FlashInfer's MoE), the
shared expert on the side stream, and a deferred finalize.

``step`` returns the MoE output in the form ``boundary.post(layer, "ffn")`` takes
(SGLang's MoE pieces or deferred finalize, as with ``leave_output_sum=True``).
Today it is the stock step (``moe/step.py``).
"""

from __future__ import annotations

import logging

from sgl_nvidia_mega.deepseek_v41 import arch
from sgl_nvidia_mega.deepseek_v41.moe import routed
from sgl_nvidia_mega.deepseek_v41.moe.step import step

logger = logging.getLogger(__name__)


def gemm2_options(slots) -> dict:
    """The routed GEMM2 build the slots ask for (slot gemm2_pipe; slot gemm2_reg_pool:
    that build capped at GEMM2_POOL_REGISTERS per thread)."""
    from sgl_nvidia_mega.deepseek_v41.runtime import arch_takes

    GEMM2_POOL_REGISTERS = arch.kernel_module(
        "moe.routed_expert_gemm"
    ).GEMM2_POOL_REGISTERS

    pipe = "gemm2_pipe" in slots
    registers = GEMM2_POOL_REGISTERS if pipe and "gemm2_reg_pool" in slots else 0
    # slot gemm2_k128_3cta: a build option of sm103's routed GEMM only (SM103_ONLY_SLOTS)
    gemm2_k128 = pipe and "gemm2_k128_3cta" in slots and arch_takes("gemm2_k128_3cta")
    return dict(gemm2_pipe=pipe, gemm2_registers=registers, gemm2_k128=gemm2_k128)


def gemm2_pool_summary(bound: routed.Bound) -> str:
    """The register-pool GEMM2 as built: its cap, registers and spill bytes per thread."""
    kernel_registers = arch.kernel_module("moe.routed_expert_gemm").kernel_registers

    gemms = [s.gemm for s in bound.slots.values() if s.gemm.gemm2_registers]
    if not gemms:
        return "off"
    regs, local = kernel_registers(gemms[0].gemm2_pipe)
    return (
        f"cap {gemms[0].gemm2_registers} in {len(gemms)} layers, {regs} registers "
        f"and {local} spill bytes per thread"
    )


def build(model, ctx, group) -> routed.Bound:
    """The routed-expert GEMM pair of every MoE layer (slot ``moe``; slot ``gate``:
    its fast top-k); the result is ``st.bound["moe"]``."""
    from sgl_nvidia_mega.deepseek_v41.runtime import (
        SLOTS,
        decode_shape,
        default_takes,
        target_layers,
    )

    gate_route_release = arch.kernel_module("moe.router_mma").gate_route_release

    if "moe" not in SLOTS:
        return routed.Bound(reason="stock (SGLANG_NVIDIA_MEGAKERNEL_SLOTS)")
    # slot moe_front: the target layers' router, top-k, route record and
    # routed-input quant in one launch (default_takes: a default start takes it on Rubin
    # at the TP4 decode shape and at attention TP8 with the MoE at TP8,
    # TP4_DECODE_DEFAULT_SLOTS and TP8_MOE_TP8_DEFAULT_SLOTS)
    front = "moe_front" in SLOTS and default_takes(
        "moe_front", *decode_shape(target_layers(model))
    )
    bound = routed.build(
        model,
        group,
        gate_topk="gate" in SLOTS,
        shared_ll="shared_ll" in SLOTS,
        widths=ctx.widths,
        front="moe_front" if front else "",
        **gemm2_options(SLOTS),
    )
    logger.info(
        "NVIDIA megakernel: DeepSeek-V4.1 MoE: routed experts on the GEMM pair in %d "
        "layers, fast gate in %d, shared expert on the low-latency GEMM in %d (%s; "
        "shared_ll: %s); early router (gate_route_early, top-k releases GEMM1 at "
        "GATE_ROUTE_RELEASE %d) in %d (%s); 2-stage router (router_2stage_quant) in %d",
        len(bound.slots),
        sum(s.gate for s in bound.slots.values()),
        sum(s.shared is not None for s in bound.slots.values()),
        bound.reason or "built",
        bound.shared_reason or "built",
        gate_route_release(),
        sum(s.router is not None for s in bound.slots.values()),
        bound.router_reason or "built",
        sum(s.gemm.router_2stage_spec is not None for s in bound.slots.values()),
    )
    if front:
        logger.info(
            "NVIDIA megakernel: DeepSeek-V4.1 MoE: moe_front (router, top-k, "
            "route record and routed-input quant in one launch) on %d layers (%s)",
            sum(
                getattr(s.gemm, "front_router", None) is not None
                for s in bound.slots.values()
            ),
            bound.front_reason or "built",
        )
    if "gemm2_reg_pool" in SLOTS:
        logger.info(
            "NVIDIA megakernel: DeepSeek-V4.1 MoE: GEMM2 register pool "
            "(gemm2_reg_pool): %s",
            gemm2_pool_summary(bound),
        )
    return bound


__all__ = ["build", "gemm2_options", "gemm2_pool_summary", "step"]
