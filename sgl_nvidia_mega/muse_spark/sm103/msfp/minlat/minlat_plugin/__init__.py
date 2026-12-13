# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""minlat: run the TP4 / TP8-only Muse Spark decode fast paths at TP world 16 (TEP16).

SGLang gates three world-generic kernels to tp_size in (4, 8). For the worlds in WORLDS this plugin:

  finalize AR   MuseSpark1xModel.__init__ (AFTER): build the FinalizePushWorkspace (fused MoE finalize + push
                all-reduce, CuTe DSL, world is a constexpr) and hand it to every MoE layer.
  projection AG (a) reserve the projection slot (MAX_TOKENS x N x 2 B) at these worlds too,
                (b) gemm_ag_supported: also accept these worlds on sm_103 (multicast all-gather is world-generic),
                (c) MuseSpark1xMoE._forward_experts: take the pre-expert gemm_ag path at these worlds (the stock gate
                    reads self.tp_size in (4, 8); the hook presents tp_size=8 to that method only -- it is the
                    method's only tp_size read).

Numerics: the column-sharded projection + gather and the fused finalize / AR change the accumulation order only.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/arch/__init__.py": ("current_arch",),
    "kernels/ops/communication/muse_spark_all_gather.py": (
        "MAX_TOKENS",
        "_VEC",
    ),
    "srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "CustomAllReduceV2",
    ),
    "srt/distributed/device_communicators/symm_workspace.py": (
        "is_multicast_supported",
    ),
    "srt/layers/communication/muse_spark_finalize_workspace.py": (
        "FinalizePushWorkspace",
    ),
    "srt/layers/communication/muse_spark_gemm_ag.py": (
        "MAX_TOKENS",
        "_LEASE",
        "_PROJECTION_SLOT_BYTES",
        "muse_workspace",
        "reserve_projection_workspace",
    ),
    "srt/layers/dp_attention.py": ("is_dp_attention_enabled",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": ("get_parallel",),
}


logger = logging.getLogger("minlat_plugin")

WORLDS = frozenset(
    {16}
)  # TP worlds the fast paths are extended to (runtime/slots.MINLAT_TP)

# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    """Slot ``minlat`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks register on GB300
    and pass through when it does not run."""
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("minlat")


def _model_init_after(result, self, *args, **kwargs):
    import torch
    from sglang.srt.layers.dp_attention import is_dp_attention_enabled
    from sglang.srt.runtime_context import get_parallel

    if not _on():
        return None
    p = get_parallel()
    if (
        getattr(self, "_finalize_ar_workspace", None) is not None
        or p.tp_size not in WORLDS
    ):
        return None
    if (
        p.moe_ep_size != p.tp_size
        or is_dp_attention_enabled()
        or torch.cuda.get_device_capability()[0] != 10
    ):
        logger.warning(
            "minlat: finalize-AR lift skipped (ep %s tp %s)", p.moe_ep_size, p.tp_size
        )
        return None
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.communication.muse_spark_finalize_workspace import (
        FinalizePushWorkspace,
    )
    from sglang.srt.layers.communication.muse_spark_gemm_ag import muse_workspace

    moe_layers = [layer.mlp for layer in self.layers if layer.is_moe_layer]
    comm = p.tp_group.ca_comm
    if not moe_layers or not isinstance(comm, CustomAllReduceV2) or comm.disabled:
        logger.warning(
            "minlat: finalize-AR lift skipped (no MoE layers or no custom AR v2)"
        )
        return None
    hd = moe_layers[0].expert_hidden_size
    if hd <= 0 or hd % 256:
        return None
    lease = muse_workspace()
    if lease is None:
        logger.warning("minlat: finalize-AR lift skipped (no muse workspace lease)")
        return None
    ws = FinalizePushWorkspace(
        lease,
        comm,
        hidden_dim=hd,
        device_group=p.tp_group.device_group,
        multicast=comm.world_size > 4,
    )
    self._finalize_ar_workspace = ws
    for m in moe_layers:
        m.set_finalize_ar_workspace(ws)
    logger.warning(
        "minlat: finalize-AR fusion ENABLED at TP%d (%d MoE layers, slot %d B)",
        p.tp_size,
        len(moe_layers),
        lease.request.push_slot_bytes,
    )
    return None


def _moe_init_after(result, self, *args, **kwargs):
    import torch

    if not _on():
        return None
    if (
        getattr(self, "pre_expert_proj", None) is not None
        and getattr(self, "tp_size", 0) in WORLDS
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (10, 3)
    ):
        import sglang.srt.layers.communication.muse_spark_gemm_ag as g

        g.reserve_projection_workspace(max(self.expert_hidden_size, self.hidden_size))
    return None


def _reserve_projection_workspace_around(original, n: int) -> None:
    """AROUND muse_spark_gemm_ag.reserve_projection_workspace: the stock declaration with the world gate widened to
    (4, 8) + WORLDS; outside that gate the stock function runs (its own gate, a subset of this one, is then false too,
    so it declares nothing).

    The two names written below are the module state the stock function itself declares (``global _LEASE,
    _PROJECTION_SLOT_BYTES``; ``muse_workspace`` requests its lease with ``max(v2 slot, _PROJECTION_SLOT_BYTES)`` and a
    dropped lease is requested again at the next call). They are written only inside this hook on that function, by
    the stock rule; declaring the slot any other way would need a copy of ``muse_workspace`` and its lease cache."""
    import sglang.srt.layers.communication.muse_spark_gemm_ag as g
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        is_multicast_supported,
    )
    from sglang.srt.runtime_context import get_parallel

    tp_group = get_parallel().tp_group
    if not (
        _on()
        and get_parallel().tp_size in ({4, 8} | WORLDS)
        and n in (4096, 8192)
        and is_multicast_supported(tp_group.cpu_group, tp_group.device)
    ):
        return original(n)
    g._PROJECTION_SLOT_BYTES = max(g._PROJECTION_SLOT_BYTES, g.MAX_TOKENS * n * 2)
    if (
        g._LEASE is not None
        and g._LEASE.request.push_slot_bytes < g._PROJECTION_SLOT_BYTES
    ):
        g._LEASE = None


def _gemm_ag_supported_around(original, comm, x, weight) -> bool:
    """AROUND muse_spark_all_gather.gemm_ag_supported: the stock answer, or a world in WORLDS on sm_103 (multicast
    all-gather is world-generic) under the stock's common conditions, i.e. the stock body with ``world_size in (4, 8)``
    widened to ``{4, 8} | WORLDS`` in the sm_103 term; the stock's other terms come from the stock function itself."""
    if original(comm, x, weight):
        return True
    if not _on():
        return False
    import sglang.kernels.ops.communication.muse_spark_all_gather as a
    import torch
    from sglang.kernels.arch import current_arch

    if (
        comm is None
        or not comm.has_multicast
        or comm.world_size < 2
        or comm.world_size not in WORLDS
    ):
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or x.dim() != 2:
        return False
    m, k = x.shape
    n = weight.shape[0]
    return (
        1 <= m <= a.MAX_TOKENS
        and n in (4096, 8192)
        and current_arch().is_sm(10, 3)
        and weight.shape[1] == k
        and n % (comm.world_size * a._VEC) == 0
        and m * n * 2 <= comm.request.push_slot_bytes
        and weight.is_contiguous()
    )


def _forward_experts_around(original, self, *args, **kwargs):
    tp = getattr(self, "tp_size", None)
    if tp in WORLDS and _on():
        self.tp_size = 8
        try:
            return original(self, *args, **kwargs)
        finally:
            self.tp_size = tp
    return original(self, *args, **kwargs)


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xModel.__init__",
        _model_init_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.communication.muse_spark_gemm_ag.reserve_projection_workspace",
        _reserve_projection_workspace_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.communication.muse_spark_all_gather.gemm_ag_supported",
        _gemm_ag_supported_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE.__init__",
        _moe_init_after,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts",
        _forward_experts_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning(
        "minlat plugin loaded: %s (worlds %s)",
        ["finalize_ar", "proj_ag"],
        sorted(WORLDS),
    )
