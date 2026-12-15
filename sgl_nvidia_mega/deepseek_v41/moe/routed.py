# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The routed experts of a MoE layer on the GEMM pair (``sm103/moe``), reading SGLang's
loaded MXFP4 experts in place, and the router's top-k on the fast gate kernel
(``gate_topk.cu``) where it reproduces the router bit for bit. Under expert parallelism
the pair holds the rank's window of experts and drops the slots routed elsewhere, as
SGLang's FlashInfer routed MoE does (``local_expert_offset``)."""

from __future__ import annotations

import logging

import msgspec
import torch

from sgl_nvidia_mega.deepseek_v41 import arch
from sgl_nvidia_mega.deepseek_v41.runtime import bench

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/moe/topk.py": (
        "_RENORMALIZE_SUM_EPSILON",
        "topk_config",
        "routed_scaling_factor",
        "apply_routed_scaling_factor_on_output",
        "correction_bias_for_dtype",
        "scoring_func",
        "renormalize",
        "num_shared_topk_slots",
        "use_grouped_topk",
        "custom_routing_function",
        "correction_bias",
        "topk_ids",
        "topk_weights",
    ),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "FlashInferTrtllmDeferredFinalizeOutput",
        "gemm2_out",
        "expert_weights",
        "expanded_idx_to_permuted_idx",
        "top_k",
    ),
    "srt/layers/quantization/mxfp4_flashinfer_trtllm_moe.py": (
        "Mxfp4FlashinferTrtllmMoEMethod",
        "routed_hidden_size",
        "quantize_routed_input",
        "_gemm1_clamp_limit_tensor",
        # localize: the w13 parameters the bind writes (``.data``)
        "w13_weight",
        "w13_weight_scale_inv",
        '"w2_weight_scale_inv"',
    ),
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "num_local_experts",
        "moe_ep_rank",
        "num_experts",
        "top_k",
        "quant_method",
        "uses_expert_location",
    ),
    # router_experts: the layer's slots less SGLang's redundant experts;
    # localize: the features that hold or publish the weights' addresses before the bind
    "srt/runtime_context.py": (
        "get_exec",
        "get_model",
        "get_parallel",
        "remote_instance_transfer_engine_enabled",
    ),
    "srt/arg_groups/fields/*.py": (
        "ep_num_redundant_experts",
        '"exec.features"',
        "weight_cache_mode",
        "enable_memory_saver",
        "enable_weights_cpu_backup",
        "dwdp_size",
        "enable_elastic_expert_backup",
    ),
    "srt/models/deepseek_v2.py": (
        "e_score_correction_bias_vl",
        "is_hash",
        "alt_stream",
        "num_fused_shared_experts",
        "layer_id",
    ),
    "srt/configs/deepseek_v4.py": ("image_token_id",),
    "srt/models/deepseek_v4.py": ("mlp", "layers", "start_layer", "end_layer"),
}


class _GateTopK(msgspec.Struct):
    """The router's logits and routing inputs, for gate_topk.cu inside the routed call."""

    router_logits: torch.Tensor | None
    bias: torch.Tensor
    scale: float
    num_valid: object  # a 1-element int32 tensor, or None when every row is valid
    alt: object
    eps: float


class _FrontTopK(msgspec.Struct):
    """Slots draft_moe_front / moe_front: the routed input and the routing inputs,
    for the one launch of the router, the top-k, the record and the quant inside the
    routed call."""

    x: torch.Tensor
    bias: torch.Tensor
    scale: float
    num_valid: object
    alt: object
    eps: float


class MoeSlot:
    """One MoE layer's routed-expert pair: the router's top-k (fast gate) and the
    routed experts, returning SGLang's deferred-finalize output; with slot shared_ll,
    its shared expert on the low-latency GEMM (``shared``, else None); with slot
    gate_route_early, the router GEMM that releases the top-k once its weight loads are issued (``router``,
    an ``EarlyRouter``, else None)."""

    # the slot whose MoE front this layer's pair bound (_bind_front:
    # draft_moe_front on the DSpark draft's stages, moe_front on the target's layers)
    front_slot = "draft_moe_front"

    def __init__(
        self, mlp: torch.nn.Module, gemm, *, gate: bool, shared=None, router=None
    ):
        from sglang.srt.layers.moe.topk import _RENORMALIZE_SUM_EPSILON

        self.mlp, self.gemm, self.gate, self.shared = mlp, gemm, gate, shared
        self.router = router
        config = mlp.topk.topk_config
        self.scale = (
            float(config.routed_scaling_factor)
            if config.apply_routed_scaling_factor_on_output
            and config.routed_scaling_factor is not None
            else 1.0
        )
        self.bias = config.correction_bias_for_dtype(torch.float32) if gate else None
        self.eps = _RENORMALIZE_SUM_EPSILON
        # benchmark only (runtime/bench.py): the layer's fixed routing, else None
        self.fixed = bench.bind_fixed(mlp, gemm, self.bias, self.scale)
        # benchmark only: the fast gate's ids in a buffer the step stamps can read
        # after the graph's replay (None without them)
        self.ids_out = bench.ids_buffer(gemm.max_rows, gemm.top_k, gemm.clamp.device)

    def select(
        self,
        router_logits: torch.Tensor,
        input_ids_global: torch.Tensor | None,
        num_token_non_padded: torch.Tensor | None,
        use_vision_topk: bool,
    ) -> _GateTopK:
        if not self.gemm.supports_gate_topk(router_logits, self.bias):
            raise RuntimeError(
                f"NVIDIA megakernel: the fast gate cannot take router logits "
                f"{router_logits.dtype} {tuple(router_logits.shape)}"
            )
        if self.fixed is not None:
            router_logits = self.fixed.router_logits(router_logits)
        alt, eps = None, 0.0
        if use_vision_topk:
            # vision routing: image tokens rank with the alternate bias
            alt = (
                self.mlp.gate.e_score_correction_bias_vl,
                input_ids_global,
                int(self.mlp.config.image_token_id),
            )
            eps = self.eps
        # None (no padded rows) launches no fill kernel, which would break the PDL chain
        return _GateTopK(
            router_logits, self.bias, self.scale, num_token_non_padded, alt, eps
        )

    def select_2stage(
        self,
        input_ids_global: torch.Tensor | None,
        num_token_non_padded: torch.Tensor | None,
        use_vision_topk: bool,
    ) -> _GateTopK:
        alt, eps = None, 0.0
        if use_vision_topk:
            alt = (
                self.mlp.gate.e_score_correction_bias_vl,
                input_ids_global,
                int(self.mlp.config.image_token_id),
            )
            eps = self.eps
        return _GateTopK(None, self.bias, self.scale, num_token_non_padded, alt, eps)

    def router_2stage_quant(
        self, x: torch.Tensor, input_ids_global, use_vision_topk: bool
    ) -> bool:
        """Slot router_2stage_quant serves this call: fused 2-stage PDL router+quant+route."""
        return (
            self.gemm.router_2stage_spec is not None
            and self.fixed is None
            and self.router is not None
            and self.router.serves(x)
            and self.quant_in_gate(x, input_ids_global, use_vision_topk)
        )

    def early_router(self, x: torch.Tensor, input_ids_global, use_vision_topk: bool):
        """Slot gate_route_early serves this call: the layer's early router (else None),
        only where the one-launch top-k + route (gate_route) follows it, which reads the
        logits after its PDL wait."""
        if (
            self.router is None
            or not self.gate
            or not self.router.serves(x)
            or not self.gemm.serves_gate_route(
                x.shape[0], input_ids_global if use_vision_topk else None
            )
        ):
            return None
        return self.router

    def _alt(self, input_ids_global, use_vision_topk: bool):
        """(alt, eps): vision routing's alternate bias and renormalize epsilon, as
        ``select`` passes them."""
        if not use_vision_topk:
            return None, 0.0
        return (
            self.mlp.gate.e_score_correction_bias_vl,
            input_ids_global,
            int(self.mlp.config.image_token_id),
        ), self.eps

    def front_serves(
        self, x: torch.Tensor, input_ids_global, use_vision_topk: bool
    ) -> bool:
        """Slot draft_moe_front / moe_front (``front_slot``) serves this call
        (where the early router and the top-k's routed-input quant would): one launch for
        the router, the top-k, the record and the quant."""
        serves_front = getattr(self.gemm, "serves_front", None)
        return (
            self.router is not None
            and self.gate
            and serves_front is not None
            and serves_front(
                x.shape[0], input_ids_global if use_vision_topk else None, x
            )
        )

    def select_front(
        self,
        x: torch.Tensor,
        input_ids_global,
        num_token_non_padded,
        use_vision_topk: bool,
    ) -> _FrontTopK:
        """Slots draft_moe_front / moe_front: the routed call's inputs; ``run``
        launches the front and the GEMMs."""
        alt, eps = self._alt(input_ids_global, use_vision_topk)
        return _FrontTopK(x, self.bias, self.scale, num_token_non_padded, alt, eps)

    def quant_in_gate(
        self, x: torch.Tensor, input_ids_global, use_vision_topk: bool
    ) -> bool:
        """Slot gate_route_quant serves this call: the fast top-k's launch quantizes the
        routed input itself, so the caller issues no routed-input quant."""
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            routed_hidden_size,
        )

        return (
            self.gate
            and routed_hidden_size(self.mlp.experts) == x.shape[-1]
            and self.gemm.serves_gate_route_quant(
                x.shape[0], input_ids_global if use_vision_topk else None, x
            )
        )

    def run(
        self,
        x: torch.Tensor,
        topk_output,
        pre_quant_input,
        quant_in_gate=False,
        early=False,
        router_2stage=False,
    ):
        """``quant_in_gate`` (``quant_in_gate``'s answer, no ``pre_quant_input``): the
        top-k launch writes the routed input's MXFP8 (slot gate_route_quant); ``early``:
        the early router (``early_router``) launched the logits (slot gate_route_early);
        ``router_2stage``: fused 2-stage PDL router+quant+route (slot router_2stage_quant)."""
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            FlashInferTrtllmDeferredFinalizeOutput,
        )
        from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
            routed_hidden_size,
        )

        experts = self.mlp.experts
        ready = None
        if quant_in_gate:
            if pre_quant_input is not None or not isinstance(
                topk_output, (_GateTopK, _FrontTopK)
            ):
                raise RuntimeError(
                    "NVIDIA megakernel: slot gate_route_quant takes the fast top-k "
                    "without a pre-quantized input"
                )
            x_q = x_s = None
        elif pre_quant_input is not None:
            x_q, x_s, ready = pre_quant_input
        else:
            x_q, x_s = experts.quant_method.quantize_routed_input(
                x, routed_hidden_size(experts)
            )
        if ready is not None:
            # before the top-k, as SGLang joins it: between the route kernel and GEMM1
            # the join would cost GEMM1 its PDL early launch
            torch.cuda.current_stream().wait_event(ready)
        if isinstance(topk_output, _FrontTopK):
            # slots draft_moe_front / moe_front: the router, top-k, record and
            # quant at once
            rows, weights, permuted, ids = self.gemm.front_and_gemms(
                topk_output.x,
                topk_output.bias,
                topk_output.scale,
                topk_output.num_valid,
                alt=topk_output.alt,
                renormalize_epsilon=topk_output.eps,
                **({"ids_out": self.ids_out} if self.ids_out is not None else {}),
            )
            persistent = self.ids_out is not None
        elif isinstance(topk_output, _GateTopK):
            if router_2stage:
                rows, weights, permuted, ids = self.gemm.router_2stage_quant_and_gemms(
                    x,
                    self.router,
                    topk_output.bias,
                    topk_output.scale,
                    topk_output.num_valid,
                    alt=topk_output.alt,
                    renormalize_epsilon=topk_output.eps,
                    **({"ids_out": self.ids_out} if self.ids_out is not None else {}),
                )
            else:
                rows, weights, permuted, ids = self.gemm.gate_topk_and_gemms(
                    x_q,
                    x_s,
                    topk_output.router_logits,
                    topk_output.bias,
                    topk_output.scale,
                    topk_output.num_valid,
                    alt=topk_output.alt,
                    renormalize_epsilon=topk_output.eps,
                    **({"ids_out": self.ids_out} if self.ids_out is not None else {}),
                    **({"x": x} if quant_in_gate else {}),
                    early=early,
                )
            persistent = self.ids_out is not None
        else:
            ids, w = topk_output.topk_ids, topk_output.topk_weights
            # SGLang's top-k ids live in the graph's pool: the stamps read only a
            # fixed table there
            persistent = self.fixed is not None
            if self.fixed is not None:
                ids, w = self.fixed.topk(ids, w)
            rows, weights, permuted = self.gemm(x_q, x_s, ids, w)
        if persistent:
            bench.note_ids(ids, self.mlp.layer_id, self.gemm.router_experts)
        return FlashInferTrtllmDeferredFinalizeOutput(
            gemm2_out=rows,
            expert_weights=weights,
            # flat [rows * top_k] slot -> row map, as FlashInfer's routed MoE returns it
            expanded_idx_to_permuted_idx=permuted.view(-1),
            top_k=self.gemm.top_k,
        )

    def join_seam(self, routed) -> bool:
        """Slot moe_seam: end the shared expert's stream with the seam join when
        ``routed``'s GEMM2 wrote into the seam buffer (sm107/moe/persistent_pair.py)."""
        join = getattr(self.gemm, "join_seam", None)
        return join is not None and join(routed.gemm2_out)


class Bound(msgspec.Struct):
    """``moe.build``'s result: the slot of each layer whose pair built, by layer id,
    and why none was built ("" when built); why no shared expert took slot shared_ll;
    why a layer's router did not take slot gate_route_early ("" when every one did);
    likewise slots draft_moe_front / moe_front (``front_reason``)."""

    slots: dict = msgspec.field(default_factory=dict)
    reason: str = ""
    shared_reason: str = ""
    router_reason: str = ""
    front_reason: str = "not requested"


def shared_topk_slots(config) -> int:
    """The trailing top-k columns SGLang's router fills with fused shared experts:
    ``TopKConfig.num_shared_topk_slots``, named ``num_fused_shared_experts`` before
    SGLang split its two meanings; read by name so both serve."""
    slots = getattr(config, "num_shared_topk_slots", None)
    return getattr(config, "num_fused_shared_experts", 0) if slots is None else slots


def gate_applies(mlp: torch.nn.Module) -> bool:
    """The DSV4.1 router gate_topk.cu reproduces bit for bit."""
    warp_bias_layout_ok = arch.kernel_module(
        "moe.routed_expert_gemm"
    ).warp_bias_layout_ok

    config = mlp.topk.topk_config
    bias_vl = getattr(mlp.gate, "e_score_correction_bias_vl", None)
    return (
        not getattr(mlp, "is_hash", False)
        and config.scoring_func == "sqrtsoftplus"
        and getattr(config, "sqrtsoftplus_log1p", False)
        and config.renormalize
        and shared_topk_slots(config) == 0
        and not config.use_grouped_topk
        and config.custom_routing_function is None
        and config.correction_bias is not None
        and (bias_vl is None or bias_vl.dtype == torch.float32)
        # SGLang's warp router takes these biases (else it falls back to Triton)
        and warp_bias_layout_ok(config.correction_bias, bias_vl)
    )


def expert_offset(experts: torch.nn.Module) -> int:
    """The router id of the rank's first local expert, as SGLang's FlashInfer routed
    MoE takes it (``local_expert_offset``); 0 without expert parallelism."""
    return experts.moe_ep_rank * experts.num_local_experts


def router_experts(experts: torch.nn.Module) -> int:
    """The router's expert count: the layer's slots less SGLang's redundant ones."""
    from sglang.srt.runtime_context import get_exec

    if not experts.uses_expert_location:
        return experts.num_experts
    return experts.num_experts - get_exec().moe.ep_num_redundant_experts


def _redundant_holds_all(experts: torch.nn.Module) -> bool:
    routed = router_experts(experts)
    return experts.num_experts != routed and experts.num_local_experts == routed


def layer_weights(experts: torch.nn.Module, method, deal: bool):
    """The pair's (w13, w13 scales, w2, w2 scales), SwiGLU clamp, expert offset and deal
    group (-1: none). Under SGLang's balanced expert storage (every routed expert held,
    ``balanced_expert_storage``) slot moe_balanced deals each step's experts over the
    expert-parallel groups and the pair takes all of them; without the slot it takes the
    rank's EP window of the storage, as without that storage."""
    weights = (
        experts.w13_weight,
        experts.w13_weight_scale_inv,
        experts.w2_weight,
        experts.w2_weight_scale_inv,
    )
    clamp = method._gemm1_clamp_limit_tensor
    if deal and experts.moe_ep_size == 2 and _redundant_holds_all(experts):
        # --ep-num-redundant-experts = the routed count, trivial placement: each EP
        # rank's slots hold every routed expert in router-id order
        return weights, clamp, 0, int(experts.moe_ep_rank)
    if not getattr(experts, "balanced_expert_storage", False):
        return weights, clamp, expert_offset(experts), -1
    if not deal:
        return (
            tuple(experts.expert_window(w) for w in weights),
            clamp,
            expert_offset(experts),
            -1,
        )
    if experts.moe_ep_size != 2 or int(weights[0].size(0)) != experts.num_experts:
        raise ValueError(
            f"slot moe_balanced deals over two expert-parallel groups holding all "
            f"{experts.num_experts} experts, got EP {experts.moe_ep_size} and "
            f"{weights[0].size(0)} held"
        )
    # one SwiGLU limit for every expert (SGLang fills the window's tensor with it)
    clamp = clamp.repeat(experts.moe_ep_size)
    return weights, clamp, 0, int(experts.moe_ep_rank)


def build(
    model: torch.nn.Module,
    group,
    *,
    gate_topk: bool,
    shared_ll=False,
    widths=(),
    gemm2_pipe: bool = False,
    gemm2_registers: int = 0,
    gemm2_k128: bool = False,
    front: str = "",
) -> Bound:
    """A routed-expert GEMM pair per MoE layer; every rank agrees, or none is built.
    ``front``: "moe_front" (slot moe_front) or "" (none), as ``build_layers`` takes it."""
    m = model.model
    layers = [m.layers[i] for i in range(m.start_layer, m.end_layer)]
    localize(layers, group)
    return build_layers(
        layers,
        group,
        gate_topk=gate_topk,
        shared_ll=shared_ll,
        widths=widths,
        gemm2_pipe=gemm2_pipe,
        gemm2_registers=gemm2_registers,
        gemm2_k128=gemm2_k128,
        front=front,
    )


def _held_elsewhere() -> str:
    """The SGLang feature that holds, backs up or publishes the
    weights' addresses before the megakernel binds ("" for none): a copy at a new
    address would leave it on the old one."""
    from sglang.srt.runtime_context import (
        get_exec,
        get_model,
        get_parallel,
        remote_instance_transfer_engine_enabled,
    )

    features = get_exec().features
    if get_model().weight_cache_mode != "off":
        return f"the weight cache ({get_model().weight_cache_mode})"
    if features.enable_memory_saver:
        return "the memory saver"
    if features.enable_weights_cpu_backup:
        return "the weights' CPU backup"
    if remote_instance_transfer_engine_enabled():
        return "remote-instance weight transfer"
    if get_parallel().dwdp_size > 1:
        return "DWDP"
    if get_exec().moe.enable_elastic_expert_backup:
        return "the elastic expert backup"
    return ""


def localize(layers, group) -> None:
    """Where the wide pair serves (slots moe_persistent and moe_seam
    at the decode shape: the TP4 decode on Rubin), place the target MoE layers' w13 and
    scales by locality domain on GPUs with two, before anything binds their address:
    the wide GEMM1 then takes its localized build (sm107 persistent_pair.py). Same
    bytes, new addresses, the old copies back to the driver. Every rank agrees, or none
    places; one log line either way. Not on the draft: its MoE is not on the wide pair."""
    from sgl_nvidia_mega.deepseek_v41.runtime import decode_heads, default_takes

    gemms = arch.kernel_module("moe.routed_expert_gemm")
    place = getattr(gemms, "localize_w13", None)
    if place is None:
        return  # no localized GEMM1 on this architecture
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        Mxfp4FlashinferTrtllmMoEMethod,
    )

    experts = [
        layer.mlp.experts
        for layer in layers
        if isinstance(
            getattr(getattr(layer.mlp, "experts", None), "quant_method", None),
            Mxfp4FlashinferTrtllmMoEMethod,
        )
        and layer.mlp.alt_stream is not None
        and not layer.mlp.num_fused_shared_experts
    ]
    heads = decode_heads(layers)
    try:
        if not (
            default_takes("moe_persistent", heads) and default_takes("moe_seam", heads)
        ):
            reason = "no wide pair at this shape (moe_persistent, moe_seam)"
        else:
            reason = _held_elsewhere() or gemms.localize_reason(experts)
    except Exception as e:  # gathered, then no rank places
        reason = f"{type(e).__name__}: {e}"
    gathered = [None] * group.world_size
    torch.distributed.all_gather_object(gathered, reason, group=group.cpu_group)
    reasons = sorted({r for r in gathered if r})
    if reasons:
        logger.info(
            "NVIDIA megakernel: DeepSeek-V4.1 MoE: w13 not placed by locality domain "
            "(the wide GEMM1 stays unlocalized): %s",
            "; ".join(reasons),
        )
        return
    placed = place(experts)
    gib = 1 << 30
    free, reserved = placed["free"], placed["reserved"]
    logger.info(
        "NVIDIA megakernel: DeepSeek-V4.1 MoE: w13 of %d layers (%.2f GiB) placed by "
        "locality domain for the localized wide GEMM1; free %.2f -> "
        "lowest %.2f -> %.2f GiB, allocator reserved %.2f -> %.2f GiB",
        placed["layers"],
        placed["bytes"] / gib,
        free[0] / gib,
        free[1] / gib,
        free[2] / gib,
        reserved[0] / gib,
        reserved[1] / gib,
    )


def build_layers(
    layers,
    group,
    *,
    gate_topk: bool,
    shared_ll: bool = False,
    widths=(),
    gemm2_pipe: bool = False,
    gemm2_registers: int = 0,
    gemm2_k128: bool = False,
    front=False,
) -> Bound:
    """``build`` over a list of decoder layers (the target's, or the draft's stages),
    keyed by ``layer_id``. With ``shared_ll``, each built layer's shared expert on the
    low-latency GEMM where it applies, compiled for ``widths``; every rank agrees on
    those layers too, or none takes it. Slot gate_route: the fast top-k and the route
    record in one launch at 1-8 rows; slot gate_route_quant: that launch also quantizes
    the routed input; slot gate_route_early: the router GEMM ahead of that launch
    releases it once its weight loads are issued. ``front``: with those three, the router
    and that launch in one grid where the router has a front build (router_mma.py
    FRONT_VARIANTS), named by the slot that asks for it: True or "draft_moe_front" (the
    draft's build: the DSpark draft's router), "moe_front" (the target's: its router);
    False or "" for none."""
    from sgl_nvidia_mega.deepseek_v41.runtime import (
        SLOTS,
        decode_heads,
        default_takes,
        takes,
    )

    gate_route = "gate_route" in SLOTS
    gate_route_quant = "gate_route_quant" in SLOTS
    gate_route_early = "gate_route_early" in SLOTS
    # sm103's (SLOT_ARCHES): its router and route kernels have no sm107 build
    router_2stage_quant = takes("router_2stage_quant")
    deal = "moe_balanced" in SLOTS
    persistent = default_takes("moe_persistent", decode_heads(layers))
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        Mxfp4FlashinferTrtllmMoEMethod,
    )

    kernels = arch.kernel_module("moe.routed_expert_gemm")
    SERVED_MAX_ROWS = kernels.SERVED_MAX_ROWS
    RoutedExpertGemm = kernels.RoutedExpertGemm

    reason, slots = "", {}
    try:
        for layer in layers:
            i = layer.layer_id
            mlp = layer.mlp
            experts = mlp.experts
            method = experts.quant_method
            if not isinstance(method, Mxfp4FlashinferTrtllmMoEMethod):
                raise ValueError(f"layer {i}: experts on {type(method).__name__}")
            if mlp.alt_stream is None or mlp.num_fused_shared_experts:
                continue  # SGLang's dual-stream order does not apply
            weights, clamp, offset, deal_group = layer_weights(experts, method, deal)
            # gemm2_k128 is a build option of sm103's routed GEMM only (slot
            # gemm2_k128_3cta, SM103_ONLY_SLOTS: moe.gemm2_options asks for it there only)
            use_k128 = gemm2_k128 and (
                not widths
                or any(
                    kernels.gemm2_k128_applies(
                        kernels.max_ctas(w, experts.top_k, weights[0].size(0))
                    )
                    for w in widths
                )
            )
            gemm = RoutedExpertGemm(
                *weights,
                clamp,
                top_k=experts.top_k,
                max_rows=SERVED_MAX_ROWS,
                gate_topk=gate_topk,
                router_experts=router_experts(experts),
                expert_offset=offset,
                deal_group=deal_group,
                gate_route=gate_route,
                gate_route_quant=gate_route_quant,
                gemm2_pipe=gemm2_pipe,
                gemm2_registers=gemm2_registers,
                **({"gemm2_k128": True} if use_k128 else {}),
            )
            if persistent and hasattr(gemm, "bind_persistent"):
                gemm.bind_persistent()  # slot moe_persistent (sm107, MoE TP8 / TP4)
            gate = gate_topk and gemm.gate_topk_kernel is not None and gate_applies(mlp)
            slots[i] = MoeSlot(mlp, gemm, gate=gate)
    except Exception as e:  # gathered, then the slot is off on every rank
        reason, slots = f"{type(e).__name__}: {e}", {}
    router_reason = (
        _bind_router(slots, router_2stage=router_2stage_quant and gate_route_quant)
        if gate_route_early and gate_route
        else "not requested"
    )
    front_reason = (
        _bind_front(slots, "draft_moe_front" if front is True else front)
        if front and gate_route and gate_route_early and gate_route_quant
        else "not requested"
    )
    shared_reason = _bind_shared(slots, widths) if shared_ll else "not requested"
    shared = sorted(i for i, s in slots.items() if s.shared is not None)
    gathered = [None] * group.world_size
    torch.distributed.all_gather_object(
        gathered, (reason, sorted(slots), shared), group=group.cpu_group
    )
    failed = [f"rank {r}: {e}" for r, (e, _, _) in enumerate(gathered) if e]
    if failed or any(s != sorted(slots) for _, s, _ in gathered):
        reason = (
            "; ".join(failed) or f"the ranks disagree on the MoE layers: {gathered}"
        )
        slots = {}
    elif any(s != shared for _, _, s in gathered):
        shared_reason = f"the ranks disagree on the shared_ll layers: {gathered}"
        for slot in slots.values():
            slot.shared = None
    return Bound(
        slots=slots,
        reason=reason,
        shared_reason=shared_reason,
        router_reason=router_reason,
        front_reason=front_reason,
    )


def _bind_front(slots: dict, name: str = "draft_moe_front") -> str:
    """Slot ``name`` (draft_moe_front on the DSpark draft's stages, moe_front on
    the target's layers) on each layer whose early router and pair take it, each checked
    bit for bit against the chain it replaces; why some did not ("" when all did).
    Bitwise, so the ranks need not agree."""
    skipped = {}
    for i, slot in slots.items():
        bind = getattr(slot.gemm, "bind_front", None)
        if bind is None:
            skipped[i] = f"no {name} on this architecture"
            continue
        if slot.router is None or not slot.gate:
            skipped[i] = "no early router"
            continue
        if slot.fixed is not None:
            skipped[i] = "benchmark fixed routing"
            continue
        try:
            why = bind(slot.router)
            if not why:
                why = slot.gemm.check_front(slot.bias, slot.scale)
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        if why:
            slot.gemm.front_router = None
            skipped[i] = why
        else:
            slot.front_slot = name
    return "; ".join(f"layer {i}: {why}" for i, why in sorted(skipped.items()))


# the router bind's failures already warned about (each once)
_ROUTER_BIND_WARNED: set = set()


def _bind_router(slots: dict, *, router_2stage: bool = False) -> str:
    """Slot gate_route_early on each built layer whose router takes it (one early router
    per gate weight); why some did not ("" when all did). With ``router_2stage``
    (slot router_2stage_quant, sm103), also binds the fused 2-stage PDL
    router+quant+route. Bitwise either way, so the ranks need not agree; a build that
    raises leaves that layer on SGLang's router, with a warning (once per error)."""
    router_mma = arch.kernel_module("moe.router_mma")
    EarlyRouter = router_mma.EarlyRouter
    gate_route_release = router_mma.gate_route_release
    TILE_N = router_mma.TILE_N
    HIDDEN = arch.kernel_module("moe.routed_expert_gemm").HIDDEN

    skipped = {}
    release = gate_route_release()
    for i, slot in slots.items():
        if not slot.gate or slot.gemm.gate_route_kernel is None:
            skipped[i] = "no gate_route launch follows the router"
            continue
        try:
            slot.router, why = EarlyRouter.build(
                slot.mlp.gate,
                # an option of sm103's router only (router_2stage_quant: SLOT_ARCHES)
                **({"weight_evict_first": True} if router_2stage else {}),
            )
            if slot.router is not None:
                slot.gemm.bind_early_release(release)
                cands = (slot.router.n // TILE_N) * slot.gemm.top_k
                if (
                    router_2stage
                    and cands <= 32
                    and slot.gemm.gate_route_quant_kernel is not None
                    and slot.gemm.router_experts == slot.router.n
                    and slot.router.k == HIDDEN
                    and slot.router.weight.data_ptr() % 32 == 0
                ):
                    slot.gemm.bind_router_2stage(slot.router, release=release)
        except Exception as e:
            slot.router, why = None, f"{type(e).__name__}: {e}"
            if why not in _ROUTER_BIND_WARNED:
                _ROUTER_BIND_WARNED.add(why)
                logger.warning(
                    "NVIDIA megakernel: slot gate_route_early not bound on layer %d "
                    "(SGLang's router serves it): %s",
                    i,
                    why,
                    exc_info=True,
                )
        if why:
            skipped[i] = why
    return "; ".join(f"layer {i}: {why}" for i, why in sorted(skipped.items()))


def _bind_shared(slots: dict, widths) -> str:
    """Slot shared_ll on each built layer whose shared expert takes it; why some did not
    ("" when all did). A failed build leaves every layer to SGLang's shared expert."""
    from sgl_nvidia_mega.deepseek_v41.moe import shared_ll
    from sgl_nvidia_mega.deepseek_v41.plan import ROUTED_MAX_ROWS

    skipped = {}
    try:
        for i, slot in slots.items():
            why = shared_ll.why_not(slot.mlp)
            if why:
                skipped[i] = why
                continue
            slot.shared = shared_ll.SharedLL(slot.mlp, ROUTED_MAX_ROWS, widths=widths)
            slot.shared.precompile(widths)
    except Exception as e:
        for slot in slots.values():
            slot.shared = None
        return f"{type(e).__name__}: {e}"
    return "; ".join(f"layer {i}: {why}" for i, why in sorted(skipped.items()))
