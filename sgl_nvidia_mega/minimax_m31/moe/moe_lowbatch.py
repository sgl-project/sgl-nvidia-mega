# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/minimax_m3.py
# (MiniMaxM3MoE.forward_normal, MiniMaxM3MoE._forward_router_experts).
"""Slot ``moe_lowbatch``: an MoE layer's routed experts of a step of at most 32 rows
on three CuTe DSL launches (``sm103/low_batch_ffn``) in place of SGLang's routed
chain.

SGLang's chain for the routed experts is the top-k routing kernel, the per-token NVFP4
quantize of the input, FlashInfer's TRT-LLM-gen routing and FC1, a quantize of FC1's
output and FC2. At 1-32 rows each of those launches is bound by its latency. The slot
keeps SGLang's router GEMM and shared expert and runs the rest as:

- the front: the sigmoid top-4 with the routing bias, the renormalized weights, the
  routed input's per-token NVFP4 and the routing record;
- FC1: a persistent ``tcgen05`` NVFP4 GEMM with SwiGLU-OAI whose last item per token
  tile quantizes the tile's rows for FC2;
- FC2, which above 8 rows starts on each token tile as FC1 completes it.

They read the NVFP4 expert weights SGLang prepared for its TRT-LLM-gen routed runner
in place, at 768 or 384 intermediate columns a rank (TP4 or TP8), and return the
triple of a deferred finalize, so SGLang's fused finalize, all-reduce and norm take
the layer's output as they take the stock chain's.

Not bitwise (``spec.LOWBATCH_TOLERANCES``): the routing weights are BF16 where SGLang's
top-k keeps FP32, equal biased scores go to the lowest expert id, and FC1 quantizes
its own rows per 8-row tile where the stock chain re-reads them in a separate kernel.

``forward`` is ``MiniMaxM3MoE.forward_normal``'s deferred-finalize branch with those
launches for the routed experts: the shared expert on the current stream and, while
SGLang captures, the router and the launches on ``mlp.alt_stream``. It does not
launch SGLang's routed-input quantize beside the router: the front quantizes.

``build`` checks every MoE layer for the chain the slot replaces (``chain_reasons``)
and for the shapes, routing and activation the kernels hard-code (``layer_reasons``),
compiles the kernels and allocates each layer's buffers. It serves every built width
of at most 32 rows when every rank finds all of it, else none. ``fallback_reason``
checks one step: a step that misses a precondition (a server feature that needs the
expert ids the kernels do not return, an input the buffers do not take) runs SGLang's
module for that layer.

Under the parity switch (test only, eager steps) ``forward`` also runs SGLang's
routed chain on the same input and logs how far the finalized outputs are apart.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Optional

import msgspec
import torch

from sgl_nvidia_mega.minimax_m31 import HF_CONFIG

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/minimax_m3.py": (
        "MoeDeferredFinalize",
        "get_is_capture_mode",
        "is_in_breakable_cuda_graph",
        "get_forward",
        "alt_stream",
        "shared_experts",
        "_forward_shared_experts",
        "_compute_router_logits",
        "topk",
        "experts",
        "config",
        "e_score_correction_bias",
        "num_fused_shared_experts",
        "routed_scaling_factor",
        "_minimax_activation",
        "is_layer_sparse",
        "layer_id",
        "mlp",
        "start_layer",
        "end_layer",
        "layers",
        "MiniMaxM3MoE",
        "forward",
        "forward_normal",
        "_forward_router_experts",
        "supports_deferred_finalize",
        "get_moe_a2a_backend",
    ),
    "srt/models/minimax_m3_vl.py": ("model",),
    "srt/runtime_context.py": (
        "get_forward",
        '"defer_moe_finalize"',
        "get_exec",
        "get_lora",
    ),
    "srt/layers/moe/topk.py": (
        "topk_config",
        "is_draft",
        "scoring_func",
        "renormalize",
        "use_grouped_topk",
        "num_shared_topk_slots",
        "custom_routing_function",
        "apply_routed_scaling_factor_on_output",
        "allow_routed_experts_capture",
        "routing_simulation_enabled",
    ),
    "srt/layers/moe/moe_runner/base.py": (
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
        "swiglu_limit",
        "activation",
    ),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "_make_deferred_finalize_output",
        "_make_deferred_finalize_output(top_k)",
        "finalize_flashinfer_trtllm_deferred_output",
        "fused_experts_none_to_flashinfer_trtllm_routed",
    ),
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "forward_deferred_finalize",
        "moe_runner_config",
        "num_local_experts",
        '"w13_weight"',
        '"w2_weight"',
        "FusedMoE",
        "_dispatch_with_pre_quant",
        "run_moe_core",
        "supports_deferred_finalize",
        "moe_ep_size",
        "num_experts",
        "quant_method",
        "scheme",
        "hidden_size",
    ),
    "srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py": (
        "g1_alphas",
        "g2_alphas",
        "w13_weight_scale",
        "w2_weight_scale",
    ),
    "srt/layers/moe/utils.py": (
        "sum_post_experts_output",
        "is_none",
    ),
    "srt/layers/layer_boundary/fusions/*.py": (
        "from_flashinfer",
        "from_flashinfer(gated_shared_output)",
        "from_flashinfer(m)",
        "from_flashinfer(reduce)",
    ),
    "srt/eplb/expert_distribution.py": (
        "_ExpertDistributionRecorderNoop",
        "get_global_expert_distribution_recorder",
    ),
    "srt/eplb/expert_location_dispatch.py": (
        "ExpertLocationDispatchInfo",
        "init_new",
        "init_new(is_draft)",
    ),
    "srt/state_capturer/routed_experts.py": ("get_global_experts_capturer",),
    "srt/arg_groups/fields/*.py": (
        "enable_eplb",
        "enable_deterministic_inference",
        "enable_lora",
    ),
    "srt/environ.py": ("envs", "FLASHINFER_NVFP4_4OVER6"),
    # the stock chain chain_reasons checks
    "srt/layers/moe/moe_runner/runner.py": (
        "MoeRunner",
        "lora_enabled",
        "fused_func",
        "config",
        "run",
    ),
    "srt/layers/quantization/compressed_tensors/compressed_tensors.py": (
        "CompressedTensorsFusedMoEMethod",
        "apply",
    ),
    "srt/layers/quantization/minimax_m3_nvfp4.py": (
        "MiniMaxM3Nvfp4MoE",
        "apply_weights",
        "requantizes_experts",
        "use_marlin",
        "use_flashinfer_trtllm",
        "use_mega_moe_prefill",
        "runner",
    ),
}

logger = logging.getLogger(__name__)

# The activations the stock chain serves (_SUPPORTED_FP4_ACTIVATIONS of
# fused_experts_none_to_flashinfer_trtllm_fp4)
FP4_ACTIVATIONS = frozenset({"silu", "relu2", "gelu", "situ"})

# The widest step the kernels serve, importable without the kernel directory
MAX_ROWS = 32
# The config fields the kernels hard-code: the layer's shape, its sigmoid routing and
# SwiGLU-OAI gate * sigmoid(1.702 * gate) * (up + 1) with both halves clamped at 7
SHAPE = ("hidden_size", "num_local_experts", "num_experts_per_tok")
SWIGLU_ALPHA, SWIGLU_BETA, SWIGLU_LIMIT = (
    HF_CONFIG["swiglu_alpha"],
    1.0,
    HF_CONFIG["swiglu_limit"],
)


def _ffn():
    """The chosen kernel directory's launcher (imports CuTe DSL)."""
    from sgl_nvidia_mega.minimax_m31 import kernels

    return kernels.module("low_batch_ffn")


def _shapes():
    from sgl_nvidia_mega.minimax_m31 import kernels

    return kernels.module("low_batch_shapes")


def served(widths: tuple[int, ...]) -> tuple[int, ...]:
    """The built widths the kernels serve."""
    return tuple(w for w in widths if 0 < w <= MAX_ROWS)


# ----------------------------------------------------------------------- the step


def _routed(mlp, x: torch.Tensor, routed) -> Any:
    """``MiniMaxM3MoE._forward_router_experts(x, defer_finalize=True)`` with the
    kernels for everything after the router GEMM."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        _make_deferred_finalize_output,
    )

    router_logits = mlp._compute_router_logits(x)
    out = routed.run(x, router_logits)
    return _make_deferred_finalize_output(out, top_k=out[1].shape[1])


def forward(mlp, x: torch.Tensor, routed, *, compare: bool = False):
    """``MiniMaxM3MoE.forward(x)`` (no a2a backend: ``forward_normal``) of a step that
    defers the finalize, on rows ``x``, with ``routed`` (this layer's ``RoutedMoe``)
    for the routed experts: SGLang's streams, without the routed-input quantize SGLang
    overlaps with the router. ``compare`` (the parity switch, eager steps) also runs
    SGLang's routed chain and logs the difference."""
    from sglang.srt.layers.moe.utils import sum_post_experts_output
    from sglang.srt.models.minimax_m3 import (
        MoeDeferredFinalize,
        get_is_capture_mode,
        is_in_breakable_cuda_graph,
    )

    if (
        mlp.alt_stream is not None
        and mlp.shared_experts is not None
        and get_is_capture_mode()
        and not is_in_breakable_cuda_graph()
    ):
        current_stream = torch.cuda.current_stream()
        mlp.alt_stream.wait_stream(current_stream)
        shared_output = mlp._forward_shared_experts(x)
        with torch.cuda.stream(mlp.alt_stream):
            deferred = _routed(mlp, x, routed)
        current_stream.wait_stream(mlp.alt_stream)
    else:
        shared_output = mlp._forward_shared_experts(x)
        deferred = _routed(mlp, x, routed)
    if compare:
        log_compare(mlp, x, deferred)
    return MoeDeferredFinalize.from_flashinfer(
        deferred,
        gated_shared_output=shared_output,
        m=x.shape[0],
        reduce=sum_post_experts_output,
    )


_COMPARED = 0
# every compare line of the first steps, then only the ones under this cosine
COMPARE_LINES = 200


def finalized(deferred, rows: int) -> torch.Tensor:
    """A deferred output's routed sum in FP32: each row's top-k permuted rows by their
    weights (what SGLang's finalize adds to the shared expert's output)."""
    k = int(deferred.top_k)
    gemm2 = deferred.gemm2_out.view(-1, deferred.gemm2_out.shape[-1])
    index = deferred.expanded_idx_to_permuted_idx.view(-1, k)[:rows]
    weights = deferred.expert_weights.view(-1, k)[:rows].float()
    picked = gemm2[index.reshape(-1).long()].view(rows, k, -1).float()
    return (picked * weights.unsqueeze(-1)).sum(1)


def log_compare(mlp, x: torch.Tensor, deferred) -> None:
    """SGLang's routed chain on the same input against the kernels' output, both
    finalized: one ``NVIDIA megakernel parity lowbatch moe`` line a layer."""
    global _COMPARED
    from sgl_nvidia_mega.minimax_m31 import spec

    rows = x.shape[0]
    router_logits = mlp._compute_router_logits(x)
    want = mlp.experts.forward_deferred_finalize(x, mlp.topk(x, router_logits))
    a, b = finalized(deferred, rows), finalized(want, rows)
    cosine = torch.nn.functional.cosine_similarity(
        a.flatten(), b.flatten(), dim=0
    ).item()
    _COMPARED += 1
    if (
        _COMPARED <= COMPARE_LINES
        or cosine < spec.LOWBATCH_TOLERANCES["lowbatch.moe.cosine.min"]
    ):
        logger.info(
            "NVIDIA megakernel parity lowbatch moe layer=%s rows=%d max_abs=%.4g "
            "ref_max=%.4g cosine=%.6f",
            mlp.layer_id,
            rows,
            (a - b).abs().max().item(),
            b.abs().max().item(),
            cosine,
        )


# ------------------------------------------------------------ build and fallback


class Bound(msgspec.Struct):
    """``build``'s result: the widths the slot serves (every built width of at most
    32 rows, or none), each MoE layer's module as checked and its ``RoutedMoe``, by
    layer id, the rank's intermediate columns and why the slot serves none ("" when
    it serves)."""

    widths: tuple = ()
    mlps: dict = msgspec.field(default_factory=dict)
    routed: dict = msgspec.field(default_factory=dict)
    columns: int = 0
    reason: str = ""

    def serves(self, rows: int) -> bool:
        return rows in self.widths


def _flashinfer_trtllm():
    """SGLang's FlashInfer TRT-LLM MoE runner module. The stock chain resolves its
    helpers there at call time, and so does the slot (patches included)."""
    # The quantization package first: the reverse order is a circular import on CUDA.
    importlib.import_module("sglang.srt.layers.quantization.minimax_m3_nvfp4")
    return importlib.import_module("sglang.srt.layers.moe.moe_runner.flashinfer_trtllm")


def _overridden(obj, cls, names) -> list[str]:
    return [
        f"{type(obj).__name__}.{name} replaces {cls.__name__}.{name}"
        for name in names
        if getattr(type(obj), name, None) is not getattr(cls, name)
        or name in getattr(obj, "__dict__", {})
    ]


def call_reason(module: torch.nn.Module) -> str:
    """Why calling ``module`` would run more than its class's ``forward`` (hooks, a
    compiled or replaced forward), "" when it would not: the slot calls the MoE's
    pieces in place of ``mlp(x)``, so it would skip them."""
    import torch.nn.modules.module as nn_module

    if type(module).__call__ is not torch.nn.Module.__call__:
        return f"{type(module).__name__} replaces __call__"
    if (
        "forward" in module.__dict__
        or getattr(module, "_compiled_call_impl", None) is not None
    ):
        return "the module's forward is replaced or compiled"
    if (
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
        or nn_module._global_forward_hooks
        or nn_module._global_forward_pre_hooks
        or nn_module._global_backward_hooks
        or nn_module._global_backward_pre_hooks
    ):
        return (
            "the module has forward or backward hooks, which the slot would skip "
            "(--enable-layerwise-nvtx-marker and --debug-tensor-dump-output-folder "
            "register them at load)"
        )
    return ""


def chain_reasons(layer) -> list[str]:
    """Why ``layer``'s MoE does not take the stock chain the slot replaces ([] when
    it does): ``MiniMaxM3MoE.forward_normal`` over
    ``FusedMoE.forward_deferred_finalize``, the packed NVFP4 experts on
    ``MiniMaxM3Nvfp4MoE``'s TRT-LLM routed runner (per-token activations), its
    weights unpadded, at EP 1.

    Hooks on the MoE module count too (``call_reason``). The ones present here were
    registered at load and are never removed, so with them the slot could only skip
    them or fall back at every step; it serves no width instead:
    ``--enable-layerwise-nvtx-marker`` and ``--debug-tensor-dump-output-folder`` do
    not combine with it."""
    fit = _flashinfer_trtllm()
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsFusedMoEMethod,
    )
    from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
    from sglang.srt.models.minimax_m3 import MiniMaxM3MoE

    mlp = layer.mlp
    if not isinstance(mlp, MiniMaxM3MoE):
        return [f"the MLP is {type(mlp).__name__}, not MiniMaxM3MoE"]
    reasons = _overridden(
        mlp, MiniMaxM3MoE, ("forward", "forward_normal", "_forward_router_experts")
    )
    if why := call_reason(mlp):
        reasons.append(why)
    if not mlp.supports_deferred_finalize:
        reasons.append("the MoE does not defer its finalize")
    experts = mlp.experts
    if not isinstance(experts, FusedMoE):
        return reasons + [f"the experts are {type(experts).__name__}, not FusedMoE"]
    reasons += _overridden(
        experts,
        FusedMoE,
        ("forward_deferred_finalize", "_dispatch_with_pre_quant", "run_moe_core"),
    )
    if not experts.supports_deferred_finalize:
        reasons.append("the experts do not defer their finalize")
    if experts.moe_ep_size != 1 or experts.num_local_experts != experts.num_experts:
        reasons.append(
            f"expert parallelism (EP {experts.moe_ep_size}, "
            f"{experts.num_local_experts} of {experts.num_experts} experts local)"
        )
    method = experts.quant_method
    if not isinstance(method, CompressedTensorsFusedMoEMethod):
        reasons.append(
            f"the experts run on {type(method).__name__}, not "
            "CompressedTensorsFusedMoEMethod"
        )
    else:
        reasons += _overridden(method, CompressedTensorsFusedMoEMethod, ("apply",))
    scheme = getattr(experts, "scheme", None)
    if not isinstance(scheme, MiniMaxM3Nvfp4MoE):
        return reasons + [
            f"the experts' scheme is {type(scheme).__name__}, not MiniMaxM3Nvfp4MoE"
        ]
    reasons += _overridden(scheme, MiniMaxM3Nvfp4MoE, ("apply_weights",))
    if (
        getattr(scheme, "requantizes_experts", False)
        or scheme.use_marlin
        or not scheme.use_flashinfer_trtllm
        or scheme.use_mega_moe_prefill
    ):
        reasons.append(
            "the NVFP4 experts do not run on the TRT-LLM routed runner alone "
            f"(use_flashinfer_trtllm {scheme.use_flashinfer_trtllm}, marlin "
            f"{scheme.use_marlin}, MegaMoE prefill {scheme.use_mega_moe_prefill}, "
            f"requantized {getattr(scheme, 'requantizes_experts', False)})"
        )
    runner = getattr(scheme, "runner", None)
    if not isinstance(runner, MoeRunner):
        reasons.append(f"the scheme's runner is {type(runner).__name__}")
    else:
        reasons += _overridden(runner, MoeRunner, ("run",))
        routed = fit.fused_experts_none_to_flashinfer_trtllm_routed
        if runner.lora_enabled or runner.fused_func is not routed:
            reasons.append(
                "the runner does not run fused_experts_none_to_flashinfer_trtllm_routed"
            )
        if runner.config.activation not in FP4_ACTIVATIONS:
            reasons.append(f"the activation {runner.config.activation!r}")
    hidden = experts.hidden_size
    if (
        experts.w13_weight.shape[-1] * 2 != hidden
        or experts.w2_weight.shape[-2] != hidden
    ):
        reasons.append(
            f"the experts' weights {tuple(experts.w13_weight.shape)} / "
            f"{tuple(experts.w2_weight.shape)} are padded past hidden size {hidden}"
        )
    return reasons


def _gather(obj) -> list:
    """``obj`` from every TP rank, through the megakernel's startup gather."""
    from sgl_nvidia_mega.minimax_m31.runtime.agree import gather_tp

    return gather_tp(obj)


def module_reason(bound: Optional[Bound], layer) -> str:
    """The part of ``fallback_reason`` that holds whatever the step's input (the slot
    is built, the layer's MoE is the module checked at build, unhooked, no a2a
    backend): "" when it holds."""
    from sglang.srt.models.minimax_m3 import get_moe_a2a_backend

    if bound is None or not bound.widths:
        return "the slot is not built"
    mlp = layer.mlp
    if bound.mlps.get(layer.layer_id) is not mlp:
        return "the layer's MoE is not the module checked at build"
    if why := call_reason(mlp):
        return why
    if not get_moe_a2a_backend().is_none():
        return "the MoE a2a backend is set"
    return ""


def layer_reasons(layer) -> list[str]:
    """Why the kernels cannot run ``layer``'s routed experts ([] when they can), past
    the chain ``chain_reasons`` checks: the shapes, the routing and the
    activation they hard-code, and the weight layout they read in place."""
    from sglang.srt.environ import envs

    shapes = _shapes()
    mlp = layer.mlp
    config, experts = mlp.config, mlp.experts
    reasons = [
        f"config.{key} {getattr(config, key, None)!r} is not {HF_CONFIG[key]!r}"
        for key in SHAPE
        if getattr(config, key, None) != HF_CONFIG[key]
    ]
    if mlp.e_score_correction_bias is None:
        reasons.append("the router has no routing bias")
    if mlp.num_fused_shared_experts:
        reasons.append("the shared expert is fused into the routed experts")
    topk = mlp.topk.topk_config
    if (
        topk.scoring_func != "sigmoid"
        or not topk.renormalize
        or topk.use_grouped_topk
        or topk.num_shared_topk_slots
        or topk.custom_routing_function is not None
        or not topk.apply_routed_scaling_factor_on_output
        or getattr(mlp.topk, "enable_waterfill", False)
    ):
        reasons.append(
            "the routing is not the renormalized sigmoid top-k with the scaling "
            "factor in its weights"
        )
    runner_config = experts.moe_runner_config
    if (
        getattr(experts, "_minimax_activation", None) != "swigluoai"
        or runner_config.gemm1_alpha != SWIGLU_ALPHA
        or runner_config.gemm1_beta != SWIGLU_BETA
        or (runner_config.gemm1_clamp_limit or runner_config.swiglu_limit)
        != SWIGLU_LIMIT
    ):
        reasons.append(
            f"the activation is not SwiGLU-OAI with alpha {SWIGLU_ALPHA} and limit "
            f"{SWIGLU_LIMIT:g}"
        )
    if envs.FLASHINFER_NVFP4_4OVER6.get():
        reasons.append(
            "FLASHINFER_NVFP4_4OVER6 changes the activation quantization the front "
            "hard-codes"
        )
    w13, w2 = experts.w13_weight, experts.w2_weight
    columns = w2.shape[-1] * 2
    if columns not in shapes.INTERMEDIATE_WIDTHS:
        return reasons + [
            f"{columns} intermediate columns a rank: the kernels are built for "
            f"{' or '.join(map(str, shapes.INTERMEDIATE_WIDTHS))} (TP4 or TP8)"
        ]
    want13 = (shapes.EXPERTS, 2 * columns, shapes.HIDDEN // 2)
    want2 = (shapes.EXPERTS, shapes.HIDDEN, columns // 2)
    if tuple(w13.shape) != want13 or tuple(w2.shape) != want2:
        reasons.append(
            f"the expert weights {tuple(w13.shape)} / {tuple(w2.shape)} are not "
            f"{want13} / {want2}"
        )
    elif w13.data_ptr() % 32 or w2.data_ptr() % 32:
        reasons.append("the expert weights are not 32-byte aligned")
    up = getattr(experts, "g1_alphas_up", None)
    if up is not None and not torch.equal(up, experts.g1_alphas):
        reasons.append("the up and gate halves of FC1 have different global scales")
    return reasons


def bind(layer, kernels, max_rows: int):
    """``layer``'s ``RoutedMoe``: its weights as loaded and its own buffers."""
    ffn = _ffn()
    mlp = layer.mlp
    experts = mlp.experts
    return ffn.RoutedMoe(
        kernels,
        ffn.Buffers(max_rows, kernels.columns, experts.w13_weight.device),
        w13=experts.w13_weight.data,
        w13_scale=experts.w13_weight_scale.data,
        w2=experts.w2_weight.data,
        w2_scale=experts.w2_weight_scale.data,
        alpha1=experts.g1_alphas.data,
        alpha2=experts.g2_alphas.data,
        bias=mlp.e_score_correction_bias.data,
        routed_scaling_factor=mlp.routed_scaling_factor,
    )


def build(model, widths: tuple[int, ...]) -> Bound:
    """The slot at every width of ``widths`` of at most 32 rows when every rank finds
    the chain and the shapes on every MoE layer of ``model`` and compiles the kernels,
    else at none; a collective on the TP group."""
    m = model.model
    layers = [m.layers[i] for i in range(m.start_layer, m.end_layer)]
    moe = [layer for layer in layers if layer.is_layer_sparse]
    mine = served(tuple(widths))
    routed, columns, reasons = {}, 0, []
    try:
        if not mine:
            reasons.append(
                f"no built width of {list(widths)} has at most {MAX_ROWS} rows"
            )
        if not moe:
            reasons.append("the model has no MoE layer")
        for layer in moe:
            why = chain_reasons(layer)
            # the shape checks read the chain the first ones establish
            why = why or layer_reasons(layer)
            reasons += [f"layer {layer.layer_id}: {r}" for r in why]
        if not reasons:
            experts = moe[0].mlp.experts
            columns = experts.w2_weight.shape[-1] * 2
            kernels = _ffn().compile_kernels(
                experts.w13_weight.device.index, columns, max(mine)
            )
            routed = {layer.layer_id: bind(layer, kernels, max(mine)) for layer in moe}
    except Exception as e:  # gathered, then the slot is off on every rank
        reasons.append(f"{type(e).__name__}: {e}")
    failed = [
        f"rank {rank}: {why}"
        for rank, rank_reasons in enumerate(_gather(reasons))
        for why in rank_reasons
    ]
    if failed:
        logger.warning(
            "NVIDIA megakernel: slot moe_lowbatch serves no width:\n  - %s",
            "\n  - ".join(failed),
        )
        return Bound(reason="; ".join(failed))
    logger.info(
        "NVIDIA megakernel: slot moe_lowbatch on %d MoE layers at %d-%d rows: front, "
        "FC1 and FC2 at %d intermediate columns a rank, %.1f MiB of buffers a layer",
        len(moe),
        min(mine),
        max(mine),
        columns,
        next(iter(routed.values())).buffers.nbytes() / 2**20,
    )
    return Bound(
        widths=mine,
        mlps={layer.layer_id: layer.mlp for layer in moe},
        routed=routed,
        columns=columns,
    )


def server_reason(mlp) -> str:
    """Why this server's step needs SGLang's routing ("" when it does not): the
    kernels return no expert ids and apply no placement map and no adapter. Host
    state, alike on every rank."""
    from sglang.srt.eplb.expert_distribution import (
        _ExpertDistributionRecorderNoop,
        get_global_expert_distribution_recorder,
    )
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.runtime_context import get_exec, get_lora
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    if get_exec().moe.enable_eplb:
        return "EPLB reads the routed expert ids"
    recorder = get_global_expert_distribution_recorder()
    if not isinstance(recorder, _ExpertDistributionRecorderNoop):
        return "the expert distribution recorder reads the routed expert ids"
    placed = ExpertLocationDispatchInfo.init_new(
        mlp.layer_id, is_draft=mlp.topk.is_draft
    )
    if placed is not None:
        return "an expert placement map is set"
    if routing_simulation_enabled():
        return "routing simulation is on"
    if (
        mlp.topk.topk_config.allow_routed_experts_capture
        and get_global_experts_capturer() is not None
    ):
        return "routed-expert capture reads the routed expert ids"
    if get_exec().deterministic.enable_deterministic_inference:
        return "deterministic inference is on"
    if get_lora().enable_lora:
        return "LoRA is on"
    return ""


def fallback_reason(bound: Optional[Bound], layer, x) -> str:
    """Why this step runs SGLang's module for ``layer``'s MoE ("" when the slot runs
    it): host state only, alike on every rank."""
    from sglang.srt.models.minimax_m3 import get_forward

    if why := module_reason(bound, layer):
        return why
    routed = bound.routed.get(layer.layer_id)
    if routed is None:
        return "the layer has no kernels bound"
    buffers = routed.buffers
    if not (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.device == buffers.output.device
        and x.shape[1] == buffers.output.shape[1]
        and 0 < x.shape[0] <= buffers.max_rows
    ):
        return "the input is not contiguous bf16 rows the buffers take"
    if not get_forward().defer_moe_finalize:
        return "the step does not defer the MoE finalize"
    return server_reason(layer.mlp)


_LOGGED: set = set()


def log_fallback(layer_id: int, why: str) -> None:
    """Log a fallback once per reason (a covered step runs once per captured width)."""
    if why not in _LOGGED:
        _LOGGED.add(why)
        logger.warning(
            "NVIDIA megakernel: slot moe_lowbatch runs SGLang's MoE at layer %d (and "
            "any other layer for the same reason): %s",
            layer_id,
            why,
        )
