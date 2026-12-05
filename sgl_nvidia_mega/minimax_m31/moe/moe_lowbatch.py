# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# This file has been modified from its original version (the slot's build, checks and
# step over SGLang's MiniMaxM3MoE in place of vLLM's model binding). Adapted from
# vLLM's vllm/models/minimax_m3/nvidia/specialized_decode/moe/__init__.py
# (vllm-project/vllm@ddd43a54).
"""Slot ``moe_lowbatch``: an MoE layer of a verify step of 8-32 rows (one to four
requests) on the low-batch FFN (``sm103/low_batch_ffn``), in place of SGLang's routed
chain and shared expert.

SGLang's MoE at these widths is many small launches: the shared expert's MXFP8
quantize and two GEMMs, the router's top-k, the routed input's per-token NVFP4
quantize, the TRT-LLM routed MoE's routing and its two GEMMs. The slot keeps SGLang's
router GEMM (its FP32 logits) and replaces the rest with five persistent CuTe DSL
launches chained by programmatic dependent launch: one front kernel (the renormalized
sigmoid top-4 with the correction bias, the routed input's per-token NVFP4 and the
routing record), the routed FC1 (SwiGLU-OAI, its output quantized to NVFP4 per token
tile) and FC2, and the shared expert's FC1 and FC2 on MXFP8. It reads SGLang's weights
in place and returns SGLang's deferred-finalize handoff (``MoeDeferredFinalize``), so
the next boundary's fused finalize, all-reduce and norm take it unchanged.

Not bitwise: the routed experts' input and hidden are quantized per token tile where
SGLang's chain quantizes per token, and the GEMMs sum in another order. ``spec``
states the slot's tolerances against SGLang's forward (``LOWBATCH_TOLERANCES``); the
composition check measures them at every width the slot serves.

``build`` checks every MoE layer for the chain the slot replaces (moe_nofill's
``layer_reasons``, plus the routing, activation, shapes and layouts the kernels are
built for), compiles every kernel and launches each once outside capture. It serves
every width of at most ``MAX_ROWS`` rows when every rank finds all of it, else none.
``fallback_reason`` checks one step's preconditions; a step that fails one runs
SGLang's module for that layer.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import msgspec
import torch

from sgl_nvidia_mega.minimax_m31.sm103.low_batch_ffn import shapes

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/models/minimax_m3.py": (
        "MoeDeferredFinalize",
        "get_forward",
        "alt_stream",
        "shared_experts",
        "_compute_router_logits",
        "experts",
        "topk",
        "routed_scaling_factor",
        "e_score_correction_bias",
        "num_fused_shared_experts",
        "trtllm_decode_with_mega_moe",
        "supports_deferred_finalize",
        "is_layer_sparse",
        "layer_id",
        "mlp",
        # set on the experts by MiniMaxM3MoE
        "_minimax_activation",
        # the shared expert (MiniMaxM3MLP)
        "swiglu_alpha",
        "swiglu_limit",
        "gate_up_proj",
        "down_proj",
        "start_layer",
        "end_layer",
        "layers",
    ),
    "srt/layers/layer_boundary/fusions/*.py": (
        "from_flashinfer",
        "from_flashinfer(gated_shared_output)",
        "from_flashinfer(m)",
        "from_flashinfer(reduce)",
    ),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "FlashInferTrtllmDeferredFinalizeOutput",
        "gemm2_out",
        "expert_weights",
        "expanded_idx_to_permuted_idx",
        "top_k",
    ),
    "srt/layers/moe/utils.py": ("sum_post_experts_output",),
    "srt/layers/moe/topk.py": (
        "topk_config",
        "is_draft",
        "enable_waterfill",
        "scoring_func",
        "renormalize",
        "use_grouped_topk",
        "custom_routing_function",
        "sqrtsoftplus_log1p",
        "apply_routed_scaling_factor_on_output",
        "correction_bias",
    ),
    "srt/layers/moe/fused_moe_triton/layer.py": (
        "intermediate_size_per_partition",
        "num_experts",
        "num_local_experts",
        "hidden_size",
        "moe_runner_config",
        '"w13_weight"',
        '"w2_weight"',
    ),
    "srt/layers/moe/moe_runner/base.py": (
        "gemm1_alpha",
        "gemm1_beta",
        "gemm1_clamp_limit",
        "swiglu_limit",
    ),
    "srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4_moe.py": (
        "w13_weight_scale",
        "w2_weight_scale",
        "g1_alphas",
        "g2_alphas",
    ),
    "srt/layers/quantization/fp8.py": (
        "Fp8LinearMethod",
        "use_mxfp8",
        "convert_mxfp8_to_block",
        "mxfp8_dense_backend",
        "weight_scale_inv_swizzled",
    ),
    "srt/layers/quantization/fp8_utils.py": (
        "is_flashinfer_cutedsl",
        "is_flashinfer_cutlass",
    ),
    "srt/environ.py": ("envs", "FLASHINFER_NVFP4_4OVER6"),
    "srt/runtime_context.py": (
        "get_server_args",
        '"defer_moe_finalize"',
        '"sp_active"',
    ),
    "srt/arg_groups/fields/*.py": (
        "enable_eplb",
        "ep_num_redundant_experts",
        "expert_distribution_recorder_mode",
        "enable_return_routed_experts",
        "enable_deterministic_inference",
        "enable_torch_compile",
    ),
}

logger = logging.getLogger(__name__)

# The widths the kernels are built for: verify steps of at most four requests
MAX_ROWS = shapes.MAX_ROWS
# The routed and shared kernels' activation dtype
DTYPE = torch.bfloat16


class LayerFfn:
    """One MoE layer's operands, read in place from SGLang's processed weights, and the
    pointers they had at build (a captured graph keeps those addresses)."""

    def __init__(self, mlp) -> None:
        experts, shared = mlp.experts, mlp.shared_experts
        self.columns = int(experts.intermediate_size_per_partition)
        self.routed_scaling_factor = float(mlp.routed_scaling_factor)
        self.bias = mlp.e_score_correction_bias
        self.w13, self.w13_scale = experts.w13_weight, experts.w13_weight_scale
        self.w2, self.w2_scale = experts.w2_weight, experts.w2_weight_scale
        self.alpha1, self.alpha2 = experts.g1_alphas, experts.g2_alphas
        gate_up, down = shared.gate_up_proj, shared.down_proj
        self.gate_up = gate_up.weight
        self.gate_up_scale = gate_up.weight_scale_inv_swizzled
        self.down, self.down_scale = down.weight, down.weight_scale_inv_swizzled
        self.ptrs = operand_ptrs(mlp)


def operand_ptrs(mlp) -> tuple[int, ...]:
    """The data pointers of every operand the kernels read from ``mlp``."""
    experts, shared = mlp.experts, mlp.shared_experts
    return tuple(
        t.data_ptr()
        for t in (
            mlp.e_score_correction_bias,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.g1_alphas,
            experts.g2_alphas,
            shared.gate_up_proj.weight,
            shared.gate_up_proj.weight_scale_inv_swizzled,
            shared.down_proj.weight,
            shared.down_proj.weight_scale_inv_swizzled,
        )
    )


class Kernels:
    """The compiled entry points (``sm103/low_batch_ffn/ffn.py``) and the shared
    expert's static routing records, one set per device."""

    def __init__(self, device: torch.device, columns: int) -> None:
        from sgl_nvidia_mega.minimax_m31.sm103.low_batch_ffn import ffn

        self.routed_ffn = ffn.low_batch_routed_ffn
        self.shared_ffn = ffn.low_batch_shared_ffn
        self.columns = columns
        self.fc1_records, self.fc2_records = ffn.shared_records(device)
        ffn.precompile_low_batch_ffn(device.index, columns)

    def routed(self, x: torch.Tensor, logits: torch.Tensor, op: LayerFfn):
        return self.routed_ffn(
            x,
            logits,
            bias=op.bias,
            routed_scaling_factor=op.routed_scaling_factor,
            w13=op.w13,
            w13_scale=op.w13_scale,
            w2=op.w2,
            w2_scale=op.w2_scale,
            alpha1=op.alpha1,
            alpha2=op.alpha2,
            columns=op.columns,
        )

    def shared(self, x: torch.Tensor, op: LayerFfn) -> torch.Tensor:
        return self.shared_ffn(
            x,
            gate_up=op.gate_up,
            gate_up_scale=op.gate_up_scale,
            down=op.down,
            down_scale=op.down_scale,
            fc1_records=self.fc1_records,
            fc2_records=self.fc2_records,
            columns=op.columns,
        )

    def warm_up(self, op: LayerFfn, widths: tuple[int, ...]) -> None:
        """Launch every kernel once at each built front width (8, 16 and 32 rows; FC2
        after FC1's grid and overlapping it), so that no module loads inside a
        capture."""
        device = op.w13.device
        for rows in sorted({min(w, MAX_ROWS) for w in (1, 16, *widths)}):
            x = torch.zeros((rows, shapes.HIDDEN), dtype=DTYPE, device=device)
            logits = torch.zeros(
                (rows, shapes.EXPERTS), dtype=torch.float32, device=device
            )
            self.routed(x, logits, op)
            self.shared(x, op)
        torch.cuda.synchronize(device)


def forward(mlp, x: torch.Tensor, op: LayerFfn, kernels: Kernels):
    """``MiniMaxM3MoE.forward(x)`` of a step that defers the finalize, on rows ``x``:
    the shared expert on ``mlp.alt_stream`` (when the layer has one) beside SGLang's
    router GEMM and the routed chain on the current stream; the deferred-finalize
    handoff, as SGLang's TRT-LLM routed MoE returns it."""
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )
    from sglang.srt.layers.moe.utils import sum_post_experts_output
    from sglang.srt.models.minimax_m3 import MoeDeferredFinalize

    main = torch.cuda.current_stream()
    alt = mlp.alt_stream
    if alt is not None:
        alt.wait_stream(main)
        with torch.cuda.stream(alt):
            shared = kernels.shared(x, op)
    else:
        shared = kernels.shared(x, op)
    # SGLang's router GEMM: FP32 [rows, 128]
    logits = mlp._compute_router_logits(x).float().contiguous()
    routed, weights, permuted = kernels.routed(x, logits, op)
    if alt is not None:
        main.wait_stream(alt)
    return MoeDeferredFinalize.from_flashinfer(
        FlashInferTrtllmDeferredFinalizeOutput(
            gemm2_out=routed,
            expert_weights=weights,
            expanded_idx_to_permuted_idx=permuted,
            top_k=shapes.TOP_K,
        ),
        gated_shared_output=shared,
        m=x.shape[0],
        reduce=sum_post_experts_output,
    )


# ------------------------------------------------------------ build and fallback


class Bound(msgspec.Struct):
    """``build``'s result: the widths the slot serves (every built width of at most
    ``MAX_ROWS`` rows, or none), the kernels, each MoE layer's operands and module as
    checked, by layer id, and why the slot serves none ("" when it serves)."""

    widths: tuple = ()
    kernels: Any = None
    ops: dict = msgspec.field(default_factory=dict)
    mlps: dict = msgspec.field(default_factory=dict)
    reason: str = ""

    def serves(self, rows: int) -> bool:
        return rows in self.widths


def config_reasons() -> list[str]:
    """What the slot needs of the server ([] when it holds): SGLang's per-token NVFP4
    quantize as the kernels reproduce it, and nothing that reads the routing the slot
    computes in its own kernel (SGLang's top-k records it for these)."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_server_args

    reasons = []
    if envs.FLASHINFER_NVFP4_4OVER6.get():
        reasons.append("FLASHINFER_NVFP4_4OVER6 changes SGLang's routed-input quantize")
    args = get_server_args()
    for enabled, what in (
        (args.enable_eplb or args.ep_num_redundant_experts, "EPLB"),
        (args.expert_distribution_recorder_mode, "the expert distribution recorder"),
        (args.enable_return_routed_experts, "routed-expert capture"),
        (args.enable_deterministic_inference, "deterministic inference"),
        (args.enable_torch_compile, "torch.compile"),
    ):
        if enabled:
            reasons.append(f"{what} is enabled")
    return reasons


def layer_reasons(layer) -> list[str]:
    """Why ``layer``'s MoE cannot take the slot ([] when it can): the chain moe_nofill
    follows (``moe_nofill.layer_reasons``: SGLang's TRT-LLM routed NVFP4 experts at EP
    1, unhooked), a separate MXFP8 shared expert, the routing, activation and shapes
    the kernels are built for, and the weight layouts they read."""
    from sgl_nvidia_mega.minimax_m31.moe import moe_nofill

    reasons = moe_nofill.layer_reasons(layer)
    if reasons:
        return reasons
    mlp = layer.mlp
    if mlp.trtllm_decode_with_mega_moe:
        return ["the MoE decodes on MegaMoE"]
    if mlp.shared_experts is None or mlp.num_fused_shared_experts:
        return ["the MoE has no separate shared expert"]
    reasons += _routing_reasons(mlp)
    reasons += _routed_reasons(mlp.experts)
    reasons += _shared_reasons(mlp.shared_experts, mlp.experts)
    return reasons


def _routing_reasons(mlp) -> list[str]:
    topk = mlp.topk
    if topk.is_draft or topk.enable_waterfill:
        return ["the top-k is a draft's or waterfills the shared expert"]
    config = topk.topk_config
    if not (
        config.scoring_func == "sigmoid"
        and config.top_k == shapes.TOP_K
        and config.renormalize
        and not config.use_grouped_topk
        and config.custom_routing_function is None
        and not config.sqrtsoftplus_log1p
        and config.apply_routed_scaling_factor_on_output
        and config.routed_scaling_factor == mlp.routed_scaling_factor
    ):
        return [f"the routing is not renormalized sigmoid top-{shapes.TOP_K}"]
    bias = mlp.e_score_correction_bias
    if (
        bias is None
        or config.correction_bias is None
        or bias.dtype != torch.float32
        or tuple(bias.shape) != (shapes.EXPERTS,)
    ):
        return [f"no FP32 [{shapes.EXPERTS}] score correction bias"]
    return []


def _routed_reasons(experts) -> list[str]:
    if experts._minimax_activation != "swigluoai":
        return [f"the activation is {experts._minimax_activation!r}, not swigluoai"]
    columns = experts.intermediate_size_per_partition
    if columns not in shapes.COLUMNS:
        return [
            f"{columns} intermediate columns per rank (the kernels are built for "
            f"{' and '.join(map(str, shapes.COLUMNS))})"
        ]
    if (
        experts.num_experts != shapes.EXPERTS
        or experts.num_local_experts != shapes.EXPERTS
        or experts.hidden_size != shapes.HIDDEN
    ):
        return [
            f"{experts.num_local_experts} of {experts.num_experts} experts at hidden "
            f"{experts.hidden_size}, not {shapes.EXPERTS} at {shapes.HIDDEN}"
        ]
    runner = experts.moe_runner_config
    clamp = runner.gemm1_clamp_limit or runner.swiglu_limit
    if (runner.gemm1_alpha, runner.gemm1_beta, clamp) != (
        shapes.SWIGLU_ALPHA,
        shapes.SWIGLU_BETA,
        shapes.SWIGLU_LIMIT,
    ):
        return ["the routed SwiGLU-OAI constants differ"]
    reasons = []
    e, h = shapes.EXPERTS, shapes.HIDDEN
    for name, tensor, numel in (
        ("w13", experts.w13_weight, e * 2 * columns * h // 2),
        ("w13 scales", experts.w13_weight_scale, e * 2 * columns * h // 16),
        ("w2", experts.w2_weight, e * h * columns // 2),
        ("w2 scales", experts.w2_weight_scale, e * h * columns // 16),
    ):
        if (
            tensor.element_size() != 1
            or tensor.numel() != numel
            or not tensor.is_contiguous()
            or tensor.data_ptr() % 32
        ):
            reasons.append(f"the routed {name} layout")
    for alphas in (experts.g1_alphas, experts.g2_alphas):
        if (
            alphas.dtype != torch.float32
            or tuple(alphas.shape) != (e,)
            or not alphas.is_contiguous()
        ):
            reasons.append(f"the per-expert global scales are not FP32 [{e}]")
            break
    return reasons


def _shared_reasons(shared, experts) -> list[str]:
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    if (shared.swiglu_alpha, shared.swiglu_limit) != (
        shapes.SWIGLU_ALPHA,
        shapes.SWIGLU_LIMIT,
    ):
        return ["the shared expert's SwiGLU-OAI constants differ"]
    columns = experts.intermediate_size_per_partition
    reasons = []
    for name, linear, n, k in (
        ("gate_up", shared.gate_up_proj, 2 * columns, shapes.HIDDEN),
        ("down", shared.down_proj, shapes.HIDDEN, columns),
    ):
        method = linear.quant_method
        # flashinfer_trtllm row-shuffles the weight in place
        if not (
            isinstance(method, Fp8LinearMethod)
            and method.use_mxfp8
            and not method.convert_mxfp8_to_block
            and method.mxfp8_dense_backend is not None
            and (
                method.mxfp8_dense_backend.is_flashinfer_cutedsl()
                or method.mxfp8_dense_backend.is_flashinfer_cutlass()
            )
        ):
            reasons.append(
                f"the shared {name} is not MXFP8 on FlashInfer's CuTe DSL or CUTLASS "
                "GEMM"
            )
            continue
        weight, scale = linear.weight, linear.weight_scale_inv_swizzled
        if (
            weight.dtype != torch.float8_e4m3fn
            or tuple(weight.shape) != (n, k)
            or not weight.is_contiguous()
            or scale is None
            or scale.element_size() != 1
            or scale.numel() != n * k // 32
            or not scale.is_contiguous()
        ):
            reasons.append(f"the shared {name} MXFP8 layout")
    return reasons


def _gather(obj) -> list:
    """``obj`` from every TP rank, through the megakernel's startup gather."""
    from sgl_nvidia_mega.minimax_m31.runtime.agree import gather_tp

    return gather_tp(obj)


def build(model, widths: tuple[int, ...]) -> Bound:
    """The slot at every width of ``widths`` of at most ``MAX_ROWS`` rows when every
    rank finds every MoE layer of ``model`` takes it, else at none; compiles and warms
    every kernel up; a collective on the TP group."""
    m = model.model
    layers = [m.layers[i] for i in range(m.start_layer, m.end_layer)]
    moe = [layer for layer in layers if layer.is_layer_sparse]
    served = tuple(w for w in widths if w <= MAX_ROWS)
    kernels, ops, reasons = None, {}, []
    try:
        if not served:
            reasons.append(f"no width of {list(widths)} is at most {MAX_ROWS} rows")
        reasons += config_reasons()
        if not moe:
            reasons.append("the model has no MoE layer")
        for layer in moe:
            reasons += [f"layer {layer.layer_id}: {r}" for r in layer_reasons(layer)]
        if not reasons:
            ops = {layer.layer_id: LayerFfn(layer.mlp) for layer in moe}
            first = ops[moe[0].layer_id]
            kernels = Kernels(first.w13.device, first.columns)
            kernels.warm_up(first, served)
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
        "NVIDIA megakernel: slot moe_lowbatch on %d MoE layers at %d-%d rows "
        "(%d intermediate columns a rank)",
        len(moe),
        min(served),
        max(served),
        kernels.columns,
    )
    return Bound(
        widths=served,
        kernels=kernels,
        ops=ops,
        mlps={layer.layer_id: layer.mlp for layer in moe},
    )


def fallback_reason(bound: Optional[Bound], layer, x) -> str:
    """Why this step runs SGLang's module for ``layer``'s MoE ("" when the slot runs
    it): host state only, alike on every rank."""
    from sglang.srt.models.minimax_m3 import get_forward

    from sgl_nvidia_mega.minimax_m31.moe import moe_nofill

    if bound is None or not bound.widths:
        return "the slot is not built"
    mlp = layer.mlp
    if bound.mlps.get(layer.layer_id) is not mlp:
        return "the layer's MoE is not the module checked at build"
    if why := moe_nofill.call_reason(mlp):
        return why
    op = bound.ops[layer.layer_id]
    if operand_ptrs(mlp) != op.ptrs:
        return "the layer's weights moved since build (a weight update)"
    if not (
        isinstance(x, torch.Tensor)
        and x.dim() == 2
        and x.dtype == DTYPE
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and x.device == op.w13.device
        and x.shape[1] == shapes.HIDDEN
        and 0 < x.shape[0] <= MAX_ROWS
    ):
        return f"the input is not contiguous bf16 rows of at most {MAX_ROWS}"
    forward = get_forward()
    if not forward.defer_moe_finalize:
        return "the step does not defer the MoE finalize"
    if forward.sp_active:
        return "sequence parallelism splits the step's rows"
    return ""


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
