# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GLM-5.3-Flash (``Glm5NextForConditionalGeneration``) megakernel spec for GB300 SM103.

Hard precision and numerical invariants enforced by this spec:
- Exact ``swiglu_limit = 10.0`` clamping in FP32 registers (upper gate clamp, symmetric up clamp).
- Pure FP8 KV cache (``fp8_e4m3``) and FP32 KDA recurrent state (``mamba_ssm_dtype="float32"``).
- Pure-BF16 NextN draft weights, activations, and LM head (no draft quantization).
"""

from __future__ import annotations

import importlib.util

from sglang.kernels.plugin_kernels.megakernel.spec import (
    Numerics,
    NumericsKind,
)

from sgl_nvidia_mega.common.spec import (
    API_VERSION,
    NvidiaMegakernelSpec,
    NvidiaRequirements,
)
from sgl_nvidia_mega.glm5_next import (
    ARCHITECTURE,
    HF_CONFIG,
    MODEL_TYPE,
)
from sgl_nvidia_mega.glm5_next.runtime import build as _runtime_build
from sgl_nvidia_mega.glm5_next.runtime import (
    eager_steps_allowed,
)
from sgl_nvidia_mega.glm5_next.runtime import (
    model_disable_reasons as _runtime_model_disable_reasons,
)
from sgl_nvidia_mega.glm5_next.runtime import prepare as _runtime_prepare
from sgl_nvidia_mega.glm5_next.runtime import (
    slot_reasons,
)
from sgl_nvidia_mega.glm5_next.sm103 import gemm_plan as sm103_gemm_plan

# The SGLang names this module reads (test/unit/test_contract.py pins them).
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "server_args",
        "device_targets",
        "Numerics",
        "NumericsKind",
        "TOLERANCE",
        "decode_graph_backends",
        "config_disable_reasons",
        "model_disable_reasons",
        "prepare",
    ),
    "srt/model_executor/cuda_graph_config.py": ("decode", "backend", '"disabled"'),
    "srt/environ.py": (
        "envs",
        "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE",
        "SGLANG_GLM_NEXTN_MOE_PTPC",
    ),
    "srt/arg_groups/fields/*.py": (
        "cuda_graph_config",
        "kv_cache_dtype",
        "mamba_ssm_dtype",
        "moe_runner_backend",
        "dsa_decode_backend",
        "speculative_algorithm",
        "speculative_eagle_topk",
        "disable_cuda_graph",
        "disable_decode_cuda_graph",
        "nnodes",
        "enable_hierarchical_cache",
        "disaggregation_decode_enable_offload_kvcache",
        "enable_lmcache",
        "enable_flexkv",
        "disaggregation_mode",
    ),
}

TP_SIZES = frozenset({2, 4, 8})
DEVICE_TARGETS = frozenset({"sm_103"})

# The resolved server arguments it serves. A key with an empty set accepts any value
# of a launch option SGLang refuses by default: multi-node TP (TP8 on two trays),
# KV offload (HiCache and the PD decode offload), and PD disaggregation.
SERVER_ARGS = {
    "kv_cache_dtype": frozenset({"fp8_e4m3"}),
    "mamba_ssm_dtype": frozenset({None, "float32"}),
    "moe_runner_backend": frozenset({"flashinfer_trtllm"}),
    "dsa_decode_backend": frozenset({None, "trtllm"}),
    "speculative_algorithm": frozenset({"EAGLE", "NEXTN"}),
    "speculative_eagle_topk": frozenset({1}),
    "nnodes": frozenset(),
    "enable_hierarchical_cache": frozenset(),
    "disaggregation_decode_enable_offload_kvcache": frozenset(),
    "enable_lmcache": frozenset(),
    "enable_flexkv": frozenset(),
    "disaggregation_mode": frozenset(),
}

# Named tolerances per kernel family against SGLang / TRT-LLM / FP32 references on SM103.
TOLERANCES = {
    # Exact swiglu_limit=10.0 clamping in FP32 registers on |x| > 10.0 inputs
    "moe.swiglu_clamp10.max_abs": 0.0,
    # Persistent SM103 NVFP4 MoE vs FlashInfer TRT-LLM MoE
    "moe.routed.cos_sim": 0.9999,
    "moe.routed.rel_l2": 5e-3,
    # Fused 1-shot sentinel AR + single-pass 4-stream mHC boundary
    "mhc.r_new.max_abs": 0.0,
    "mhc.x_normed.ulp": 2,
    "mhc.h_post.max_abs": 1e-5,
    # Cluster-split KDA verify & decode (FP32 recurrent state, lower_bound=-5.0)
    "kda.verify.out_max_abs": 1e-2,
    "kda.verify.ssm_max_abs": 1e-4,
    "kda.verify.conv_max_abs": 0.0,
    **sm103_gemm_plan.TOLERANCES,
}

NUMERICS = Numerics(kind=NumericsKind.TOLERANCE, tolerances=TOLERANCES)


def decode_graph_backends() -> frozenset[str]:
    """FULL decode CUDA graphs; eager steps also allowed under the parity test switch."""
    return frozenset({"full", "disabled"} if eager_steps_allowed() else {"full"})


REQUIREMENTS = NvidiaRequirements(
    device_targets=DEVICE_TARGETS,
    tp_sizes=TP_SIZES,
    dtypes=frozenset({"bfloat16"}),
    decode_graph_backends=decode_graph_backends(),
    server_args=SERVER_ARGS,
    # Text shape fields live in text_config (or top-level for flat configs);
    # text_config_reasons() checks every key in HF_CONFIG.
    hf_config={"model_type": MODEL_TYPE},
    env={},
)


def text_config_reasons(hf_config, fields=None) -> list[str]:
    """Return refusal reasons for pinned GLM-5.3-Flash text config fields that differ."""
    text = getattr(hf_config, "text_config", None) or hf_config
    keys = HF_CONFIG.keys() if fields is None else fields
    reasons: list[str] = []
    for key in keys:
        want = HF_CONFIG[key]
        got = getattr(text, key, None)
        if got != want:
            reasons.append(f"config.text_config.{key} {got!r} != required {want!r}")
    return reasons


def toolchain_reasons() -> list[str]:
    """Verify required SM103 kernel toolchains and validated CuTe DSL version."""
    reasons: list[str] = []
    for module, what in (
        ("cutlass", "CuTe DSL (nvidia-cutlass-dsl)"),
        ("flashinfer", "FlashInfer"),
        ("cuda.bindings", "the CUDA Python bindings"),
    ):
        if importlib.util.find_spec(module) is None:
            reasons.append(f"needs {what}")
    if not reasons:
        from sgl_nvidia_mega.glm5_next.sm103 import cutlass_supported

        ok, why = cutlass_supported()
        if not ok:
            reasons.append(why)
    return reasons


def precision_policy_reasons() -> list[str]:
    """Enforce pure-BF16 NextN draft precision."""
    from sglang.srt.environ import envs

    reasons: list[str] = []
    if envs.SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE.get():
        reasons.append(
            "SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE must be 0: GLM-5.3-Flash NextN draft "
            "must preserve pure-BF16 weights, activations, and LM head"
        )
    if envs.SGLANG_GLM_NEXTN_MOE_PTPC.get():
        reasons.append(
            "SGLANG_GLM_NEXTN_MOE_PTPC must be 0: GLM-5.3-Flash NextN draft "
            "must preserve pure-BF16 weights, activations, and LM head"
        )
    return reasons


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    reasons = (
        toolchain_reasons()
        + slot_reasons()
        + precision_policy_reasons()
        + text_config_reasons(hf_config)
    )
    if not eager_steps_allowed():
        if cfg.cuda_graph_config.decode.backend == "disabled":
            reasons.append(
                "decode CUDA graphs are disabled: enable full decode CUDA graphs for "
                "GLM-5.3-Flash SM103 megakernels"
            )
        if cfg.disable_cuda_graph:
            reasons.append("disable_cuda_graph must be False")
        if cfg.disable_decode_cuda_graph:
            reasons.append("disable_decode_cuda_graph must be False")
    return reasons


def _model_disable_reasons(model, hf_config) -> list[str]:
    return _runtime_model_disable_reasons(model)


def _build(model, hf_config, ctx):
    return _runtime_build(model, ctx)


def _prepare(built, view) -> None:
    _runtime_prepare(built, view)


SPEC = NvidiaMegakernelSpec(
    name="GLM-5.3-Flash",
    requires=REQUIREMENTS,
    numerics=NUMERICS,
    # Target slots run live through prepared layer runtimes and HookRegistry hooks
    # inside SGLang's forward rather than replacing model.forward.
    max_rows=0,
    build=_build,
    prepare=_prepare,
    api_version=API_VERSION,
    model_disable_reasons=_model_disable_reasons,
    config_disable_reasons=_config_disable_reasons,
)

__all__ = [
    "API_VERSION",
    "ARCHITECTURE",
    "DEVICE_TARGETS",
    "NUMERICS",
    "REQUIREMENTS",
    "SERVER_ARGS",
    "SGLANG_READS",
    "SPEC",
    "TOLERANCES",
    "TP_SIZES",
    "precision_policy_reasons",
    "text_config_reasons",
    "toolchain_reasons",
]
