# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark Open megakernel's spec: the setups it serves and its build.

SGLang checks the requirements at argument resolution and the model at load
(``sglang.kernels.plugin_kernels.nvidia``); an unsupported setup stops the
server on every rank, listing every reason. This module stays light: SGLang
imports it in the launcher.

``Requirements`` holds only what every slot needs. What one slot needs (the TP
size, the KV cache dtype and page size, the attention backend, ...) is that
slot's rule (runtime.SLOT_RULES): a setup is refused when no requested slot
serves it, with each slot's reason.
"""

from __future__ import annotations

import os

from sglang.kernels.plugin_kernels.nvidia.spec import (
    Feature,
    MegakernelSpec,
    Numerics,
    NumericsKind,
    Requirements,
)

from sgl_nvidia_mega.muse_spark import HF_CONFIG
from sgl_nvidia_mega.muse_spark.plan import MAX_ROWS

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": (
        "Feature",
        "SPECULATIVE_DECODING",
        "EXPERT_PARALLEL",
        "MULTI_NODE_TP",
        "PD_DISAGGREGATION",
        "KV_OFFLOAD",
        "MegakernelSpec",
        "Numerics",
        "NumericsKind",
        "TOLERANCE",
        "Requirements",
        "decode_graph_backends",
        "config_disable_reasons",
        "register_hooks",
    ),
    "srt/model_executor/runner/__init__.py": ("get_is_capture_mode",),
    # the settings plan.setup_facts reads
    "srt/model_executor/cuda_graph_config.py": (
        "decode",
        "backend",
        "bs",
        "max_bs",
        '"disabled"',
    ),
    "srt/arg_groups/fields/*.py": (
        "cuda_graph_config",
        "disaggregation_mode",
        "tp_size",
        "ep_size",
        "pp_size",
        "attn_dp_size",
        "nnodes",
        "kv_cache_dtype",
        "page_size",
        "attention_backend",
        "speculative_draft_attention_backend",
        "speculative_num_draft_tokens",
        "max_running_requests",
        "enable_hierarchical_cache",
        "enable_unified_memory",
        "enable_layernorm_sp",
        "enable_megamoe_for_layernorm_sp",
        "disable_custom_all_reduce",
    ),
    "srt/environ.py": (
        "envs",
        "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION",
        "SGLANG_USE_HND_KVCACHE",
        "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
    ),
}


# the SGLang megakernel contract this spec is written against
API_VERSION = 4

# Test-only switch that runs the covered step eagerly (a parity check)
EAGER_TEST_SWITCHES = ("SGLANG_NVIDIA_MEGAKERNEL_PARITY",)


def eager_steps_allowed() -> bool:
    return any(os.environ.get(k, "") not in ("", "0") for k in EAGER_TEST_SWITCHES)


def serves_this_step() -> bool:
    """A covered step runs the megakernel only while SGLang captures its decode
    CUDA graphs (their warm-ups included), or eagerly under a test-only switch."""
    from sglang.srt.model_executor.runner import get_is_capture_mode

    return get_is_capture_mode() or eager_steps_allowed()


# GB300 only: the kernels come from the sm_107 (Rubin) line and were ported to
# sm_103 (PORT-NOTES-sm103.md); verify_mk is built for sm_103a's 152 SMs.
ISAS = frozenset({"sm_103"})

# The slot components (components.register_hooks installs them as SGLang hooks with the flag, before the model is
# built) come in sets, by the GPU architectures each is built for: muse_spark/components and muse_spark/sm103 (GB300
# only). The loader reads the device's architecture once and registers sm103 only on the architectures listed for it
# here. On Rubin the plugin load runs the Rubin line's loader instead (components._register_all_sm107: the MUSE_VR_* components, with the Rubin set
# muse_spark/sm107, registered only on the architectures listed for "sm107"; it holds this table as
# components.SM107_COMPONENT_ISAS).
COMPONENT_ISAS = {
    "components": frozenset({"sm_103", "sm_107"}),
    "sm107": frozenset({"sm_107"}),
    "sm103": frozenset({"sm_103"}),
}

REQUIREMENTS = Requirements(
    isas=ISAS,
    # empty: each slot checks the TP sizes it is built for (runtime.SLOT_RULES)
    tp_sizes=frozenset(),
    dtypes=frozenset({"bfloat16"}),
    # a PD prefill server captures no decode graph; a server that runs target
    # verify needs them (_config_disable_reasons)
    decode_graph_backends=frozenset({"full", "disabled"}),
    server_args={
        # the NVFP4 experts, read in place in the layout of FlashInfer's TRT-LLM MoE
        "quantization": frozenset({"modelopt_fp4"}),
        "moe_runner_backend": frozenset({"flashinfer_trtllm"}),
        # uniform verify steps of requests x draft block, the DFlash taps and drafter
        "speculative_algorithm": frozenset({"DFLASH"}),
        # the kernels read weights in place, after SGLang's last conversion
        "startup_weight_load_mode": frozenset({"serial"}),
    },
    hf_config=HF_CONFIG,
)

# The slots replace a norm, an attention call or a boundary reduction with a
# fused form of the same arithmetic in the same order; none is bitwise with the
# stock path, so the declared agreement is a tolerance.
NUMERICS = Numerics(
    kind=NumericsKind.TOLERANCE,
    tolerances={
        # GSM8K 5-shot (1319 questions, greedy) against the stock forward: about one standard error of the
        # difference of two runs at an accuracy near 0.95 (sqrt(2 * 0.95 * 0.05 / 1319) ~= 0.0085).
        "gsm8k_5shot.accuracy.abs": 0.01,
    },
)


def _config_disable_reasons(cfg, hf_config) -> list[str]:
    from sglang.srt.environ import envs

    from sgl_nvidia_mega.muse_spark import runtime
    from sgl_nvidia_mega.muse_spark.plan import setup_facts

    facts = setup_facts(
        cfg,
        envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.get(),
        envs.SGLANG_USE_HND_KVCACHE.get(),
        envs.SGLANG_OPT_DFLASH_SPARSE_VERIFY.get(),
    )
    reasons = runtime.slot_reasons()
    if (
        facts.runs_target_verify
        and cfg.cuda_graph_config.decode.backend == "disabled"
        and not eager_steps_allowed()
    ):
        reasons.append(
            "decode CUDA graphs are disabled: this spec covers the target-verify "
            "step as it is captured; enable decode CUDA graphs"
        )
    return reasons + runtime.coverage_reasons(facts)


def _model_disable_reasons(model, hf_config) -> list[str]:
    from sgl_nvidia_mega.muse_spark import runtime

    return runtime.model_disable_reasons(model)


def _build(model, hf_config, ctx):
    from sgl_nvidia_mega.muse_spark import runtime

    return runtime.build(model, ctx)


def _register_hooks() -> None:
    from sgl_nvidia_mega.muse_spark import components

    components.register_hooks()


SPEC = MegakernelSpec(
    name="Muse Spark Open",
    requires=REQUIREMENTS,
    features=frozenset(
        {
            Feature.SPECULATIVE_DECODING,
            Feature.EXPERT_PARALLEL,
            Feature.MULTI_NODE_TP,
            Feature.PD_DISAGGREGATION,
            Feature.KV_OFFLOAD,
        }
    ),
    numerics=NUMERICS,
    max_rows=MAX_ROWS,
    build=_build,
    api_version=API_VERSION,
    model_disable_reasons=_model_disable_reasons,
    config_disable_reasons=_config_disable_reasons,
    register_hooks=_register_hooks,
)
