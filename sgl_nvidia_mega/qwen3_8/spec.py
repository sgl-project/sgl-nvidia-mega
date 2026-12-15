# SPDX-License-Identifier: Apache-2.0
"""The Qwen3.8 specs: the executor owns the target's and the MTP draft's forward."""

from sgl_nvidia_mega._sglang_spec import (
    MegakernelSpec,
    Numerics,
    NumericsKind,
    launch_options,
    make_requirements,
    provider_api_version,
)
from sgl_nvidia_mega.qwen3_8 import runtime

SGLANG_READS = {
    "kernels/plugin_kernels/nvidia/spec.py": (
        "MegakernelSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
}

_REQUIRES = make_requirements(
    device_targets=frozenset(
        {"sm_100", "sm_100a", "sm_103", "sm_103a", "sm_107", "sm_107a"}
    ),
    tp_sizes=frozenset({1, 4}),
    dtypes=frozenset({"bfloat16"}),
)
# The executor uses SGLang's stock steps for these launch configurations.
_LAUNCH_OPTIONS = launch_options(
    _REQUIRES,
    "speculative_algorithm",
    "enable_hierarchical_cache",
    "disaggregation_decode_enable_offload_kvcache",
    "enable_lmcache",
    "enable_flexkv",
    "disaggregation_mode",
    "enable_memory_saver",
    "enable_weights_cpu_backup",
    "enable_deterministic_inference",
    "rl_on_policy_target",
)
# S0 runs SGLang's own ops; kernel slots declare their tolerances as they land.
# Slot gdn_native_pdl keeps the reference's pre-sgl-project/sglang#46185 ReplaySSM verify
# arithmetic: bit for bit the reference, within 1.5e-5 of SGLang's verify output
# (gdn_front/replayssm_pdl.py).
_NUMERICS = Numerics(kind=NumericsKind.BITWISE)
# The target's step view: the typed EAGLE hybrid view (GDN metadata and pools, the
# prefill view and its graph tables) where SGLang offers binding kinds. The MTP draft
# keeps the default view: the EAGLE prefill view needs a linear-attention backend,
# which the draft has not.
_TARGET_BINDING = (
    {"binding": "eagle_hybrid"}
    if "binding" in getattr(MegakernelSpec, "__struct_fields__", ())
    else {}
)

# The executor's u-cache allocates its rings in prepare (the binding's preparation view).
_TARGET_PREPARE = (
    {"prepare": runtime.prepare}
    if "prepare" in getattr(MegakernelSpec, "__struct_fields__", ())
    else {}
)

# The prefill body of the target and of the MTP draft (Qwen3_8Executor.plan_body /
# forward_body) may be captured by breakable prefill graphs.
_PREFILL_GRAPH = {"prefill_graph": True} if runtime.prefill_graph_supported() else {}

SPEC = MegakernelSpec(
    name="Qwen3.8 forward executor",
    **_LAUNCH_OPTIONS,
    numerics=_NUMERICS,
    max_rows=runtime.MAX_ROWS,
    build=runtime.build,
    api_version=provider_api_version(),
    model_disable_reasons=runtime.model_reasons,
    config_disable_reasons=runtime.config_reasons,
    **_TARGET_BINDING,
    **_TARGET_PREPARE,
    **_PREFILL_GRAPH,
)

DRAFT_SPEC = MegakernelSpec(
    name="Qwen3.8 MTP draft executor",
    **_LAUNCH_OPTIONS,
    numerics=_NUMERICS,
    max_rows=runtime.MAX_ROWS,
    build=runtime.build,
    api_version=provider_api_version(),
    model_disable_reasons=runtime.model_reasons,
    **_PREFILL_GRAPH,
)
