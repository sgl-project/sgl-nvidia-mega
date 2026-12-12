# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Resolve the SGLang megakernel contract across supported host layouts."""

from functools import cache
from importlib import import_module
from types import ModuleType

from msgspec.structs import replace

_SPEC_MODULES = (
    "sglang.kernels.plugin_kernels.megakernel.spec",
    "sglang.kernels.plugin_kernels.nvidia.spec",
)
_LEGACY_SPEC = "sglang.srt.megakernels.spec"


@cache
def load_spec() -> ModuleType:
    for module in _SPEC_MODULES:
        try:
            return import_module(module)
        except ModuleNotFoundError as error:
            missing = error.name or ""
            if not missing.startswith("sglang.") or not (
                module == missing or module.startswith(f"{missing}.")
            ):
                raise
    return import_module(_LEGACY_SPEC)


def __getattr__(name: str):
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(load_spec(), name)


def make_requirements(*, device_targets: frozenset[str], **kwargs):
    """Build requirements using the field name supported by the host."""
    requirements = load_spec().Requirements
    field = "device_targets" if hasattr(requirements, "device_targets") else "isas"
    return requirements(**{field: device_targets}, **kwargs)


def get_device_targets(requirements) -> frozenset[str]:
    if hasattr(requirements, "device_targets"):
        return requirements.device_targets
    return requirements.isas


def provider_api_version(legacy: int = 4) -> int:
    """Select the contract implemented by this release of the provider."""
    return 5 if hasattr(load_spec().Requirements, "ragged_verify_modes") else legacy


_LEGACY_FEATURE_ARGS = {
    "MULTI_NODE_TP": ["nnodes"],
    "SPECULATIVE_DECODING": ["speculative_algorithm"],
    "EXPERT_PARALLEL": ["ep_size"],
    "PD_DISAGGREGATION": ["disaggregation_mode"],
    "PIPELINE_PARALLEL": ["pp_size"],
    "KV_OFFLOAD": [
        "enable_hierarchical_cache",
        "disaggregation_decode_enable_offload_kvcache",
        "enable_lmcache",
        "enable_flexkv",
    ],
    "DP_ATTENTION": ["attn_dp_size"],
    "CONTEXT_PARALLEL": ["attn_cp_size", "dcp_size", "enable_prefill_cp"],
    "MEMORY_RELEASE": ["enable_memory_saver", "enable_weights_cpu_backup"],
    "DETERMINISTIC_INFERENCE": [
        "enable_deterministic_inference",
        "rl_on_policy_target",
    ],
}


def launch_options(requirements, *args: str) -> dict:
    """Admit these resolved server args, retaining any more specific constraints."""
    if provider_api_version() == 5:
        return {
            "requires": replace(
                requirements,
                server_args={
                    **dict.fromkeys(args, frozenset()),
                    **requirements.server_args,
                },
            )
        }

    # SGLang API v4 and older accept grouped opt-ins through their enum.
    enum = getattr(load_spec(), "Feature")
    return {
        "requires": requirements,
        "features": frozenset(
            enum[name]
            for name, fields in _LEGACY_FEATURE_ARGS.items()
            if all(field in args for field in fields)
        ),
    }
