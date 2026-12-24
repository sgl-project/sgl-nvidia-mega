# SPDX-License-Identifier: Apache-2.0
"""Launch options NVIDIA providers must explicitly support."""

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

SGLANG_READS = {
    "srt/arg_groups/fields/*.py": (
        "pp_size",
        "nnodes",
        "attn_dp_size",
        "ep_size",
        "enable_eplb",
        "attn_cp_size",
        "dcp_size",
        "enable_prefill_cp",
        "speculative_algorithm",
        "enable_two_batch_overlap",
        "enable_single_batch_overlap",
        "enable_lora",
        "lora_paths",
        "disaggregation_mode",
        "enable_return_routed_experts",
        "enable_return_indexer_topk",
        "enable_hierarchical_cache",
        "disaggregation_decode_enable_offload_kvcache",
        "enable_lmcache",
        "enable_flexkv",
        "enable_hisparse",
        "enable_memory_saver",
        "enable_weights_cpu_backup",
        "cpu_offload_gb",
        "offload_group_size",
        "enable_torch_compile",
        "enable_deterministic_inference",
        "rl_on_policy_target",
    ),
}

_DEFAULT_LAUNCH_REJECTIONS = {
    "pp_size": lambda value: value > 1,
    "nnodes": lambda value: value > 1,
    "attn_dp_size": lambda value: (value or 1) > 1,
    "ep_size": lambda value: (value or 1) > 1,
    "enable_eplb": bool,
    "attn_cp_size": lambda value: (value or 1) > 1,
    "dcp_size": lambda value: (value or 1) > 1,
    "enable_prefill_cp": bool,
    "speculative_algorithm": lambda value: value is not None,
    "enable_two_batch_overlap": bool,
    "enable_single_batch_overlap": bool,
    "enable_lora": bool,
    "lora_paths": bool,
    "disaggregation_mode": lambda value: (value or "null") != "null",
    "enable_return_routed_experts": bool,
    "enable_return_indexer_topk": bool,
    "enable_hierarchical_cache": bool,
    "disaggregation_decode_enable_offload_kvcache": bool,
    "enable_lmcache": bool,
    "enable_flexkv": bool,
    "enable_hisparse": bool,
    "enable_memory_saver": bool,
    "enable_weights_cpu_backup": bool,
    "cpu_offload_gb": lambda value: (value or 0) > 0,
    "offload_group_size": lambda value: (value or 0) > 0,
    "enable_torch_compile": bool,
    "enable_deterministic_inference": bool,
    "rl_on_policy_target": bool,
}


@dataclass(frozen=True)
class LaunchChecks:
    name: str
    overrides: Mapping[str, frozenset]
    model_check: Optional[Callable[[Any, Any], list[str]]]

    def __call__(self, cfg, hf_config) -> list[str]:
        reasons = []
        for arg, rejects in _DEFAULT_LAUNCH_REJECTIONS.items():
            if arg in self.overrides:
                continue
            value = getattr(cfg, arg)
            if arg == "enable_lora" and value is None and cfg.lora_paths:
                value = True
            if rejects(value):
                reasons.append(
                    f"{arg}={value!r} is in use and {self.name} does not accept it"
                )
        if self.model_check is not None:
            reasons.extend(self.model_check(cfg, hf_config))
        return reasons
