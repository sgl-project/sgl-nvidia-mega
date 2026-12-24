# SPDX-License-Identifier: Apache-2.0
"""The host and provider enforce NVIDIA launch defaults exactly once."""

from types import SimpleNamespace

import pytest
from msgspec.structs import replace
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config

from sgl_nvidia_mega.common.launch import SGLANG_READS
from sgl_nvidia_mega.common.spec import API_VERSION, NvidiaRequirements
from sgl_nvidia_mega.muse_spark import HF_CONFIG
from sgl_nvidia_mega.muse_spark.spec import SPEC, VERIFY_SPEC

if API_VERSION == 5:
    from sglang.srt.kernel_plugins.nvidia.binding import (
        megakernel_config_disable_reasons,
    )
else:
    from sglang.srt.kernel_plugins.megakernel.validation import (
        megakernel_config_disable_reasons,
    )

LAUNCH_ARGS = SGLANG_READS["srt/arg_groups/fields/*.py"]


def _config(**options):
    values = dict.fromkeys(LAUNCH_ARGS, False)
    values.update(
        pp_size=1,
        nnodes=1,
        tp_size=1,
        enable_lora=None,
        lora_paths=[],
        speculative_algorithm=None,
        disaggregation_mode="null",
        cuda_graph_config=default_cuda_graph_config(),
        watchdog_timeout=300,
    )
    values.update(options)
    return SimpleNamespace(**values)


def _spec(check=None, **overrides):
    return replace(
        VERIFY_SPEC,
        name="test",
        requires=NvidiaRequirements(
            device_targets=frozenset({"sm_103"}),
            tp_sizes=frozenset({1}),
            server_args=overrides,
        ),
        config_disable_reasons=check,
    )


@pytest.mark.parametrize("arg", LAUNCH_ARGS)
def test_each_default_is_enforced_and_reported_once(arg):
    spec = _spec()
    assert (
        megakernel_config_disable_reasons(spec=spec, cfg=_config(), hf_config=None)
        == []
    )
    value = {
        "lora_paths": ["adapter"],
        "disaggregation_mode": "decode",
        "speculative_algorithm": "DFLASH",
        "rl_on_policy_target": "fsdp",
    }.get(arg, True if arg.startswith("enable_") else 2)
    cfg = _config(**{arg: value})
    expected = [f"{arg}={value!r} is in use and test does not accept it"]
    if arg == "lora_paths":
        expected.insert(0, "enable_lora=True is in use and test does not accept it")
    if API_VERSION == 5:
        assert spec.config_disable_reasons is None
    else:
        assert spec.config_disable_reasons(cfg, None) == expected
    assert (
        megakernel_config_disable_reasons(spec=spec, cfg=cfg, hf_config=None)
        == expected
    )


def test_model_overrides_and_checks_survive_derivation():
    def check(cfg, hf_config):
        return ["model restriction"]

    spec = replace(
        _spec(check, nnodes=frozenset(), ep_size=frozenset({8})), name="derived"
    )
    reasons = megakernel_config_disable_reasons(
        spec=spec,
        cfg=_config(pp_size=2, nnodes=2, ep_size=4),
        hf_config=None,
    )
    assert sorted(reasons) == sorted(
        [
            "pp_size=2 is in use and derived does not accept it",
            "ep_size 4 is not one of ['8']",
            "model restriction",
        ]
    )


def test_muse_two_node_exception_is_local_to_verify():
    assert "nnodes" not in SPEC.requires.server_args
    assert VERIFY_SPEC.requires.server_args["nnodes"] == frozenset()
    cfg = _config(
        nnodes=2,
        tp_size=8,
        ep_size=8,
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=8,
        attention_backend="trtllm_mha",
        kv_cache_dtype="fp8_e4m3",
        page_size=128,
        enable_unified_memory=False,
    )
    assert (
        megakernel_config_disable_reasons(
            spec=VERIFY_SPEC, cfg=cfg, hf_config=SimpleNamespace(**HF_CONFIG)
        )
        == []
    )


def test_kimi_k31_inherits_only_model_overrides():
    from sgl_nvidia_mega.kimi_k31.spec import SPEC as kimi

    assert kimi.requires.server_args["dcp_size"] == frozenset()
    assert "enable_lora" not in kimi.requires.server_args
