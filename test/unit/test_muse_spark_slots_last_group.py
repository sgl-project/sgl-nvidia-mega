# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The last group of Muse Spark slots (swa_t, draft5, draft_kv_append, minlat, mintail4), on CPU: each
rule on the served points, draft5's request counts, the slot list's control, the settings each slot runs with
under the flag (and the old switches without it), and hooks that register without their switches and pass through
until the slot runs."""

from __future__ import annotations

import importlib

import pytest
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.server_args import ServerArgs

from sgl_nvidia_mega.muse_spark import gate, plan, runtime
from sgl_nvidia_mega.muse_spark.runtime import slots as rules
from sgl_nvidia_mega.muse_spark.sm103 import msfp

GROUP = {"swa_t", "draft5", "draft_kv_append", "minlat", "mintail4"}
PLUGINS = {"draft5", "minlat", "mintail4"}


def _graphs(max_bs, disabled=False):
    cfg = with_phase(default_cuda_graph_config(), Phase.DECODE, max_bs=max_bs)
    if disabled:
        cfg = with_phase(cfg, Phase.DECODE, backend=Backend.DISABLED)
    return cfg


COMMON = dict(
    model_path="dummy",
    enable_nvidia_megakernel=True,
    quantization="modelopt_fp4",
    moe_runner_backend="flashinfer_trtllm",
    kv_cache_dtype="fp8_e4m3",
    speculative_algorithm="DFLASH",
    speculative_num_draft_tokens=8,
    page_size=128,
)


def _decode(max_bs, page, draft):
    return dict(
        disaggregation_mode="decode",
        tp_size=8,
        ep_size=8,
        nnodes=2,
        page_size=page,
        speculative_draft_attention_backend=draft,
        cuda_graph_config=_graphs(max_bs),
    )


# The served points of the dev recipes (their attention backends, page sizes and decode graph sizes)
POINTS = {
    "tp4_c64": dict(
        tp_size=4,
        ep_size=4,
        enable_layernorm_sp=True,
        speculative_draft_attention_backend="trtllm_mha",
        cuda_graph_config=_graphs(34),
    ),
    "tp8_c4": dict(
        tp_size=8,
        ep_size=8,
        nnodes=2,
        enable_layernorm_sp=True,
        attention_backend="trtllm_mha",
        speculative_draft_attention_backend="fa4",
        cuda_graph_config=_graphs(1),
    ),
    "tp16_c4": dict(
        tp_size=16,
        ep_size=16,
        nnodes=4,
        speculative_draft_attention_backend="fa4",
        cuda_graph_config=_graphs(1),
    ),
    "1p2d_decode": _decode(4, 128, "fa4"),
    "2p3d_decode": _decode(24, 64, "trtllm_mha"),
    "3p3d_decode": _decode(32, 64, "trtllm_mha"),
    "5p3d_decode": _decode(64, 64, "trtllm_mha"),
    "1p2d_prefill": dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        speculative_draft_attention_backend="fa4",
        enable_layernorm_sp=True,
        cuda_graph_config=_graphs(64, disabled=True),
    ),
}


def _facts(point, **args):
    return plan.setup_facts(
        resolving_view(ServerArgs(**{**COMMON, **POINTS[point], **args})), False
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for module in rules.MODULES.values():
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    msfp.facts.cache_clear()
    gate.reset()
    yield
    gate.reset()


def _hooks_registered(monkeypatch):
    for slot in GROUP:
        mod = importlib.import_module(rules.MODULES[slot])
        monkeypatch.setattr(mod, "HOOK_REFUSAL", "")


# ---- the rules ----


@pytest.mark.parametrize(
    "point, on",
    [
        # 4 KV heads per rank, up to 34 requests: SWA-T's 6-48 window; a trtllm_mha draft
        ("tp4_c64", {"swa_t"}),
        # 2 KV heads per rank at one request (SWA-T serves 12-32); the fa4 draft's one-request steps
        ("tp8_c4", {"draft_kv_append"}),
        # 1 KV head per rank; the 16-rank TP / EP and its LM-head shard
        ("tp16_c4", {"draft_kv_append", "minlat", "mintail4"}),
        # up to 4 requests: draft5's request counts
        ("1p2d_decode", {"draft5", "draft_kv_append"}),
        # pages of 64 and a trtllm_mha draft
        ("2p3d_decode", set()),
        ("3p3d_decode", set()),
        ("5p3d_decode", set()),
        # a PD prefill server runs no target-verify step or draft round
        ("1p2d_prefill", set()),
    ],
)
def test_each_point_runs_the_group_slots_built_for_it(point, on):
    facts = _facts(point)
    assert GROUP - runtime.off_reasons(facts, frozenset(GROUP)).keys() == on


def test_the_group_is_shipped_with_its_hook_modules():
    assert GROUP <= set(runtime.SHIPPED_SLOTS)
    assert GROUP <= set(rules.MODULES)
    assert PLUGINS <= msfp.SLOT_PLUGINS
    # draft_kv_append writes the same bytes as SGLang's own append; the others change the arithmetic
    assert GROUP - {"draft_kv_append"} <= runtime.NUMERICS_CHANGE_SLOTS
    assert "draft_kv_append" not in runtime.NUMERICS_CHANGE_SLOTS


def test_draft5_runs_the_steps_of_two_requests_and_more(monkeypatch):
    _hooks_registered(monkeypatch)
    slots, off = runtime._decide(_facts("1p2d_decode"))
    assert {"draft5", "draft_kv_append"} <= slots
    slots, off = runtime._decide(_facts("tp8_c4"))
    assert "draft_kv_append" in slots and "draft5" not in slots
    assert "fewer than 2 requests" in off["draft5"]


def test_the_decision_on_each_point(monkeypatch):
    _hooks_registered(monkeypatch)
    want = {
        "tp4_c64": {"swa_t"},
        "tp8_c4": {"draft_kv_append"},
        "tp16_c4": {"draft_kv_append", "minlat", "mintail4"},
        "1p2d_decode": {"draft5", "draft_kv_append"},
        "2p3d_decode": set(),
        "3p3d_decode": set(),
        "5p3d_decode": set(),
        "1p2d_prefill": set(),
    }
    for point, on in want.items():
        assert runtime._decide(_facts(point))[0] & GROUP == on, point


def test_a_hook_that_did_not_register_keeps_its_slot_off(monkeypatch):
    _hooks_registered(monkeypatch)
    from sgl_nvidia_mega.muse_spark.components import draft_kv_append

    monkeypatch.setattr(draft_kv_append, "HOOK_REFUSAL", "pin x moved")
    slots, off = runtime._decide(_facts("tp8_c4"))
    assert "draft_kv_append" not in slots and "pin x moved" in off["draft_kv_append"]


def test_the_slot_list_runs_only_the_listed_slots(monkeypatch):
    _hooks_registered(monkeypatch)
    monkeypatch.setenv(runtime.SLOTS_ENV, "")
    assert (
        runtime._decide(_facts("tp16_c4"))[0] == frozenset()
    )  # every step's stock code
    monkeypatch.setenv(runtime.SLOTS_ENV, "swa_t,draft_kv_append")
    assert runtime._decide(_facts("tp4_c64"))[0] == {"swa_t"}
    assert runtime._decide(_facts("tp8_c4"))[0] == {"draft_kv_append"}
    monkeypatch.setenv(runtime.SLOTS_ENV, "draft5")
    assert runtime._decide(_facts("1p2d_decode"))[0] == {"draft5"}
    assert runtime.slot_reasons() == []


def test_the_rules_say_why():
    swa_t = rules.RULES["swa_t"].setup
    assert "pages of 64" in swa_t(_facts("2p3d_decode"))
    assert "1 KV heads per rank" in swa_t(_facts("tp16_c4"))
    assert "serves from 12 requests at 2 KV heads" in swa_t(_facts("tp8_c4"))
    assert "serves from 6 requests at 4 KV heads" in swa_t(
        _facts("tp4_c64", cuda_graph_config=_graphs(5))
    )
    assert swa_t(_facts("tp4_c64", cuda_graph_config=_graphs(6))) == ""
    assert "attention backend triton" in swa_t(
        _facts("tp4_c64", attention_backend="triton")
    )
    assert "draft attention backend trtllm_mha" in rules.RULES["draft5"].setup(
        _facts("tp4_c64")
    )
    assert "fewer than 2 requests run SGLang's draft attention" in rules.RULES[
        "draft5"
    ].setup(_facts("tp8_c4"))
    assert rules.DRAFT5_MIN_REQS == 2
    assert "PD prefill" in rules.RULES["draft_kv_append"].setup(_facts("1p2d_prefill"))
    assert "TP8" in rules.RULES["minlat"].setup(_facts("tp8_c4"))
    assert "attention DP" in rules.RULES["minlat"].setup(_facts("tp16_c4", ep_size=8))
    assert "LM-head shards of 16384 rows" in rules.RULES["mintail4"].setup(
        _facts("tp8_c4")
    )


def test_the_rules_read_the_setup_not_a_tested_list():
    # SWA-T's window follows the KV heads on each rank of the attention TP group
    assert rules.kv_heads_per_rank(_facts("tp8_c4")) == 2
    assert rules.kv_heads_per_rank(_facts("tp4_c64")) == 4
    assert rules.kv_heads_per_rank(_facts("tp16_c4")) == 1
    # the fa4 draft's slots follow the draft backend, whatever the TP
    for point in ("tp4_c64", "2p3d_decode"):
        f = _facts(point, speculative_draft_attention_backend="fa4")
        assert rules.RULES["draft_kv_append"].setup(f) == ""
    assert rules.SWA_T_REQS == {2: (12, 32), 4: (6, 48)}
    assert rules.MINTAIL4_SHARD_ROWS == (rules.VOCAB // 16,)


# ---- the settings under the flag ----


def test_swa_t_runs_its_constants_under_the_flag(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va

    monkeypatch.setitem(va._state, "pins", True)
    monkeypatch.setitem(va._state, "swa_t_qk_arith", True)
    assert not va._swat_on()  # no flag
    gate.activate({"swa_t"})
    assert va._swat_on()
    assert va._swat_window(2) == (12, 32) and va._swat_window(4) == (6, 48)
    # the QK prologue only where the running Triton release has a validated arithmetic
    assert va._swat_qk_validated()
    monkeypatch.setitem(va._state, "swa_t_qk_arith", False)
    assert not va._swat_qk_validated()
    gate.activate(set())
    assert not va._swat_on()
    monkeypatch.setitem(va._state, "pins", False)
    gate.activate({"swa_t"})
    assert not va._swat_on()


# ---- hooks that register without their switch ----


def _registry(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **kw: seen.setdefault(target, []).append(hook),
    )
    return seen


def test_draft_kv_append_hook_registers_without_its_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import draft_kv_append as dka

    seen = _registry(monkeypatch)
    assert dka.register() is False and dka.HOOK_REFUSAL == ""
    assert set(seen) == {dka.TARGET, dka.TARGET_LOAD}
    (hook,) = seen[dka.TARGET]
    ran = []
    monkeypatch.setattr(dka, "store_all", lambda original, w, **k: ran.append(1))
    calls = []
    hook(lambda *a, **k: calls.append("stock"), "worker", layer_kv=[])
    gate.activate({"draft_kv_append"})
    hook(lambda *a, **k: calls.append("stock"), "worker", layer_kv=[])
    gate.activate(set())
    hook(lambda *a, **k: calls.append("stock"), "worker", layer_kv=[])
    assert calls == ["stock", "stock"] and ran == [1]


def test_draft_kv_append_builds_its_kernel_when_the_draft_loads(monkeypatch):
    """The kernel is built at load (after the draft model's weights), never at the first append."""
    from sgl_nvidia_mega.muse_spark.components import draft_kv_append as dka

    seen = _registry(monkeypatch)
    dka.register()
    (after,) = seen[dka.TARGET_LOAD]
    built = []
    monkeypatch.setattr(dka, "module", lambda pdl: built.append(pdl))
    monkeypatch.setattr(dka, "_use_pdl", lambda: False)
    assert after("result", "draft model") == "result" and built == []
    gate.activate({"draft_kv_append"})
    assert after("result", "draft model") == "result" and built == [False]
    gate.activate(set())


def _plugin_hooks(monkeypatch, name):
    seen = _registry(monkeypatch)
    module, entry = msfp.ENTRIES[name]
    mod = importlib.import_module(f"{msfp.__name__}.{module}")
    getattr(mod, entry)()
    assert mod.HOOK_REFUSAL == ""
    return seen


def test_minlat_hooks_pass_through_until_the_slot_runs(monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.minlat import minlat_plugin as ml

    seen = _plugin_hooks(monkeypatch, "minlat")
    assert len(seen) == 5
    # the init hooks leave the model alone; the AROUND hooks call SGLang's own code
    assert ml._model_init_after(None, object()) is None
    assert ml._moe_init_after(None, object()) is None
    assert ml._forward_experts_around(lambda *a, **k: "stock", object()) == "stock"
    assert ml._gemm_ag_supported_around(lambda *a: False, "comm", "x", "w") is False
    assert msfp.slot_on("minlat") is False
    gate.activate({"minlat"})
    assert msfp.slot_on("minlat") is True


def test_mintail4_hooks_pass_through_until_the_slot_runs(monkeypatch):
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.mintail4 import mintail4_plugin as mt4

    seen = _plugin_hooks(monkeypatch, "mintail4")
    assert len(seen) == 1
    h = torch.zeros(1, 8, dtype=torch.bfloat16)
    w = torch.zeros(16, 8, dtype=torch.bfloat16)
    for out_dtype in (None, torch.float32):
        call = dict(hidden_states=h, weight=w, out_dtype=out_dtype, out=None)
        assert mt4._lmh_around(lambda *a, **k: "stock", "lp", **call) == "stock"
    assert msfp.slot_on("mintail4") is False
    gate.activate({"mintail4"})
    assert msfp.slot_on("mintail4") is True
    # a host tensor never takes the CUDA kernels
    assert mt4._lmh_around(lambda *a, **k: "stock", "lp", **call) == "stock"


def test_draft5_hooks_pass_through_until_the_slot_runs(monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.draft5.draft5_plugin import hooks as d5

    seen = _plugin_hooks(monkeypatch, "draft5")
    assert len(seen) == 2
    # the slot off: SGLang's own answer (None: store and attend as stock) and no kernel load
    stock = d5._fused_around(
        lambda *a, **k: None,
        object(),
        q="q",
        k="k",
        v="v",
        layer=object(),
        forward_batch=object(),
    )
    assert stock is None
    assert d5._post_load_after("loaded", object()) == "loaded"
    assert msfp.slot_on("draft5") is False
    gate.activate({"draft5"})
    assert msfp.slot_on("draft5") is True


def test_draft3_and_draft6_hooks_pass_through_until_the_slot_runs(monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.draft3.draft3_plugin import hooks as d3
    from sgl_nvidia_mega.muse_spark.sm103.msfp.draft6.draft6_plugin import hooks as d6

    assert len(_plugin_hooks(monkeypatch, "draft3")) == 4
    assert len(_plugin_hooks(monkeypatch, "draft6")) == 4
    stock = lambda *a, **k: "stock"  # noqa: E731
    assert d3._gate_up_act_around(stock, object(), "x") == "stock"
    assert d3._post_load_after("loaded", object()) == "loaded"
    assert d6._trigger_around(lambda *a: False, object(), object(), "x") is False
    assert d6._defers_output_around(lambda *a: False, object(), "h") is False
    assert d6._fan_around(stock, object(), "h", "c", "r", object()) == "stock"
    assert d6._post_load_after("loaded", object()) == "loaded"
    assert not msfp.slot_on("draft3") and not msfp.slot_on("draft6")


# ---- the bounds the other groups share with this one ----


def test_the_pd_decode_tables_and_the_cost_rules_say_why():
    # the PD decode group's row ranges are their tables' (3P3D: 256 rows, above draft3's M <= 128)
    for slot in ("draft3", "draft6", "m11", "mkb", "dmoe6", "dmoe8", "mka", "dswa"):
        why = rules.RULES[slot].setup(_facts("3p3d_decode"))
        assert why.endswith(f"({why.split('(')[-1]}") and rules.TABLE in why, slot
    assert "up to 128" in rules.RULES["draft3"].setup(_facts("3p3d_decode"))
    # draft_candidates: a cost rule (wider servers run SGLang's candidates)
    why = rules.RULES["draft_candidates"].setup(_facts("2p3d_decode"))
    assert "up to 64: where it pays off" in why
    assert rules.RULES["draft_candidates"].setup(_facts("tp16_c4")) == ""
