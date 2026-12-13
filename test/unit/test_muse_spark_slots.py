# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark slots that are not in the target-verify step, on CPU: each rule on the seven served points, the
slots one needs, the decision hooks get before the build (and the build's check that it matches), and the msfp
plugins that are slots: they register on GB300 in their order and pass through until the slot runs."""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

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

TP16_GROUP = {
    "draft2",
    "host2",
    "mintail3",
    "selector_proj_overlap",
}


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
POINTS = {
    "tp4_c64": dict(tp_size=4, ep_size=4, cuda_graph_config=_graphs(34)),
    "tp8_c4": dict(tp_size=8, ep_size=8, nnodes=2, cuda_graph_config=_graphs(1)),
    "tp16_c4": dict(tp_size=16, ep_size=16, nnodes=4, cuda_graph_config=_graphs(1)),
    "pd_prefill": dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        cuda_graph_config=_graphs(64, disabled=True),
    ),
    "pd_decode": dict(
        disaggregation_mode="decode",
        tp_size=8,
        ep_size=8,
        nnodes=2,
        cuda_graph_config=_graphs(64),
    ),
}


def _facts(point, **args):
    return plan.setup_facts(
        resolving_view(ServerArgs(**{**COMMON, **POINTS[point], **args})), False
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    # a register() below marks its module's hooks registered: restore that for the other tests
    for module in rules.MODULES.values():
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    msfp.facts.cache_clear()
    gate.reset()
    yield
    gate.reset()
    msfp.facts.cache_clear()


# ---- the rules ----


@pytest.mark.parametrize(
    "point, on",
    [
        ("tp16_c4", TP16_GROUP),
        # draft2's 16-rank boundary serves TP16 only
        ("tp8_c4", TP16_GROUP - {"draft2"}),
        ("pd_decode", TP16_GROUP - {"draft2"}),
        ("tp4_c64", TP16_GROUP - {"draft2"}),
        # a PD prefill server runs no decode round
        ("pd_prefill", set()),
    ],
)
def test_each_point_runs_the_tp16_group_slots_built_for_it(point, on):
    facts = _facts(point)
    assert TP16_GROUP - runtime.off_reasons(facts, frozenset(TP16_GROUP)).keys() == on


def test_every_slot_has_a_rule_a_hook_module_and_a_place():
    assert set(runtime.SHIPPED_SLOTS) == set(runtime.SLOT_RULES)
    assert TP16_GROUP <= set(runtime.SHIPPED_SLOTS)
    for slot, rule in runtime.SLOT_RULES.items():
        if rule.where != plan.IN_STEP:
            assert slot in rules.MODULES, slot
    assert msfp.SLOT_PLUGINS <= set(runtime.SHIPPED_SLOTS)
    assert msfp.SLOT_PLUGINS <= set(msfp.ENTRIES) and set(msfp.ENTRIES) == set(
        msfp.ORDER
    )


@pytest.mark.parametrize("tp", [2, 4, 8, 16])
def test_the_tp_rules(tp):
    f = _facts("tp16_c4", tp_size=tp, ep_size=tp)
    # at TP2 the verify tail is dtail1's, whose gather is not built for 2 ranks: SGLang's stock tail runs
    assert (rules.RULES["mintail3"].setup(f) == "") is (tp != 2)
    if tp == 2:
        assert "stock tail" in rules.RULES["mintail3"].setup(f)
        assert "push all-gather" in rules.RULES["dtail1"].setup(f)
    assert (rules.RULES["draft2"].setup(f) == "") is (tp == 16)
    assert "TP8 (the kernel serves tensor-parallel groups of [16])" in rules.RULES[
        "draft2"
    ].setup(_facts("tp8_c4"))


def test_draft2_runs_on_sglangs_custom_all_reduce(monkeypatch):
    # the boundary reads the Lamport two-shot workspace of SGLang's custom all-reduce, not another slot
    assert _facts("tp16_c4").custom_all_reduce
    off = _facts("tp16_c4", disable_custom_all_reduce=True)
    assert not off.custom_all_reduce
    assert "--disable-custom-all-reduce" in rules.RULES["draft2"].setup(off)
    monkeypatch.setenv(runtime.SLOTS_ENV, "draft2")
    assert runtime.slot_reasons() == []


# ---- the decision before the build ----


def _published(monkeypatch, early):
    import sglang.srt.runtime_context as rc

    calls = []
    monkeypatch.setattr(
        rc,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda name: True),
    )
    monkeypatch.setattr(runtime, "early_slots", lambda: calls.append(1) or early)
    return calls


def test_before_publish_no_slot_runs(monkeypatch):
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(
        rc,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda name: False),
    )
    assert not gate.on("host2")
    assert not gate.flag_build() and gate.early() is None


def test_hooks_before_the_build_read_the_flags_decision_once(monkeypatch):
    calls = _published(monkeypatch, frozenset({"host2"}))
    assert gate.on("host2") and not gate.on("draft2")
    assert gate.flag_build() and gate.early() == {"host2"}
    assert calls == [1]  # read once
    gate.activate({"host2", "verify_mk"})
    assert gate.on("verify_mk")


def test_without_the_flag_no_slot_runs_after_publish(monkeypatch):
    calls = _published(monkeypatch, None)
    assert not gate.on("host2")
    assert not gate.flag_build() and calls == [1]


def test_the_build_must_reach_the_decision_hooks_took(monkeypatch):
    for slot, module in rules.MODULES.items():
        monkeypatch.setattr(
            importlib.import_module(module),
            "HOOK_REFUSAL",
            "" if slot in TP16_GROUP else "not in this test",
        )
    from sgl_nvidia_mega.muse_spark.components import draft_candidates
    from sgl_nvidia_mega.muse_spark.sm103 import verify_mk

    monkeypatch.setattr(draft_candidates, "HOOK_REFUSAL", "")
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("tp16_c4"))
    monkeypatch.setattr(verify_mk, "install_slot", lambda model: None)
    widths = SimpleNamespace(widths=tuple(range(8, plan.MAX_ROWS + 1, 8)))
    _published(monkeypatch, frozenset(TP16_GROUP - {"host2"}))
    assert not gate.on("host2")
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ),
        pytest.raises(RuntimeError, match="hooks before it decided"),
    ):
        runtime.build("model", widths)
    gate.reset()
    _published(monkeypatch, frozenset(TP16_GROUP | {"draft_candidates"}))
    assert gate.on("host2")
    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_rank=0),
    ):
        built = runtime.build("model", widths)
    assert built.slots == TP16_GROUP | {"verify_mk", "draft_candidates"}


# ---- the msfp slot plugins ----

TP16_RECIPE = "draft2,host2,minlat,mintail4,mintail3"


def test_the_registration_order_keeps_every_recipes_order():
    # the order the dev recipes listed the plugins in (before the flag) is the order the slots wrap in
    pd = "dmoe6,dmoe8,draft3,draft5,draft6,dtail1,host2,dswa,m11,m9,mka,mkb".split(",")
    rank = {n: i for i, n in enumerate(msfp.ORDER)}
    for recipe in (pd, TP16_RECIPE.split(",")):
        assert set(recipe) <= msfp.SLOT_PLUGINS
        assert recipe == sorted(recipe, key=rank.__getitem__)
    assert [n for n in msfp.ORDER if n in msfp.SLOT_PLUGINS][:3] == [
        "dmoe6",
        "dmoe8",
        "draft2",
    ]


@pytest.fixture
def hooks(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **kw: seen.setdefault(target, []).append(hook),
    )
    return seen


@pytest.mark.parametrize("name", sorted(msfp.SLOT_PLUGINS))
def test_a_slot_plugin_registers_without_the_switch(name, hooks, monkeypatch):
    module, entry = msfp.ENTRIES[name]
    mod = importlib.import_module(f"{msfp.__name__}.{module}")
    monkeypatch.setattr(mod, "HOOK_REFUSAL", "the hook did not register at plugin load")
    getattr(mod, entry)()
    assert mod.HOOK_REFUSAL == "" and hooks
    assert not msfp.slot_on(name)  # no flag
    gate.activate({name})
    assert msfp.slot_on(name)
    gate.activate(set())
    assert not msfp.slot_on(name)


def test_slot_plugins_register_on_gb300_only(monkeypatch, hooks):
    from sgl_nvidia_mega.muse_spark import components
    from sgl_nvidia_mega.muse_spark.components import bed

    monkeypatch.setattr(msfp, "_registered", None)
    monkeypatch.setattr(bed, "report", lambda *a, **k: None)
    monkeypatch.setattr(components, "_capability", lambda: (10, 3))
    done = []
    monkeypatch.setattr(msfp, "_register_slot", done.append)
    assert msfp.register_all() == {}
    assert done == [n for n in msfp.ORDER if n in msfp.SLOT_PLUGINS]
    monkeypatch.setattr(msfp, "_registered", None)
    monkeypatch.setattr(components, "_capability", lambda: (9, 0))
    done.clear()
    assert msfp.register_all() == {} and done == []


def test_host2_runs_its_glue_when_its_slot_runs():
    host2 = importlib.import_module(f"{msfp.__name__}.host2w.host2_plugin")
    assert not host2._glue_on()
    gate.activate({"host2"})
    assert host2._glue_on()
    gate.activate(set())
    assert not host2._glue_on()


def test_host2_logs_what_runs_not_the_old_switch(monkeypatch, caplog):
    host2 = importlib.import_module(f"{msfp.__name__}.host2w.host2_plugin")
    monkeypatch.setattr(host2, "_GLUE_STATE", {})
    gate.activate({"host2"})
    with caplog.at_level("WARNING"):
        for _ in range(3):
            assert host2._glue_on()
    lines = [r.getMessage() for r in caplog.records]
    assert lines == ["host2 draft_glue runs=True (via the flag's slot)"]


def test_draft2_defers_only_its_layers_projections():
    d2 = importlib.import_module(f"{msfp.__name__}.draft2.draft2_plugin")
    mine, other = object(), object()
    seen = []

    def original(lin, x, skip_all_reduce=False, *a, **kw):
        seen.append((lin, skip_all_reduce))

    d2._defer_forward(mine)
    d2._row_forward_around(original, mine, "x")
    d2._DEFER[0] = True
    try:
        d2._row_forward_around(original, mine, "x")
        d2._row_forward_around(original, other, "x")
    finally:
        d2._DEFER[0] = False
        d2._st["deferred"].discard(id(mine))
    assert seen == [(mine, False), (mine, True), (other, False)]


def test_mintail3_yields_to_dtail1():
    m3 = importlib.import_module(f"{msfp.__name__}.vtails.mintail3_plugin")
    gate.activate({"mintail3"})
    assert m3._on()
    gate.activate({"mintail3", "dtail1"})
    assert not m3._on()


def test_mintail3_hooks_the_accept_through_the_registry(hooks):
    m3 = importlib.import_module(f"{msfp.__name__}.vtails.mintail3_plugin")
    m3.register()
    target = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2._selector_sampling_accept"
    assert hooks[target] == [m3._ssa_around]
    assert "types" not in vars(m3)  # no instance override left
    called = []
    m3._ssa_around(lambda w, **kw: called.append(kw), "worker", next_token_logits="t")
    assert called == [{"next_token_logits": "t"}]


def test_selector_proj_overlap_registers_and_follows_the_slot(hooks, monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103 import selector_proj_overlap as spo

    monkeypatch.setattr(spo, "pins_match", lambda: (True, ""))
    assert spo.register() is False and spo.HOOK_REFUSAL == ""
    assert not spo._on()
    gate.activate({"selector_proj_overlap"})
    assert spo._on()


def test_the_module_is_importable_without_cuda():
    assert "sgl_nvidia_mega.muse_spark.runtime.slots" in sys.modules
