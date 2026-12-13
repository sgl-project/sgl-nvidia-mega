# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The PD decode and prefill groups of Muse Spark slots, on CPU: each rule on the served points (the slots, what they
need and what they yield to), the values each slot plugin takes under the flag in place of its old variables, the
fawx overlay's variant of full_attn_wide, and the per-instance overrides that replace instance attributes."""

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
from sgl_nvidia_mega.muse_spark.sm103.msfp import instance_hooks

DECODE_GROUP = {
    "rwp",
    "skew2",
    "m9",
    "fxt1",
    "pt19",
    "dmoe6",
    "mka",
    "dmoe8",
    "mkb",
    "m11",
    "hop3s1",
    "hop2aro",
    "dswa",
    "draft3",
    "draft6",
    "dtail1",
}
GROUP = DECODE_GROUP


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
)


def _decode(max_bs, page, draft):
    return dict(
        disaggregation_mode="decode",
        tp_size=8,
        ep_size=8,
        nnodes=2,
        page_size=page,
        speculative_draft_attention_backend=draft,
        max_running_requests=max_bs,
        cuda_graph_config=_graphs(max_bs),
    )


def _prefill(page, draft):
    return dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        page_size=page,
        speculative_draft_attention_backend=draft,
        enable_layernorm_sp=True,
        enable_megamoe_for_layernorm_sp=True,
        enable_hierarchical_cache=True,
        cuda_graph_config=_graphs(64, disabled=True),
    )


# The served points of the dev recipes (dev_recipes_20261210); sparse verify: TP8 c4 sets it, TP4 c64 gets it from
# SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION
POINTS = {
    "1p2d_decode": (_decode(4, 128, "fa4"), False),
    "2p3d_decode": (_decode(24, 64, "trtllm_mha"), False),
    "3p3d_decode": (_decode(32, 64, "trtllm_mha"), False),
    "5p3d_decode": (_decode(64, 64, "trtllm_mha"), False),
    "1p2d_prefill": (_prefill(128, "fa4"), False),
    "2p3d_prefill": (_prefill(64, "trtllm_mha"), False),
    "tp4_c64": (
        dict(
            tp_size=4,
            ep_size=4,
            page_size=128,
            enable_layernorm_sp=True,
            enable_megamoe_for_layernorm_sp=True,
            cuda_graph_config=_graphs(34),
        ),
        True,
    ),
    "tp8_c4": (
        dict(
            tp_size=8,
            ep_size=8,
            nnodes=2,
            page_size=128,
            speculative_draft_attention_backend="fa4",
            cuda_graph_config=_graphs(1),
        ),
        True,
    ),
    "tp16_c4": (
        dict(
            tp_size=16,
            ep_size=16,
            nnodes=4,
            page_size=128,
            speculative_draft_attention_backend="fa4",
            cuda_graph_config=_graphs(1),
        ),
        False,
    ),
}


def _facts(point, **args):
    kw, sparse = POINTS[point]
    return plan.setup_facts(
        resolving_view(ServerArgs(**{**COMMON, **kw, **args})),
        False,
        False,
        sparse,
    )


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for module in rules.MODULES.values():
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "HOOK_REFUSAL", "")
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    msfp.facts.cache_clear()
    gate.reset()
    yield
    gate.reset()


MOONCAKE = {
    "rwp",
    "skew2",
    "m9",
    "fxt1",
    "pt19",
    "hop3s1",
    "hop2aro",
    "dtail1",
}


@pytest.mark.parametrize(
    "point, on",
    [
        # verify_mk's stacks hold RWP's windows (skew2 yields); 2-4 requests: dmoe6 / mka / mkb / m11 / dswa / draft3 /
        # draft6; no wide-step slot (fxt1 / hop3s1 / hop2aro)
        (
            "1p2d_decode",
            {
                "rwp",
                "m9",
                "dmoe6",
                "mka",
                "dmoe8",
                "mkb",
                "m11",
                "dswa",
                "draft3",
                "draft6",
                "dtail1",
            },
        ),
        # pages of 64: no verify_mk, skew2 lays out the windows; wide steps
        ("2p3d_decode", MOONCAKE),
        ("3p3d_decode", MOONCAKE),
        ("5p3d_decode", MOONCAKE),
        ("1p2d_prefill", set()),
        ("2p3d_prefill", set()),
        # an aggregated server: one-request steps (TP8 / TP16) or TP4, SGLang's sparse verify tail
        ("tp4_c64", set()),
        ("tp8_c4", set()),
        ("tp16_c4", set()),
    ],
)
def test_each_point_runs_the_pd_slots_built_for_it(point, on):
    slots, off = runtime._decide(_facts(point))
    assert slots & GROUP == on, {s: off.get(s) for s in GROUP}


@pytest.mark.parametrize(
    "point, fawx",
    [
        ("1p2d_decode", True),
        ("2p3d_decode", True),
        ("5p3d_decode", True),
        ("tp4_c64", False),
        ("tp8_c4", False),
        ("tp16_c4", False),
        ("1p2d_prefill", False),
    ],
)
def test_full_attn_wide_and_its_fawxm_variant(point, fawx):
    """fawxm (2 KV heads per rank) from 2 requests on the PD decode servers; the component kernel at TP4 c64 (4 KV
    heads, 34 requests); off on the one-request servers and the prefill servers."""
    f = _facts(point)
    slots, _ = runtime._decide(f)
    assert ("full_attn_wide" in slots and rules.fawx_serves(f)) is fawx
    if point == "tp4_c64":
        assert "full_attn_wide" in slots and not rules.fawx_serves(f)


def test_the_group_is_shipped_with_hook_modules_and_numerics():
    assert GROUP <= set(runtime.SHIPPED_SLOTS) and GROUP <= set(rules.MODULES)
    assert GROUP - {"rwp"} <= msfp.SLOT_PLUGINS
    bitwise = {"pt19", "mkb", "hop3s1", "draft6", "dtail1"}
    assert not bitwise & runtime.NUMERICS_CHANGE_SLOTS
    assert GROUP - bitwise <= runtime.NUMERICS_CHANGE_SLOTS


def test_needs_turn_a_slot_off_with_what_it_needs():
    f = _facts("1p2d_decode")
    slots, off = runtime._decide(f)
    assert "skew2" not in slots and "verify_mk runs" in off["skew2"]
    # pt19 needs skew2's placement; fxt1 needs m9 (here off by its rows)
    assert "pt19" not in slots and "needs slot 'skew2'" in off["pt19"]
    # without verify_mk and skew2, RWP has no windows: rwp, dmoe6, mka and dmoe8 go off
    slots, off = runtime._decide(f.__class__(**{**_struct(f), "page_size": 64}))
    assert "verify_mk" not in slots
    assert "skew2" in slots and "rwp" in slots  # page 64: skew2 lays out the windows
    g = f.__class__(**{**_struct(f), "per_token_activation": True})
    slots, off = runtime._decide(g)
    assert not slots & {"rwp", "skew2", "dmoe6", "mka", "dmoe8", "pt19"}
    assert "per-token" in off["rwp"]
    assert "needs slot 'rwp'" in off["dmoe6"] and "needs slot 'dmoe6'" in off["mka"]


def _struct(f):
    return {k: getattr(f, k) for k in f.__struct_fields__}


def test_a_listed_slot_without_one_it_needs_is_refused(monkeypatch):
    monkeypatch.setenv(runtime.SLOTS_ENV, "rwp,dmoe6,mka")
    assert any("needs one of the slots" in r for r in runtime.slot_reasons())
    monkeypatch.setenv(runtime.SLOTS_ENV, "mka")
    assert any("'mka' needs slot 'dmoe6'" in r for r in runtime.slot_reasons())


def test_the_pd_rules_say_why():
    assert "TP4" in rules.RULES["rwp"].setup(_facts("tp4_c64"))
    assert "from 16" in rules.RULES["rwp"].setup(_facts("tp8_c4"))
    assert "up to 192 rows" in rules.RULES["dmoe6"].setup(_facts("2p3d_decode"))
    assert "from 96" in rules.RULES["hop3s1"].setup(_facts("1p2d_decode"))
    assert "SPARSE_VERIFY" in rules.RULES["dtail1"].setup(_facts("tp8_c4"))
    assert "TP16" in rules.RULES["dtail1"].setup(_facts("tp16_c4"))
    # TP2: the vocab-parallel tail fits, SGLang's push all-gather it gathers through is not built for 2 ranks
    assert "push all-gather" in rules.RULES["dtail1"].setup(
        _facts("1p2d_decode", tp_size=2, ep_size=2, nnodes=1)
    )
    for point in ("1p2d_prefill", "2p3d_prefill"):
        assert _facts(point).megamoe


# ---- the values the slot plugins take under the flag ----


def _flag_on(monkeypatch, point, slots):
    monkeypatch.setattr(msfp, "facts", lambda: _facts(point))
    gate.activate(slots)


@pytest.mark.parametrize("point", ["1p2d_decode", "2p3d_decode", "5p3d_decode"])
def test_the_plugins_take_their_flag_values(monkeypatch, point):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.draft6.draft6_plugin import hooks as d6
    from sgl_nvidia_mega.muse_spark.sm103.msfp.dtail1 import dtail1_plugin as dt1
    from sgl_nvidia_mega.muse_spark.sm103.msfp.m9 import m9_plugin as m9

    slots, _ = runtime._decide(_facts(point))
    _flag_on(monkeypatch, point, slots)
    for key in ("max_rows_l",):
        monkeypatch.delitem(dt1._st, key, raising=False)
    monkeypatch.delitem(dt1._D7, "ap3", raising=False)
    rows = _facts(point).max_verify_rows
    assert m9.RK_MAX == m9.RSIDE_MAX == 512
    one_p = point == "1p2d_decode"
    # RK-PUB's reader is dmoe6; a2-P where RWP runs without skew2's fold
    assert m9._rk_pub() is one_p and m9._a2() is one_p
    assert d6.VERSION == "d6e1" and d6.FAN_MAX == 64
    assert dt1._max_rows_l() == min(512, rows)
    assert dt1._ap3() is (rows > 32)


@pytest.mark.parametrize(
    "point, mode",
    [("1p2d_decode", ("auto", "")), ("2p3d_decode", ("auto3", "2:v3r1,3:v3r1m3"))],
)
def test_the_fawx_merge_follows_dswa(monkeypatch, point, mode):
    """The per-count merge v3 map (MERGE3) runs on the ungated calls of servers without dswa (the Mooncake decode
    points); dswa's gated calls keep the auto merge (the 1P2D decode)."""
    import importlib.util
    import sys

    path = importlib.util.find_spec(
        "sgl_nvidia_mega.muse_spark.sm103.msfp"
    ).submodule_search_locations[0]
    spec = importlib.util.spec_from_file_location(
        "attn1_fawx_test", f"{path}/fawxm/fawx.py"
    )
    fawx = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "attn1_fawx_test", fawx)
    spec.loader.exec_module(fawx)
    slots, _ = runtime._decide(_facts(point))
    _flag_on(monkeypatch, point, slots)
    assert fawx._merge_setting() == mode
    if mode[0] == "auto3":
        assert fawx._merge_for(2) == fawx._v3_code("v3r1")
        assert fawx._merge_for(3) == fawx._v3_code("v3r1m3")
        assert fawx._merge_for(4) == 2 and fawx._merge_for(8) == 0
    else:
        assert fawx._merge_for(2) == fawx._merge_for(3) == 2


# ---- the per-instance overrides ----


class _Thing:
    def forward(self, x):
        return ("stock", x)


def test_instance_overrides_chain_and_pop(monkeypatch):
    monkeypatch.setattr(instance_hooks, "_registered", True)
    monkeypatch.setattr(
        instance_hooks, "_TABLE", {t: {} for t in instance_hooks.TARGETS}
    )
    target = instance_hooks.ROW_LINEAR_FORWARD
    around = instance_hooks._around_for(target)
    a, b = _Thing(), _Thing()

    def outer(nxt, x):
        return ("outer", nxt(x + 1))

    def inner(nxt, x):
        return ("inner", nxt(x * 10))

    instance_hooks.push(target, a, inner)
    instance_hooks.push(target, a, outer)
    assert around(_Thing.forward, a, 1) == ("outer", ("inner", ("stock", 20)))
    assert around(_Thing.forward, b, 1) == (
        "stock",
        1,
    )  # another instance: the class's method
    instance_hooks.pop(target, a, outer)
    assert instance_hooks.overrides(target, a) == (inner,)
    instance_hooks.pop(target, a, inner)
    assert around(_Thing.forward, a, 1) == ("stock", 1)
    assert not instance_hooks._TABLE[target]


def test_a_push_without_the_hooks_raises(monkeypatch):
    monkeypatch.setattr(instance_hooks, "_registered", False)
    with pytest.raises(RuntimeError, match="no hook on"):
        instance_hooks.push(
            instance_hooks.ROW_LINEAR_FORWARD, object(), lambda nxt: None
        )


def test_the_instance_hooks_register_once_after_the_components(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = []
    monkeypatch.setattr(instance_hooks, "_registered", False)
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **kw: seen.append(target),
    )
    instance_hooks.register()
    instance_hooks.register()
    assert seen == list(instance_hooks.TARGETS)


def test_the_flag_registers_the_hooks_in_their_wrapping_order(monkeypatch):
    # ORDER IS LOAD-BEARING: input_norm's hook on MuseSpark1xModel.forward is the innermost, inside the msfp plugins'
    # (m9, mkb, skew2); the other components' hooks wrap the msfp plugins' on a shared target, in COMPONENTS order; the
    # msfp instance overrides wrap every hook on their methods. The spec registers them with the flag.
    from sgl_nvidia_mega.muse_spark import components
    from sgl_nvidia_mega.muse_spark.components import bed
    from sgl_nvidia_mega.muse_spark.spec import SPEC

    calls = []
    monkeypatch.setattr(components, "_registered", None)
    monkeypatch.setitem(components._state, "engaged", None)
    monkeypatch.setattr(components, "_engage_warp_redux_volatile", lambda: False)
    monkeypatch.setattr(components, "_set_refusal", lambda key: None)
    monkeypatch.setattr(
        components, "_register_component", lambda name, off: calls.append(name)
    )
    monkeypatch.setattr(msfp, "register_all", lambda: calls.append("msfp") or {})
    monkeypatch.setattr(msfp, "_arch_ok", True)
    monkeypatch.setattr(instance_hooks, "register", lambda: calls.append("instances"))
    monkeypatch.setattr(bed, "report", lambda *a, **k: None)
    SPEC.register_hooks()
    rest = [name for name in components.COMPONENTS if name != "input_norm"]
    assert calls == ["input_norm", "msfp", *rest, "instances"]
