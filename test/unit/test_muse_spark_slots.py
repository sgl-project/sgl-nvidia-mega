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

TP16_RECIPE = "draft2,host2,mintail4,mintail3"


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
    # a BF16 GEMM provider (m11, fxt1) is that dispatch's registration (sglang PR <S19a>)
    unquant = importlib.import_module("sglang.srt.layers.quantization.unquant")
    if "register_bf16_gemm_provider" in vars(unquant):
        monkeypatch.setattr(
            unquant,
            "register_bf16_gemm_provider",
            lambda provider: seen.setdefault("bf16_gemm_provider", []).append(provider),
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


class _Proj:
    """A row-parallel projection stand-in (draft2 tracks the ones it deferred by weak reference)."""


def _d2_layer():
    return SimpleNamespace(
        self_attn=SimpleNamespace(o_proj=_Proj()),
        mlp=SimpleNamespace(down_proj=_Proj()),
    )


def test_draft2_runs_d2bnd_only_on_the_boundaries_it_deferred(monkeypatch):
    """d2bnd assumes the 16-rank Lamport exchange its own deferral checked: a boundary whose pending reduce another
    deferral (or none) left, a layout d2bnd does not take, or a call with the slot off runs SGLang's boundary."""
    d2 = importlib.import_module(f"{msfp.__name__}.draft2.draft2_plugin")
    mine, other = _d2_layer(), _d2_layer()
    monkeypatch.setattr(d2, "_layer_why", lambda ly, h: "" if ly is mine else "m")
    monkeypatch.setattr(d2, "_st", {**d2._st, "fb": {}, "logged": set()})
    monkeypatch.setattr(d2, "_DEFERRED", d2.weakref.WeakSet())
    layout = {"why": ""}
    monkeypatch.setattr(
        d2,
        "_boundary",
        lambda *a: (
            (("fused", None), "") if not layout["why"] else (None, layout["why"])
        ),
    )
    stock_defer = lambda ly, h: False  # noqa: E731

    def stock(layer, partial, *, boundary, residual, norm):
        return ("stock", None)

    def at(lin):
        b = SimpleNamespace(pending_reduce=lin, coefficients=None, conv=None)
        return d2._boundary_around(
            stock, None, "p", boundary=b, residual=None, norm=None
        )[0]

    gate.activate({"draft2"})
    assert d2._defer_around(stock_defer, mine, "h") is True
    assert d2._defer_around(stock_defer, other, "h") is False
    assert at(mine.self_attn.o_proj) == "fused"
    assert at(mine.mlp.down_proj) == "fused"
    assert at(other.mlp.down_proj) == "stock"
    assert at(None) == "stock"
    layout["why"] = "coef_layout"
    assert at(mine.mlp.down_proj) == "stock"
    assert d2._st["fb"] == {"layer_m": 1, "coef_layout": 1}
    layout["why"] = ""
    gate.activate(set())
    assert at(mine.mlp.down_proj) == "stock"
    assert d2._defer_around(stock_defer, mine, "h") is False


def test_draft2_topk16_decides_a_width_outside_graph_capture_only(monkeypatch):
    """The topk16 self-check runs eagerly; a capture that meets an undecided width keeps radix_topk and decides
    nothing, so the next eager call still runs the check."""
    d2 = importlib.import_module(f"{msfp.__name__}.draft2.draft2_plugin")
    monkeypatch.setattr(d2, "_st", {**d2._st, "topk_w": {}})
    monkeypatch.setattr(d2, "_capturing", lambda: True)
    assert d2._topk_ready(12628, "cuda:0") is False
    assert d2._st["topk_w"] == {}


def test_mintail3_yields_to_dtail1():
    m3 = importlib.import_module(f"{msfp.__name__}.vtails.mintail3_plugin")
    gate.activate({"mintail3"})
    assert m3._on()
    gate.activate({"mintail3", "dtail1"})
    assert not m3._on()


def test_the_verify_tail_slots_provide_the_tail_only_where_sglang_builds_none(
    hooks, monkeypatch
):
    """mintail3 and dtail1 hand SGLang's worker their verify tail through make_verify_tail: never over SGLang's own
    tail, and only while the slot runs."""
    import types

    from sgl_nvidia_mega.muse_spark.sm103.msfp.vtails.tail import VerifyTail

    # the binding module imports SGLang's sampling stack; the tail only needs the binding object
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.kernel_plugins.nvidia.dflash_binding",
        types.SimpleNamespace(DFlashBinding=lambda worker, names: names),
    )
    m3 = importlib.import_module(f"{msfp.__name__}.vtails.mintail3_plugin")
    dt1 = importlib.import_module(f"{msfp.__name__}.dtail1.dtail1_plugin")
    m3.register()
    dt1.register()
    target = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.make_verify_tail"
    assert hooks[target] == [m3._make_verify_tail_around, dt1._make_verify_tail_around]

    class Worker:
        _selector_sample = None

    native = object()
    for plugin in (m3, dt1):
        assert plugin._make_verify_tail_around(lambda w: None, Worker()) is None
    gate.activate({"mintail3", "dtail1"})
    assert (
        m3._make_verify_tail_around(lambda w: None, Worker()) is None
    )  # mintail3 yields to dtail1
    worker = Worker()
    assert dt1._make_verify_tail_around(lambda w: native, worker) is native
    tail = dt1._make_verify_tail_around(lambda w: None, worker)
    assert isinstance(tail, VerifyTail) and tail.verify_ct == 0
    dt1._st["workers"].pop(id(worker))


def test_the_verify_tail_hands_back_what_its_sparse_probs_do_not_cover(monkeypatch):
    """The sparse target probs skip the dense verify's top-p / min-p renormalisation, so such batches go back to
    SGLang's gather; rows from FlashInfer's FilteredTopK threshold need the large-M merge (dtail1's)."""
    import types

    import sglang.srt.runtime_context as rc
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.vtails.tail import VerifyTail

    group = types.SimpleNamespace(world_size=8, rank_in_group=0)
    monkeypatch.setattr(
        rc, "get_parallel", lambda: types.SimpleNamespace(tp_group=group)
    )
    V, block = (
        202048,
        8,
    )  # Muse Spark's vocab: shards of 25256 inside the 50512-column multi-CTA chunks
    state = {
        "block_size": block,
        "block_verification": False,
        "selector_sample": (torch.zeros(1, block - 1, 16, dtype=torch.int64), None),
        "target_logits_processor": types.SimpleNamespace(vocab_size=V),
    }
    binding = types.SimpleNamespace(pull=state.__getitem__)
    tail = VerifyTail(
        binding,
        name="t",
        slot_on=lambda: True,
        large=False,
        max_rows_large=lambda: 0,
        gather_check=False,
        direct_shard=False,
    )

    def verify(bs, min_p=False):
        facts = types.SimpleNamespace(
            all_greedy=False,
            edits_logits=False,
            need_top_k=True,
            need_top_p=False,
            need_min_p=min_p,
        )
        info = types.SimpleNamespace(
            facts=facts,
            sampling_mask_batch_indices=None,
            sampling_seeds=None,
        )
        batch = types.SimpleNamespace(
            sampling_info=info,
            has_grammar=False,
            return_logprob=False,
            reqs=[None] * bs,
        )
        return types.SimpleNamespace(batch=batch)

    def draft(max_top_k=64, utk=None):
        return types.SimpleNamespace(max_top_k=max_top_k, uniform_top_k_value=utk)

    assert tail._unserved(verify(1), draft(), V // 8) == "no_prewarm"
    tail._bufs[False] = types.SimpleNamespace(S=V // 8, max_rows=48)
    assert tail._unserved(verify(1), draft(), V // 8) is None
    assert tail._unserved(verify(1, min_p=True), draft(), V // 8) == "topk_topp_minp"
    assert tail._unserved(verify(1), draft(32), V // 8) == "max_top_k"
    assert tail._unserved(verify(1), draft(utk=64.0), V // 8) == "utk"
    assert (
        tail._unserved(verify(7), draft(), V // 8) == "large_rows"
    )  # 56 rows >= FilteredTopK's 49


def test_the_verify_tail_hands_the_simulated_acceptance_its_merged_argmax():
    """Under SGLANG_SIMULATE_ACC_LEN (real-draft-token) the worker reads target_argmax after the accept: the fused
    tail's merge output for this round's rows (no second argmax over the shard), None on a late fallback."""
    import types

    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.vtails.tail import (
        KSEL,
        VerifyTail,
        _Late,
        _Round,
    )

    tail = VerifyTail(
        types.SimpleNamespace(pull=None),
        name="t",
        slot_on=lambda: True,
        large=True,
        max_rows_large=lambda: 0,
        gather_check=False,
        direct_shard=False,
    )
    outs = {}

    def bufs(large):
        def get(M, ksel):
            return outs.setdefault((large, M, ksel), (None, None, torch.zeros(M)))

        return types.SimpleNamespace(outs=get)

    tail._bufs = {False: bufs(False), True: bufs(True)}
    shard = torch.zeros(16, 4)
    assert tail.target_argmax(shard) is None  # no round
    for large in (False, True):
        tail._round = _Round(draft_input=None, large=large, rows=16, utk=None)
        assert tail.target_argmax(shard) is outs[(large, 16, KSEL)][2]
        assert tail.target_argmax(_Late(full=shard)) is None


def test_selector_proj_overlap_registers_and_follows_the_slot(hooks, monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103 import selector_proj_overlap as spo

    assert spo.register() is False and spo.HOOK_REFUSAL == ""
    assert set(hooks) >= {spo.T_EARLY, spo.T_LATTICE}
    assert not spo._on()
    gate.activate({"selector_proj_overlap"})
    assert spo._on()


def test_the_module_is_importable_without_cuda():
    assert "sgl_nvidia_mega.muse_spark.runtime.slots" in sys.modules
