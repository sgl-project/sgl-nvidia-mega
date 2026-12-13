# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark spec through SGLang's startup checks on CPU, as the plugin
registers it; its slot framework (admission, refusal reasons, the plan per width,
the step plan the covered forward sets); and the Kimi K3.1 DFlash2 draft spec
declining Muse Spark's DFlash2 draft.

SGLANG_NVIDIA_MEGAKERNEL_SLOTS is the test and bisect switch: set to "" it runs every
step's stock code (the stock-parity diagnostic). A default start (the variable unset)
runs the shipped slots and is refused where none serves, since the flag would change
nothing (test_muse_spark_slots.py covers the shipped slots' rules)."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.kernels.plugin_kernels.nvidia import spec as registry
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia import binding as guards
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    default_cuda_graph_config,
    with_phase,
)
from sglang.srt.server_args import ServerArgs

import sgl_nvidia_mega
from sgl_nvidia_mega import plugin
from sgl_nvidia_mega.muse_spark import ARCHITECTURE, HF_CONFIG, plan, runtime, spec

SLOTS_ENV = runtime.SLOTS_ENV


def _graphs(max_bs=None, disabled=False):
    cfg = default_cuda_graph_config()
    if max_bs is not None:
        cfg = with_phase(cfg, Phase.DECODE, max_bs=max_bs)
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


def _prefill(**kw):
    # PD prefill (TP4): SGLang disables its decode graphs
    return dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        enable_hierarchical_cache=True,
        max_running_requests=256,
        cuda_graph_config=_graphs(64, disabled=True),
        **kw,
    )


def _decode(max_bs, **kw):
    # PD decode (TP8 over two trays)
    return dict(
        disaggregation_mode="decode",
        tp_size=8,
        ep_size=8,
        nnodes=2,
        max_running_requests=max_bs,
        cuda_graph_config=_graphs(max_bs),
        **kw,
    )


# The seven served points of the dev recipes (dev_recipes_20261210), one entry a role
POINTS = {
    "tp4_c64": dict(
        tp_size=4,
        ep_size=4,
        page_size=128,
        speculative_draft_attention_backend="trtllm_mha",
        max_running_requests=34,
        cuda_graph_config=_graphs(34),
        enable_hierarchical_cache=True,
    ),
    "tp8_c4": dict(
        tp_size=8,
        ep_size=8,
        nnodes=2,
        page_size=128,
        attention_backend="trtllm_mha",
        moe_a2a_backend="flashinfer_nvlink_one_sided",
        disable_attn_tp_gather=True,
        speculative_draft_attention_backend="fa4",
        max_running_requests=1,
        cuda_graph_config=_graphs(1),
    ),
    "tp16_c4": dict(
        tp_size=16,
        ep_size=16,
        nnodes=4,
        page_size=128,
        speculative_draft_attention_backend="fa4",
        max_running_requests=1,
        cuda_graph_config=_graphs(1),
    ),
    "1p2d_prefill": _prefill(page_size=128, speculative_draft_attention_backend="fa4"),
    "1p2d_decode": _decode(4, page_size=128, speculative_draft_attention_backend="fa4"),
    "2p3d_prefill": _prefill(
        page_size=64, speculative_draft_attention_backend="trtllm_mha"
    ),
    "2p3d_decode": _decode(
        24, page_size=64, speculative_draft_attention_backend="trtllm_mha"
    ),
    "3p3d_decode": _decode(
        32, page_size=64, speculative_draft_attention_backend="trtllm_mha"
    ),
    "5p3d_decode": _decode(
        64, page_size=64, speculative_draft_attention_backend="trtllm_mha"
    ),
}


@pytest.fixture(autouse=True)
def registered(monkeypatch):
    from sgl_nvidia_mega.muse_spark import gate

    monkeypatch.setattr(registry, "_REGISTRY", {})
    monkeypatch.delenv(SLOTS_ENV, raising=False)
    monkeypatch.delenv("SGLANG_NVIDIA_MEGAKERNEL_PARITY", raising=False)
    plugin.register()
    yield
    gate.reset()


@pytest.fixture
def stock_parity(monkeypatch):
    monkeypatch.setenv(SLOTS_ENV, "")


def _refusal(isa="sm_103", dtype="bfloat16", hf=None, **args) -> str:
    """SGLang's resolution step on these arguments: "" when it accepts them, else
    its error message."""
    hf_config = SimpleNamespace(
        architectures=[ARCHITECTURE], **{**HF_CONFIG, **(hf or {})}
    )
    with (
        patch.object(guards, "plugin_reasons", return_value=[]),
        patch.object(guards, "device_isa", return_value=isa),
        patch.object(guards, "model_config_of") as model_config,
        envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.override(False),
    ):
        model_config.return_value = SimpleNamespace(hf_config=hf_config, dtype=dtype)
        try:
            guards.handle_nvidia_megakernel(ServerArgs(**{**COMMON, **args}))
        except ValueError as e:
            return str(e)
    return ""


def _facts(point="tp4_c64", per_token=False, **args):
    return plan.setup_facts(
        resolving_view(ServerArgs(**{**COMMON, **POINTS[point], **args})), per_token
    )


# ---- admission of the seven points ----


@pytest.mark.parametrize("point", sorted(POINTS))
def test_every_point_is_admitted_with_no_slot(point, stock_parity):
    assert _refusal(**POINTS[point]) == ""


@pytest.mark.parametrize("point", sorted(POINTS))
def test_a_default_start_with_no_slot_is_refused(point, monkeypatch):
    """The flag is never a silent no-op: with no slot shipped every setup is refused."""
    monkeypatch.setattr(runtime, "SHIPPED_SLOTS", ())
    assert "no Muse Spark slot serves this setup" in _refusal(**POINTS[point])


def test_the_spec_accepts_the_features_the_points_use():
    assert {
        registry.Feature.SPECULATIVE_DECODING,
        registry.Feature.EXPERT_PARALLEL,
        registry.Feature.MULTI_NODE_TP,
        registry.Feature.PD_DISAGGREGATION,
        registry.Feature.KV_OFFLOAD,
    } <= spec.SPEC.features
    # no benchmarked subset in the requirements: each slot checks its own
    assert not spec.REQUIREMENTS.tp_sizes
    assert set(spec.REQUIREMENTS.server_args) == {
        "quantization",
        "moe_runner_backend",
        "speculative_algorithm",
        "startup_weight_load_mode",
    }


# ---- refusal reasons ----


@pytest.mark.parametrize(
    "args, reason",
    [
        (dict(quantization="fp8"), "quantization 'fp8' is not one of"),
        (dict(moe_runner_backend="triton"), "moe_runner_backend 'triton'"),
        (dict(speculative_algorithm="EAGLE"), "speculative_algorithm 'EAGLE'"),
        (dict(startup_weight_load_mode="overlap"), "startup_weight_load_mode"),
        (dict(enable_lora=True), "LoRA is in use"),
        (
            dict(cuda_graph_config=_graphs(34, disabled=True)),
            "decode CUDA graphs are disabled",
        ),
    ],
)
def test_each_refusal_is_named(args, reason, stock_parity):
    assert reason in _refusal(**{**POINTS["tp4_c64"], **args})


def test_disabled_decode_graphs_are_refused_on_a_decode_server(stock_parity):
    args = {**POINTS["2p3d_decode"], "cuda_graph_config": _graphs(24, disabled=True)}
    assert "decode CUDA graphs are disabled" in _refusal(**args)


def test_the_parity_hook_admits_eager_covered_steps(stock_parity, monkeypatch):
    # SGLANG_NVIDIA_MEGAKERNEL_PARITY is a test hook (serving never sets it): a parity check sets it to run the covered
    # step eagerly, outside the captured decode graphs, so it can compare that step with SGLang's own.
    args = {**POINTS["2p3d_decode"], "cuda_graph_config": _graphs(24, disabled=True)}
    monkeypatch.delenv("SGLANG_NVIDIA_MEGAKERNEL_PARITY", raising=False)
    assert not spec.eager_steps_allowed()
    assert "decode CUDA graphs are disabled" in _refusal(**args)
    monkeypatch.setenv("SGLANG_NVIDIA_MEGAKERNEL_PARITY", "1")
    assert spec.eager_steps_allowed()
    assert "decode CUDA graphs are disabled" not in _refusal(**args)


def test_another_gpu_dtype_or_model_is_refused(stock_parity):
    assert "supports ['sm_103'], not sm_100" in _refusal(
        isa="sm_100", **POINTS["tp4_c64"]
    )
    assert "dtype 'float16'" in _refusal(dtype="float16", **POINTS["tp4_c64"])
    assert "config.model_type 'other'" in _refusal(
        hf={"model_type": "other"}, **POINTS["tp4_c64"]
    )


def test_an_unknown_slot_is_refused(monkeypatch):
    monkeypatch.setenv(SLOTS_ENV, "verify_mk,nope")
    assert "unknown slot 'nope'" in _refusal(**POINTS["tp8_c4"])


# ---- the slot framework, with a stand-in slot ----


def _only_tp8(facts):
    return "" if facts.tp == 8 else f"built for TP8, not TP{facts.tp}"


@pytest.fixture
def one_slot(monkeypatch):
    """A shipped slot built for TP8 at up to 16 rows, and one that needs it."""
    rules = {
        "fake": plan.SlotRule(setup=_only_tp8, rows=lambda f, rows: rows <= 16),
        "fake_child": plan.SlotRule(setup=_only_tp8, rows=lambda f, rows: True),
    }
    monkeypatch.setattr(runtime, "SHIPPED_SLOTS", ("fake", "fake_child"))
    monkeypatch.setattr(runtime, "SLOT_RULES", rules)
    monkeypatch.setattr(runtime, "SLOT_NEEDS", (("fake_child", "fake"),))


def test_a_default_start_is_admitted_where_a_slot_serves(one_slot):
    assert _refusal(**POINTS["tp8_c4"]) == ""


def test_a_default_start_no_slot_serves_lists_each_reason(one_slot):
    why = _refusal(**POINTS["tp4_c64"])
    assert "no Muse Spark slot serves this setup" in why
    assert "slot 'fake': built for TP8, not TP4" in why
    assert "slot 'fake_child': built for TP8, not TP4" in why


def test_a_listed_slot_must_serve_and_have_what_it_needs(one_slot, monkeypatch):
    monkeypatch.setenv(SLOTS_ENV, "fake")
    assert "slot 'fake' does not serve this setup" in _refusal(**POINTS["tp4_c64"])
    monkeypatch.setenv(SLOTS_ENV, "fake_child")
    assert "slot 'fake_child' needs slot 'fake'" in _refusal(**POINTS["tp8_c4"])
    monkeypatch.setenv(SLOTS_ENV, "")
    assert _refusal(**POINTS["tp4_c64"]) == ""


def test_the_plan_takes_each_width_by_its_rule(one_slot):
    facts = _facts("tp8_c4")
    p = plan.plan(
        (8, 16, 24), facts, frozenset({"fake", "fake_child"}), runtime.SLOT_RULES
    )
    assert p[8].on == p[16].on == {"fake", "fake_child"}
    assert p[24].on == {"fake_child"}
    assert "fake" in p[8] and "fake" not in p[24]
    assert runtime.takes("fake", facts, 16) and not runtime.takes("fake", facts, 24)
    assert not runtime.takes("fake", _facts("tp4_c64"), 8)
    with pytest.raises(ValueError, match="outside the covered widths"):
        plan.plan((plan.MAX_ROWS + 8,), facts, frozenset(), runtime.SLOT_RULES)


# ---- setup facts and widths ----


def test_setup_facts_read_the_resolved_settings():
    f = _facts("2p3d_decode")
    assert (f.role, f.tp, f.ep, f.nnodes, f.page_size) == ("decode", 8, 8, 2, 64)
    assert (f.decode_graph_max_bs, f.max_verify_rows, f.draft_tokens) == (24, 192, 8)
    assert f.runs_target_verify and not f.per_token_activation
    p = _facts("2p3d_prefill")
    assert p.role == "prefill" and not p.runs_target_verify and p.hierarchical_cache
    assert _facts("tp4_c64").role == "null"


def test_widths_are_those_the_decode_graphs_capture():
    widths = tuple(range(8, plan.MAX_ROWS + 1, 8))
    assert runtime.build_widths(widths, _facts("tp8_c4")) == (8,)
    assert runtime.build_widths(widths, _facts("5p3d_decode"))[-1] == 512
    assert runtime.build_widths(widths, _facts("tp4_c64"))[-1] == 34 * 8
    # S2 (b): a prefill server reports the requested widths and plans none
    assert runtime.build_widths(widths, _facts("1p2d_prefill")) == widths


# ---- the built object: plan, step plan, startup lines ----


class _Mode:
    def __init__(self, verify):
        self.verify = verify

    def is_target_verify(self):
        return self.verify


def _batch(verify=True):
    return SimpleNamespace(forward_mode=_Mode(verify))


def _built(point="tp4_c64", slots=frozenset()):
    facts = _facts(point)
    widths = runtime.build_widths(tuple(range(8, plan.MAX_ROWS + 1, 8)), facts)
    return runtime.BuiltMuseSpark(widths=widths, facts=facts, slots=slots)


def test_a_captured_verify_step_of_a_built_width_is_planned():
    built = _built()
    ids = torch.zeros(16, dtype=torch.long)
    with patch.object(spec, "serves_this_step", return_value=True):
        assert built.plan(ids, _batch()).rows == 16
        assert built.plan(ids, _batch(verify=False)) is None
        assert built.plan(torch.zeros(35 * 8), _batch()) is None  # past the graphs
        assert built.plan(ids, _batch(), pp_proxy_tensors=object()) is None
    with patch.object(spec, "serves_this_step", return_value=False):
        assert built.plan(ids, _batch()) is None  # an eager step stays SGLang's


def test_a_prefill_server_plans_no_step():
    built = _built("2p3d_prefill")
    assert built.widths and not built.plan_by_width
    with patch.object(spec, "serves_this_step", return_value=True):
        assert built.plan(torch.zeros(8), _batch()) is None
    assert "PD prefill" in built.summary()


def test_the_covered_forward_sets_the_step_plan_for_its_width():
    built = _built()
    seen = []

    def original(*args, **kwargs):
        seen.append((runtime.STEP_PLAN.get(), args, kwargs))
        return "out"

    assert runtime.STEP_PLAN.get() is None
    step = registry.Step(mode="target_verify", rows=16)
    assert built.forward(step, original, 1, x=2) == "out"
    assert seen == [(plan.Slots(), (1,), {"x": 2})]
    assert runtime.STEP_PLAN.get() is None
    with pytest.raises(RuntimeError):
        built.forward(step, lambda: (_ for _ in ()).throw(RuntimeError()))
    assert runtime.STEP_PLAN.get() is None


def test_the_built_object_offers_no_entry():
    built = _built()
    assert built.widths == tuple(range(8, 34 * 8 + 1, 8))
    assert guards._offered_entries(built) == ()
    assert guards._offered_graph_variants(built) == {}
    assert built.speculative_runtime_hooks is None
    assert built.summary().startswith("no slot")


@pytest.mark.parametrize("rank, lines", [(0, True), (1, False)])
def test_the_build_logs_its_decisions_once_on_rank_0(
    one_slot, monkeypatch, caplog, rank, lines
):
    # PD decode TP8: "fake" takes up to 16 rows, so none of the build's 24-row width
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("2p3d_decode"))
    ctx = SimpleNamespace(widths=(24,))
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=rank),
        ),
        caplog.at_level(logging.INFO, logger=runtime.__name__),
    ):
        built = runtime.build(None, ctx)
    assert built.slots == {"fake_child"}
    text = caplog.text
    assert (
        "slot fake off: it takes none of the target-verify widths [24]" in text
    ) is lines
    assert ("slots on ['fake_child']" in text) is lines


def test_a_build_no_slot_serves_is_refused(one_slot, monkeypatch):
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("tp4_c64"))
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ),
        pytest.raises(ValueError, match="slot 'fake': built for TP8, not TP4"),
    ):
        runtime.build(None, SimpleNamespace(widths=(8, 16, 24)))


def test_the_stock_parity_build_says_so(stock_parity, monkeypatch, caplog):
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("tp8_c4"))
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ),
        caplog.at_level(logging.INFO, logger=runtime.__name__),
    ):
        built = runtime.build(None, SimpleNamespace(widths=(8, 16)))
    assert built.widths == (8,) and built.plan_by_width == {8: plan.Slots()}
    assert "stock-parity diagnostic" in caplog.text


# ---- the Kimi K3.1 DFlash2 draft spec and Muse Spark's DFlash2 draft ----

# Muse Spark's draft (RadixArk/Muse-Spark-Open-DFlash2, config.json): the same HF
# architecture as K3.1's, a GQA stack 8192 wide
MUSE_DRAFT = SimpleNamespace(
    architectures=["DFlash2DraftModel"], model_type="qwen3", hidden_size=8192
)


def _draft_reasons(hf_config):
    from sgl_nvidia_mega.kimi_k31.draft import serving

    with (
        patch.object(guards, "get_parallel", return_value=SimpleNamespace(tp_size=16)),
        patch.object(
            guards,
            "get_exec",
            return_value=SimpleNamespace(
                graph=SimpleNamespace(cuda_graph_config=default_cuda_graph_config())
            ),
        ),
    ):
        return guards._requirement_reasons(spec=serving.SPEC, hf_config=hf_config)


def test_the_k31_draft_spec_declines_muse_sparks_draft():
    """At TP16 with full graphs, the only requirement the Muse draft misses is the
    chain's hidden width: SGLang then keeps the draft's own forward."""
    assert _draft_reasons(MUSE_DRAFT) == ["config.hidden_size 8192 is not 7168"]
    k31 = SimpleNamespace(architectures=["DFlash2DraftModel"], hidden_size=7168)
    assert _draft_reasons(k31) == []


def test_the_k31_draft_width_is_the_chains():
    from sgl_nvidia_mega.kimi_k31.draft import serving

    kernels = Path(sgl_nvidia_mega.__file__).parent / "kimi_k31/sm103/draft/kernels.py"
    hidden = [
        node.value.value
        for node in ast.parse(kernels.read_text()).body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "HIDDEN" for t in node.targets)
    ]
    assert hidden == [serving.HIDDEN]


def test_no_sglang_variable_is_required_yet():
    """No shipped slot needs per-tensor NVFP4 activation scales yet, so the flag
    sets nothing (SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION keeps SGLang's
    Muse Spark default unless the user sets it)."""
    assert spec.REQUIREMENTS.env == {}


# ---- the shipped slots: verify_mk (in the step), draft_candidates and draft_boundary (in the draft) ----

from sgl_nvidia_mega.muse_spark import gate  # noqa: E402
from sgl_nvidia_mega.muse_spark.runtime import slots as rules  # noqa: E402

SHIPPED = {"verify_mk", "draft_candidates", "draft_boundary"}


def _on(point, **args):
    """The shipped slots a default start runs on this point (before the hooks)."""
    facts = _facts(point, **args)
    return SHIPPED - runtime.off_reasons(facts, frozenset(SHIPPED)).keys()


@pytest.mark.parametrize(
    "point, on",
    [
        ("tp8_c4", SHIPPED),
        ("tp16_c4", {"verify_mk", "draft_candidates"}),  # the boundary kernel: 2/4/8
        ("1p2d_decode", SHIPPED),  # design §7 risk 1: verify_mk stays on for now
        # pages of 64; the candidate kernel is taken up to verify steps of 64 rows
        ("2p3d_decode", {"draft_boundary"}),
        ("3p3d_decode", {"draft_boundary"}),
        ("5p3d_decode", {"draft_boundary"}),
        ("tp4_c64", {"draft_boundary"}),  # verify_mk: TEP8/16
        ("1p2d_prefill", set()),
        ("2p3d_prefill", set()),
    ],
)
def test_each_point_runs_the_slots_built_for_it(point, on):
    assert _on(point) == on


@pytest.mark.parametrize("point", sorted(POINTS))
def test_a_default_start_runs_the_shipped_slots(point):
    # a PD prefill server runs the prefill slots (prefill_qkn, ctx_proj_prefill_shard)
    assert _refusal(**POINTS[point]) == ""


@pytest.mark.parametrize("point", ["1p2d_prefill", "2p3d_prefill"])
def test_a_setup_no_shipped_slot_serves_is_refused(point, monkeypatch):
    # with only the verify and draft slots shipped, a PD prefill server runs none of them
    monkeypatch.setattr(
        runtime, "SHIPPED_SLOTS", ("verify_mk", "draft_candidates", "draft_boundary")
    )
    why = _refusal(**POINTS[point])
    assert "no Muse Spark slot serves this setup" in why
    assert "slot 'verify_mk': a PD prefill server runs no target-verify step" in why
    assert "slot 'draft_candidates': a PD prefill server proposes no draft block" in why


@pytest.mark.parametrize(
    "args, reason",
    [
        (dict(page_size=64), "KV cache fp8_e4m3 with pages of 64"),
        (dict(kv_cache_dtype="fp8_e5m2"), "KV cache fp8_e5m2"),
        (dict(speculative_num_draft_tokens=4), "4 draft tokens"),
        (dict(ep_size=1), "TP8 EP1 PP1"),
        (dict(attention_backend="flashinfer"), "attention backend flashinfer"),
    ],
)
def test_verify_mk_says_why_it_is_off(args, reason):
    why = rules.RULES["verify_mk"].setup(_facts("tp8_c4", **args))
    assert reason in why, why


def test_verify_mk_reads_the_kv_layout_and_memory():
    f = _facts("tp8_c4")
    assert rules.RULES["verify_mk"].setup(f) == ""
    for name in ("unified_memory", "hnd_kv_cache"):
        g = plan.SetupFacts(
            **{**{k: getattr(f, k) for k in f.__struct_fields__}, name: True}
        )
        assert rules.RULES["verify_mk"].setup(g)
    assert plan.setup_facts(
        resolving_view(ServerArgs(**{**COMMON, **POINTS["tp8_c4"]})), False, True
    ).hnd_kv_cache


def test_verify_mk_takes_only_the_one_request_width():
    f = _facts("1p2d_decode")
    assert [w for w in range(8, 33, 8) if runtime.takes("verify_mk", f, w)] == [8]
    built = _built_with("1p2d_decode", SHIPPED)
    assert built.plan_by_width[8].on == {"verify_mk"}
    assert all(not built.plan_by_width[w].on for w in (16, 24, 32))
    assert built.step_slots() == {"verify_mk"}
    assert "['verify_mk'] at widths [8]" in built.summary()
    assert "['draft_boundary', 'draft_candidates'] in the draft" in built.summary()


def test_verify_mk_needs_a_captured_one_request_graph():
    """A slot in the step must take a width the decode graphs capture: without the
    one-request graph verify_mk serves nothing, so it is off and says why."""
    args = {
        **POINTS["1p2d_decode"],
        "cuda_graph_config": with_phase(_graphs(4), Phase.DECODE, bs=[2, 4]),
    }
    f = plan.setup_facts(resolving_view(ServerArgs(**{**COMMON, **args})), False)
    assert f.decode_graph_bs == (2, 4) and f.verify_widths == (16, 32)
    assert (
        "takes none of the target-verify widths [16, 32]"
        in runtime.off_reasons(f, frozenset({"verify_mk"}))["verify_mk"]
    )


def test_the_verify_mk_memory_rule_is_one_bound(monkeypatch):
    """Design §7 risk 1: one bound on the decode graphs' batch size, None for now."""
    assert rules.VERIFY_MK_MAX_DECODE_BS is None
    monkeypatch.setattr(rules, "VERIFY_MK_MAX_DECODE_BS", 1)
    assert "expert replicas serve only one-request steps" in rules.RULES[
        "verify_mk"
    ].setup(_facts("1p2d_decode"))
    assert rules.RULES["verify_mk"].setup(_facts("tp8_c4")) == ""


def test_the_draft_slots_follow_the_tp_size():
    for tp, cand, bound in (
        (2, True, True),
        (4, True, True),
        (8, True, True),
        (16, True, False),
    ):
        f = _facts("1p2d_decode", tp_size=tp, ep_size=tp)
        assert (rules.RULES["draft_candidates"].setup(f) == "") is cand
        assert (rules.RULES["draft_boundary"].setup(f) == "") is bound
    assert "TP16" in rules.RULES["draft_boundary"].setup(_facts("tp16_c4"))
    # the candidate kernel is taken up to verify steps of 64 rows (cost rule)
    assert "272 rows" in rules.RULES["draft_candidates"].setup(_facts("tp4_c64"))
    assert "where it pays off" in rules.RULES["draft_candidates"].setup(
        _facts("tp4_c64")
    )


def _built_with(point, slots):
    facts = _facts(point)
    widths = runtime.build_widths(tuple(range(8, plan.MAX_ROWS + 1, 8)), facts)
    return runtime.BuiltMuseSpark(widths=widths, facts=facts, slots=frozenset(slots))


class _Mk:
    def __init__(self, refusal=""):
        self.last_refusal = refusal


def test_a_planned_verify_mk_step_must_run_the_kernel(monkeypatch):

    built = _built_with("tp8_c4", SHIPPED)
    step = registry.Step(mode="target_verify", rows=8)
    with pytest.raises(RuntimeError, match="not installed"):
        built.forward(step, lambda: "out")
    built.verify_mk = _Mk("a binding first seen inside a capture")
    with pytest.raises(RuntimeError, match="would run layers 1-60 stock"):
        built.forward(step, lambda: "out")
    built.verify_mk = mk = _Mk()
    # SGLang's runner module needs a GPU stack to import: its capture flag alone
    import sys
    import types

    runner = types.ModuleType("sglang.srt.model_executor.runner")
    runner.get_is_capture_mode = lambda: True
    monkeypatch.setitem(sys.modules, runner.__name__, runner)
    seen = []
    assert (
        built.forward(step, lambda: seen.append(runtime.STEP_PLAN.get()) or "out")
        == "out"
    )
    assert seen == [plan.Slots(on=frozenset({"verify_mk"}))]
    assert (
        mk.engage.graph_ok
    )  # its replays count as engaged (verify_mk._execute_around)


@pytest.fixture
def hooks_registered(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import draft_boundary, draft_candidates

    monkeypatch.setattr(draft_candidates, "HOOK_REFUSAL", "")
    monkeypatch.setattr(draft_boundary, "HOOK_REFUSAL", "")


def _build(point, monkeypatch, caplog=None):
    import importlib

    from sgl_nvidia_mega.muse_spark.runtime import slots as rules

    # the other setup-wide slots: their hooks did not register (the draft slots' are set by each test)
    for slot, module in rules.MODULES.items():
        if slot not in ("draft_candidates", "draft_boundary"):
            monkeypatch.setattr(
                importlib.import_module(module), "HOOK_REFUSAL", "not in this test"
            )
    # after the imports above (rwp's module lives in the verify_mk package: an earlier test may have dropped that
    # package from sys.modules, and importing rwp then imports it again)
    from sgl_nvidia_mega.muse_spark.sm103 import verify_mk

    installed = []
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts(point))
    monkeypatch.setattr(
        verify_mk, "install_slot", lambda model: installed.append(model) or _Mk()
    )
    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(tp_rank=0),
    ):
        built = runtime.build(
            "model", SimpleNamespace(widths=tuple(range(8, plan.MAX_ROWS + 1, 8)))
        )
    return built, installed


def test_the_build_installs_verify_mk_and_hands_its_slots_to_the_gate(
    hooks_registered, monkeypatch
):
    built, installed = _build("tp16_c4", monkeypatch)
    assert built.slots == {"verify_mk", "draft_candidates"} and installed == ["model"]
    assert gate.flag_build()
    assert gate.on("draft_candidates")
    assert not gate.on("draft_boundary")
    gate.reset()
    built, installed = _build("2p3d_decode", monkeypatch)
    assert built.slots == {"draft_boundary"} and installed == []


def test_a_draft_slot_whose_hook_did_not_register_is_off(monkeypatch, caplog):
    from sgl_nvidia_mega.muse_spark.components import draft_boundary, draft_candidates

    monkeypatch.setattr(draft_candidates, "HOOK_REFUSAL", "")
    monkeypatch.setattr(draft_boundary, "HOOK_REFUSAL", "sha256 of dflash.py moved")
    with caplog.at_level(logging.INFO, logger=runtime.__name__):
        built, _ = _build("tp8_c4", monkeypatch)
    assert built.slots == {"verify_mk", "draft_candidates"}
    assert "slot draft_boundary off: sha256 of dflash.py moved" in caplog.text


def test_the_gate():
    assert not gate.flag_build()
    assert not gate.on("x")
    assert not gate.in_step("x")
    gate.activate({"x"})
    assert gate.on("x") and not gate.on("y")
    assert not gate.in_step("x")  # no step plan set
    token = gate.STEP_PLAN.set(plan.Slots(on=frozenset({"x"})))
    try:
        assert gate.in_step("x") and not gate.in_step("y")
    finally:
        gate.STEP_PLAN.reset(token)


def _hook_of(module, monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind: seen.setdefault(target, hook),
    )
    return seen


@pytest.mark.parametrize("name", ["draft_candidates", "draft_boundary"])
def test_a_draft_hook_registers_without_its_switch_and_passes_through(
    name, monkeypatch
):
    import importlib

    module = importlib.import_module(f"sgl_nvidia_mega.muse_spark.components.{name}")
    seen = _hook_of(module, monkeypatch)
    assert module.register() is False and module.HOOK_REFUSAL == ""
    hook = seen[module.TARGET]
    calls = []
    fused = "merge_and_transform" if name == "draft_candidates" else "draft_forward"
    monkeypatch.setattr(module, fused, lambda original, *a, **k: calls.append("fused"))
    args = ("model", "hidden")
    hook(lambda *a, **k: calls.append("stock"), *args)  # no flag build
    gate.activate({name})
    hook(lambda *a, **k: calls.append("stock"), *args)  # the flag's build runs it
    gate.activate(set())
    hook(lambda *a, **k: calls.append("stock"), *args)  # the flag's build left it off
    assert calls == ["stock", "fused", "stock"]


def test_draft_boundary_hooks_sglangs_named_steps_and_passes_them_through_when_off(
    monkeypatch,
):
    from sgl_nvidia_mega.muse_spark.components import draft_boundary as db

    seen = _hook_of(db, monkeypatch)
    db.register()
    steps = {
        "DFlashDecoderLayer.defer_boundary_reduce",
        "DFlashDecoderLayer.sublayer_boundary",
        "DFlashGroupedConv.prepare",
        "DFlashMLP.gate_up_act",
    }
    assert set(seen) == {db.TARGET} | {db._DM + s for s in steps}
    gate.activate(set())
    for target in seen:
        if target == db.TARGET:
            continue
        got = seen[target](lambda *a, **k: ("stock", a, k), "obj", "x", boundary="b")
        assert got == ("stock", ("obj", "x"), {"boundary": "b"})


def test_draft_boundary_engages_only_the_layers_of_the_forward_it_serves(monkeypatch):
    """The layer hooks act only inside a served DFlashDraftModel.forward and only for that model's layers: a layer of
    another draft model, or any call after the forward returns, keeps SGLang's defer_boundary_reduce."""
    import torch

    from sgl_nvidia_mega.muse_spark.components import draft_boundary as db

    class _Layer:
        def __init__(self):
            self.attention_conv, self.mlp_conv, self.mlp = object(), object(), object()

    mine, foreign = _Layer(), _Layer()
    model = SimpleNamespace(layers=[mine], embed_tokens=None)
    comm = SimpleNamespace(world_size=4)
    monkeypatch.setattr(db, "_model_eligible", lambda m, h: (None, comm))
    monkeypatch.setattr(db, "_gemv_eligible", lambda m, rows: False)
    stock = lambda layer, h: False  # noqa: E731

    def forward(m, input_ids, positions, forward_batch, input_embeds=None):
        return [
            db.defer_boundary_reduce(stock, ly, input_embeds) for ly in (mine, foreign)
        ]

    h = torch.zeros(8, 16)
    assert db.draft_forward(forward, model, None, None, None, input_embeds=h) == [
        True,
        False,
    ]
    assert db.defer_boundary_reduce(stock, mine, h) is False
