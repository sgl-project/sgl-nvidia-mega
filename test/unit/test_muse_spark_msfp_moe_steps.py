# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MoE-side GB300 plugins (dmoe6, m9, pt19, mka, mkb) on SGLang's named Muse Spark steps: what each hook passes
through, what it replaces, and the SGLang entry points (and their arguments) it calls instead of a copy of SGLang code.
CPU only: the kernels are faked; the order of the step calls follows MuseSpark1xDecoderLayer.forward."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.muse_spark.sm103.msfp.dmoe6 import dmoe6_plugin as dmoe6
from sgl_nvidia_mega.muse_spark.sm103.msfp.dmoe6.dmoe6_pe import fp4_gate
from sgl_nvidia_mega.muse_spark.sm103.msfp.m9 import m9_plugin as m9
from sgl_nvidia_mega.muse_spark.sm103.msfp.m9.m9_plugin import pub, rk_tc
from sgl_nvidia_mega.muse_spark.sm103.msfp.mka import mka_plugin as mka
from sgl_nvidia_mega.muse_spark.sm103.msfp.mkb import mkb_plugin as mkb
from sgl_nvidia_mega.muse_spark.sm103.msfp.pt19 import pt19_plugin as pt19

NORM_QUANT = "sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant"
SPLITK = "sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue"


# ---- dmoe6 ----


def test_fp4_gate_calls_the_sglang_early_quant(monkeypatch):
    calls = []
    mod = importlib.import_module(NORM_QUANT)
    monkeypatch.setattr(
        mod,
        "fused_norm_fp4_quant_static_early",
        lambda *a, **k: calls.append((a, k)) or ("fp4", "sf"),
        raising=False,
    )
    x, w, gs = torch.zeros(16, 4096), torch.zeros(4096), torch.ones(1)
    assert fp4_gate.quant(x, w, 1e-6, gs) == ("fp4", "sf")
    assert calls[-1] == ((x, w, 1e-6, gs), {})
    ctl, err = torch.zeros(144, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
    fp4_gate.quant(x, w, 1e-6, gs, gate=ctl, mode=2, err=err)
    a, k = calls[-1]
    assert a == (x, w, 1e-6, gs)
    # mode 2 without an epoch: the ctl row doubles as the epoch argument
    assert k["gate_mode"] == 2 and k["gate"] is ctl and k["gate_epoch"] is ctl
    assert k["gate_err"] is err
    tags, ep = torch.zeros(128, dtype=torch.int64), torch.zeros(1, dtype=torch.int32)
    fp4_gate.quant(x, w, 1e-6, gs, gate=tags, epoch=ep, mode=1, err=err)
    k = calls[-1][1]
    assert k["gate_mode"] == 1 and k["gate"] is tags and k["gate_epoch"] is ep


class _CudaLike(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def test_dmoe6_reads_the_split2_decision_without_the_fallback_cast(monkeypatch):
    import sglang.srt.runtime_context as rc
    import sglang.srt.state_capturer.routed_experts as cap

    state = SimpleNamespace(installed=True, on=True)
    monkeypatch.setattr(dmoe6, "_rwp", lambda: SimpleNamespace(STATE=state))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rc, "get_forward", lambda: SimpleNamespace(sp_active=False))
    monkeypatch.setattr(cap, "get_global_experts_capturer", lambda: None)
    monkeypatch.setattr(dmoe6._S, "logged", set())
    seen = []

    def router_input(hidden_states, router_input):
        seen.append((hidden_states, router_input))
        return True, router_input

    moe = SimpleNamespace(
        nvfp4_checkpoint=True,
        experts=SimpleNamespace(use_marlin=False),
        router_input=router_input,
    )
    hs = torch.zeros(16, 8, dtype=torch.bfloat16).as_subclass(_CudaLike)
    assert dmoe6._eligible(moe, hs, None, {}) is None
    assert seen == [(hs, hs)]
    assert ("refuse", "split2 bf16 router", 16) in dmoe6._S.logged


def test_dmoe6_reads_the_routing_ops_own_fields(monkeypatch):
    """RWP hooks the routing class, so ``_routing_op()`` is the fused op itself. Its class attribute ``op`` is the
    op-name string (BaseFusedOp), so the routing fields must be read off the op, never off ``op.op``."""
    import sglang.srt.runtime_context as rc
    import sglang.srt.state_capturer.routed_experts as cap
    from sglang.kernels.ops.moe.muse_spark_routing import FusedMuseSparkRouting

    assert isinstance(FusedMuseSparkRouting.op, str)
    state = SimpleNamespace(installed=True, on=True)
    monkeypatch.setattr(dmoe6, "_rwp", lambda: SimpleNamespace(STATE=state))
    monkeypatch.setattr(dmoe6, "_win", lambda ex: "win")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(rc, "get_forward", lambda: SimpleNamespace(sp_active=False))
    monkeypatch.setattr(cap, "get_global_experts_capturer", lambda: None)
    monkeypatch.setattr(dmoe6._S, "logged", set())

    class Routing:  # the fused op's class attribute and fields (sglang muse_spark_routing.FusedMuseSparkRouting)
        op = FusedMuseSparkRouting.op
        route_scale = 1.0
        router_output_multiplier = 0.5
        router_score_division_eps = 1e-15
        local_expert_mapping = None
        sol_topk_out = None
        num_valid_tokens = None
        expert_bias = torch.zeros(dmoe6.EXPERTS, dtype=torch.float32)

    routing = Routing()
    moe = SimpleNamespace(
        nvfp4_checkpoint=True,
        experts=SimpleNamespace(use_marlin=False, top_k=dmoe6.TOP_K),
        top_k=dmoe6.TOP_K,
        router_input=lambda hidden_states, router_input: (False, router_input),
        pre_expert_norm=object(),
        _routing_op=lambda: routing,
    )
    hs = torch.zeros(16, 8, dtype=torch.bfloat16).as_subclass(_CudaLike)
    assert dmoe6._eligible(moe, hs, None, {}) == (16, "win", routing, state)
    assert dmoe6._route_params(routing) == {"scale": 1.0, "logit_scale": 0.5}
    assert not any(k[0] == "routing" for k in dmoe6._S.logged)


def test_dmoe6_registers_on_the_experts_stage_only(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = []
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **k: seen.append(target),
    )
    monkeypatch.setattr(dmoe6, "HOOK_REFUSAL", dmoe6.HOOK_REFUSAL)
    dmoe6.register()
    assert seen == ["sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts"]


# ---- m9 ----


def test_rk_tc_calls_the_sglang_tf32_splitk(monkeypatch):
    from sglang.kernels.ops.gemm.dense_bf16_gemm_sm100_splitk_epilogue import (
        SplitKTactic,
    )

    calls = []
    mod = importlib.import_module(SPLITK)
    monkeypatch.setattr(
        mod,
        "run_splitk_dense_tf32",
        lambda a, b, out, **k: calls.append((a, b, out, k)) or out,
        raising=False,
    )
    x, w = torch.zeros(8, rk_tc.K_ALL), torch.zeros(rk_tc.E_ALL, rk_tc.K_ALL)
    out = rk_tc.router_logits(x, w)
    a, b, o, k = calls[-1]
    assert a is x and b.shape == (rk_tc.K_ALL, rk_tc.E_ALL) and o is out
    assert o.shape == (8, rk_tc.E_ALL) and o.dtype == torch.float32
    assert k == dict(
        pdl=True,
        tactic=SplitKTactic(64, 8, 16, 4),
        max_m=rk_tc.MAX_T,
        ready_words=None,
    )
    ctl = torch.zeros(144, dtype=torch.int32)
    rk_tc.router_logits(torch.zeros(200, rk_tc.K_ALL), w, ctl=ctl)
    k = calls[-1][3]
    assert k["ready_words"] is ctl and k["tactic"] == SplitKTactic(64, 32, 4, 4)


def test_m9_router_publishes_on_the_routers_layer_idx(monkeypatch):
    monkeypatch.setattr(m9, "_on", lambda: True)
    monkeypatch.setattr(m9, "_rk_pub", lambda: True)
    monkeypatch.setattr(rk_tc, "covered", lambda x, w: True)
    monkeypatch.setattr(rk_tc, "tactic_for", lambda t, pub=False: "tac")
    monkeypatch.setattr(pub, "row", lambda layer, device: ("row", layer))
    monkeypatch.setattr(pub, "LAST", {})
    calls = []
    monkeypatch.setattr(
        rk_tc, "router_logits", lambda x, w, ctl=None: calls.append(ctl) or "logits"
    )
    router = SimpleNamespace(weight=torch.zeros(256, 8), layer_idx=7)
    x = torch.zeros(16, 8)
    assert m9._router_forward_around(None, router, x) == "logits"
    assert calls == [("row", 7)] and pub.LAST == {7: 16}
    router.layer_idx = None
    m9._router_forward_around(None, router, x)
    assert calls[-1] is None


def test_m9_routing_populates_only_for_the_moe_in_flight(monkeypatch):
    import flashinfer.fused_moe.core as core

    populated = []
    monkeypatch.setattr(
        core,
        "populate_trtllm_moe_routing_metadata_",
        lambda md, packed: populated.append((md, packed)),
    )
    monkeypatch.setattr(m9, "_on", lambda: True)
    monkeypatch.setattr(m9, "_rside_on", lambda: True)
    monkeypatch.setattr(m9, "_rwp_live", lambda: False)
    monkeypatch.setattr(m9, "_S", m9._State())
    moe, other = object(), object()
    packed = torch.zeros(16, 8, dtype=torch.int32)
    res = ("logits", "scores", "ids", packed)
    m9._S.meta[(id(moe), 16, False)] = "md"

    def route(self, *a, **k):
        return res

    # the routing of the MoE whose forward is running: populate its slot, then the expert call takes it
    def forward(self):
        return m9._route_around(route, self, "hs", None, use_split2=False)

    assert m9._moe_forward_around(
        lambda self: (forward(self), m9._S.pending)[1], moe
    ) == (
        packed,
        "md",
    )
    assert populated == [("md", packed)]
    assert m9._S.layer is None and m9._S.pending is None
    # a routing outside that MoE's forward: nothing
    m9._S.layer = other
    assert m9._route_around(route, moe, "hs", None, use_split2=False) is res
    assert len(populated) == 1


def test_m9_meta_allocator(monkeypatch):
    monkeypatch.setattr(m9, "_S", m9._State())
    assert m9.meta_allocator() is m9._alloc_meta

    def pinned(layer, kw, topk, rw):
        pass

    m9.set_meta_allocator(pinned)
    assert m9.meta_allocator() is pinned


def test_m9_hook_targets(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = []
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **k: seen.append(target),
    )
    monkeypatch.setattr(m9, "_S", m9._State())
    monkeypatch.setattr(m9, "HOOK_REFUSAL", m9.HOOK_REFUSAL)
    m9.register()
    prefix = "sglang.srt.models.muse_spark."
    assert [t for t in seen if t.startswith(prefix)] == [
        prefix + "MuseSpark1xRouter.forward",
        prefix + "MuseSpark1xMoE.forward",
        prefix + "MuseSpark1xMoE.route",
        prefix + "MuseSpark1xMoE.__init__",
        prefix + "MuseSpark1xModel.forward",
    ]
    assert not [t for t in seen if "_forward_experts" in t or "forward_jit" in t]


# ---- pt19 ----


def _fp4_experts(w, s):
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from torch import nn

    ex = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    nn.Module.__init__(ex)
    ex.gate_up_proj, ex.gate_up_proj_weight_scale = w, s
    return ex


def test_pt19_reads_the_layers_fp4_experts():
    w, s = torch.zeros(64, 16, 8, dtype=torch.uint8), torch.zeros(64, 16, 2)
    got = pt19._weights(SimpleNamespace(experts=_fp4_experts(w, s)))
    assert got == (w, s, "MuseSpark1xFp4Experts")
    assert pt19._weights(SimpleNamespace(experts=object())) is None
    assert pt19._weights(SimpleNamespace(experts=_fp4_experts(w[:8], s[:8]))) is None


def test_pt19_routing_hook_passes_the_moe_and_its_ids(monkeypatch):
    monkeypatch.setattr(pt19, "_on", lambda: True)
    monkeypatch.setattr(pt19._S, "dead", None)
    seen = []
    monkeypatch.setattr(pt19, "_launch", lambda layer, res: seen.append((layer, res)))
    res = ("logits", "scores", "ids", "packed")
    moe = object()
    assert pt19._route_around(lambda self, *a, **k: res, moe, "hs", None) is res
    assert seen == [(moe, res)]


def test_pt19_refuses_ids_it_cannot_read(monkeypatch):
    monkeypatch.setattr(pt19._S, "logged", set())
    called = []
    monkeypatch.setattr(pt19, "_layer_args", lambda layer: called.append(layer))
    ids = torch.zeros(16, 8, dtype=torch.int64)
    pt19._launch(object(), ("l", "s", ids, None))
    assert not called


# ---- mka ----


class _Layer:
    """MuseSpark1xDecoderLayer.forward's step order, on fake steps."""

    def __init__(self):
        self.layer_idx = 5
        self.operator_dtype = torch.bfloat16
        self.self_attn = SimpleNamespace(name="attn")
        self._fused_attn_boundary = SimpleNamespace(name="attn boundary")
        self._fused_ffn_boundary = SimpleNamespace(name="ffn boundary")
        self.mlp = SimpleNamespace(name="moe")
        self.log = []

    def forward(self, positions, stream, attn_input, forward_batch, rows=None):
        attn = mka._output_projection_around(
            lambda a, x: self.log.append("o_proj") or x + 1,
            self.self_attn,
            attn_input,
        )
        ffn_input, stream, router_input = mka._attn_boundary_around(
            lambda b, st, a, **k: self.log.append("boundary") or (a, st, "ri"),
            self._fused_attn_boundary,
            stream,
            attn,
            branch_dtype=torch.bfloat16,
            router_dtype=torch.float32,
        )
        out = mka._forward_experts_around(
            lambda m, h, r=None, **k: self.log.append("experts") or h,
            self.mlp,
            ffn_input,
            router_input,
            ar_workspace="ws",
        )
        # the FFN boundary is the same fused op class on another instance: never taken over
        stream, _, _ = mka._attn_boundary_around(
            lambda b, st, a, **k: self.log.append("ffn_boundary") or (st, a, None),
            self._fused_ffn_boundary,
            stream,
            out,
            branch_dtype=torch.bfloat16,
        )
        return stream, out


@pytest.fixture
def armed_mka(monkeypatch):
    monkeypatch.setattr(mka, "_S", mka._State())
    monkeypatch.setattr(mka, "_on", lambda: True)
    monkeypatch.setattr(mka, "_active", lambda m, fb: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    mka._S.K = SimpleNamespace(HID=4, KO=3, NR=8)
    mka._S.rank = 0
    mka._S.ms = SimpleNamespace(
        muse_workspace=lambda: SimpleNamespace(rank=0, world_size=8)
    )
    monkeypatch.setattr(mka, "_v1_setup", lambda mlp, m, dev: "setup")
    monkeypatch.setattr(
        mka,
        "_v1_buffers",
        lambda mlp, m, dev, setup: dict(
            flags=3, trig=2, lscale=1.0, rscale=1.0, eps=0.0
        ),
    )
    launched = []
    monkeypatch.setattr(
        mka,
        "_launch",
        lambda st, y, stream, v1: (
            launched.append((y, stream)) or torch.full((y.shape[0], 4), 7.0)
        ),
    )
    fe_calls = []

    def v1_experts(mlp, v1, m):
        def fe(hidden_states, router_input=None, *, ar_workspace=None):
            fe.calls += 1
            fe_calls.append((hidden_states.shape, router_input, ar_workspace))
            return "moe_out"

        fe.calls = 0
        return fe

    monkeypatch.setattr(mka, "_v1_experts", v1_experts)
    layer = _Layer()
    mka._S.layers[id(layer)] = dict(idx=layer.layer_idx)
    return layer, launched, fe_calls


def test_mka_engaged_layer_runs_mk_a_and_sglangs_ffn_boundary(armed_mka):
    layer, launched, fe_calls = armed_mka
    attn_input = torch.zeros(16, 3, dtype=torch.bfloat16)
    stream, out = mka._layer_forward_around(
        _Layer.forward, layer, None, "stream", attn_input, "fb"
    )
    # no o_proj and no stock boundary: MK-A's stream and the PE-R expert stage; SGLang's FFN boundary still runs
    assert layer.log == ["ffn_boundary"]
    assert launched[0][0] is attn_input and launched[0][1] == "stream"
    assert torch.equal(stream, torch.full((16, 4), 7.0))
    assert out == "moe_out" and fe_calls == [((16, 4), None, "ws")]
    assert mka._S.armed is None and mka._S.n_eng == {(5, 16, False): 1}


def test_mka_other_layers_and_steps_pass_through(armed_mka):
    layer, launched, _ = armed_mka
    other = _Layer()
    attn_input = torch.zeros(16, 3, dtype=torch.bfloat16)
    mka._layer_forward_around(_Layer.forward, other, None, "stream", attn_input, "fb")
    assert other.log == ["o_proj", "boundary", "experts", "ffn_boundary"]
    assert not launched
    # an explicit rows argument (the Hopper prefill tail) runs stock
    layer.log.clear()
    mka._layer_forward_around(
        _Layer.forward, layer, None, "stream", attn_input, "fb", rows=torch.zeros(1)
    )
    assert layer.log == ["o_proj", "boundary", "experts", "ffn_boundary"]


def test_mka_refuses_a_layer_whose_attention_skips_output_projection(armed_mka):
    layer, _, _ = armed_mka

    def forward(self, positions, stream, attn_input, forward_batch, rows=None):
        return mka._attn_boundary_around(
            lambda b, st, a, **k: (a, st, None),
            self._fused_attn_boundary,
            stream,
            attn_input,
            branch_dtype=torch.bfloat16,
            router_dtype=None,
        )

    with pytest.raises(RuntimeError, match="o_proj stash saw 0 calls"):
        mka._layer_forward_around(
            forward, layer, None, "stream", torch.zeros(16, 3), "fb"
        )
    assert mka._S.armed is None


def test_mka_refuses_a_layer_whose_moe_skips_the_expert_stage(armed_mka):
    layer, _, _ = armed_mka

    def forward(self, positions, stream, attn_input, forward_batch, rows=None):
        attn = mka._output_projection_around(None, self.self_attn, attn_input)
        return mka._attn_boundary_around(
            None, self._fused_attn_boundary, stream, attn, branch_dtype=torch.bfloat16
        )

    with pytest.raises(RuntimeError, match="_forward_experts 0 times"):
        mka._layer_forward_around(
            forward, layer, None, "stream", torch.zeros(16, 3), "fb"
        )


def test_mka_hook_targets(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = []
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **k: seen.append(target),
    )
    monkeypatch.setattr(mka, "_kmod", lambda: None)
    monkeypatch.setattr(mka, "HOOK_REFUSAL", mka.HOOK_REFUSAL)
    mka.register()
    prefix = "sglang.srt.models.muse_spark."
    assert seen == [
        prefix + "MuseSpark1xDecoderLayer.forward",
        prefix + "MuseSpark1xAttention.output_projection",
        "sglang.kernels.ops.layernorm.muse_spark_norm_residual."
        "FusedPostNormResidualPreNorm.forward",
        prefix + "MuseSpark1xMoE._forward_experts",
    ]


def test_mka_builds_only_where_the_slot_runs(monkeypatch):
    built = []
    monkeypatch.setattr(mka, "_build", lambda model: built.append(model))
    monkeypatch.setattr(mka, "_on", lambda: False)
    mka.build("model")
    assert not built
    monkeypatch.setattr(mka, "_on", lambda: True)
    mka.build("model")
    assert built == ["model"]


# ---- mkb ----


def _mkb_model():
    def layer(i, moe):
        return SimpleNamespace(
            layer_idx=i,
            is_moe_layer=moe,
            mlp=SimpleNamespace(
                layer_idx=i, post_expert_proj=SimpleNamespace(weight=torch.zeros(8, 4))
            ),
            self_attn=SimpleNamespace(
                qkv_proj=SimpleNamespace(weight=torch.zeros(2, 2) + i)
            ),
        )

    layers = [layer(0, False), layer(1, True), layer(2, True)]
    return SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(layers=layers))
    )


def test_mkb_builds_the_next_layers_qkv_tables(monkeypatch):
    import sglang.kernels.ops.speculative.l2_prefetch as l2
    import sglang.srt.runtime_context as rc

    monkeypatch.setattr(mkb, "_S", mkb._State())
    monkeypatch.setattr(mkb, "_on", lambda: True)
    monkeypatch.setattr(
        l2,
        "build_l2_prefetch_table",
        lambda ws, chunk_bytes: ("tab", float(ws[0][0, 0])),
    )
    monkeypatch.setattr(
        rc,
        "get_parallel",
        lambda: SimpleNamespace(
            tp_group=SimpleNamespace(world_size=8, rank_in_group=0)
        ),
    )
    monkeypatch.setattr(torch.cuda, "Stream", lambda: "side")
    mkb.build(_mkb_model())
    # layer 1's table prefetches layer 2's qkv; the last layer has no next layer
    assert mkb._S.tabs == {1: ("tab", 2.0)}
    assert not hasattr(mkb._S, "post_tabs")


def test_mkb_tracks_the_moe_layer_idx(monkeypatch):
    monkeypatch.setattr(mkb, "_S", mkb._State())
    mkb._S.tabs = {3: "tab"}
    moe = SimpleNamespace(layer_idx=3)
    assert mkb._moe_forward_around(lambda self, h: mkb._S.cur, moe, "hs") == 3
    assert mkb._S.cur is None


def test_mkb_hook_targets(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = []
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind=None, **k: seen.append(target),
    )
    monkeypatch.setattr(mkb, "HOOK_REFUSAL", mkb.HOOK_REFUSAL)
    mkb.register()
    assert not [t for t in seen if "post_load_weights" in t]
