# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The TP4 / TP8 group of Muse Spark slots, on CPU: each rule on the served points, full_attn_wide running beside
verify_mk and as the fawx overlay at 2 KV heads per rank, the settings each slot runs with under the flag (and the old switches without it), and hooks that register
without their switches and pass through until the slot runs."""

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

GROUP = {
    "input_norm",
    "prefill_qkn",
    "ctx_proj_prefill_shard",
    "ctx_proj_overlap",
    "full_attn_wide",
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
    "tp4_c64": dict(
        tp_size=4, ep_size=4, enable_layernorm_sp=True, cuda_graph_config=_graphs(34)
    ),
    "tp8_c4": dict(
        tp_size=8,
        ep_size=8,
        nnodes=2,
        enable_layernorm_sp=True,
        cuda_graph_config=_graphs(1),
    ),
    "tp16_c4": dict(tp_size=16, ep_size=16, nnodes=4, cuda_graph_config=_graphs(1)),
    "pd_prefill": dict(
        disaggregation_mode="prefill",
        tp_size=4,
        ep_size=4,
        enable_layernorm_sp=True,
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
    for module in rules.MODULES.values():
        mod = importlib.import_module(module)
        monkeypatch.setattr(mod, "HOOK_REFUSAL", mod.HOOK_REFUSAL)
    monkeypatch.delenv(runtime.SLOTS_ENV, raising=False)
    gate.reset()
    yield
    gate.reset()


# ---- the rules ----


@pytest.mark.parametrize(
    "point, on",
    [
        ("tp4_c64", GROUP),
        # one-request verify steps never reach full_attn_wide's break-even
        ("tp8_c4", GROUP - {"full_attn_wide"}),
        # no --enable-layernorm-sp: no sequence-parallel exit to shard
        ("tp16_c4", GROUP - {"full_attn_wide", "ctx_proj_prefill_shard"}),
        # a PD prefill server runs no decode or verify forward
        ("pd_prefill", {"prefill_qkn", "ctx_proj_prefill_shard"}),
        # a PD decode server runs no prefill pass (full_attn_wide runs as the fawxm overlay from 2 requests)
        (
            "pd_decode",
            {"input_norm", "ctx_proj_overlap", "full_attn_wide"},
        ),
    ],
)
def test_each_point_runs_the_group_slots_built_for_it(point, on):
    facts = _facts(point)
    assert GROUP - runtime.off_reasons(facts, frozenset(GROUP)).keys() == on


def test_the_group_is_shipped_with_its_hook_modules():
    assert GROUP <= set(runtime.SHIPPED_SLOTS)
    assert GROUP <= set(rules.MODULES)
    assert "full_attn_wide" in runtime.NUMERICS_CHANGE_SLOTS
    assert not (GROUP - {"full_attn_wide"}) & runtime.NUMERICS_CHANGE_SLOTS


def test_the_facts_carry_layernorm_sp():
    assert _facts("tp4_c64").layernorm_sp and not _facts("tp16_c4").layernorm_sp
    assert _facts("pd_prefill").runs_prefill and not _facts("pd_decode").runs_prefill


def test_full_attn_wide_starts_at_the_kernels_break_even():
    from sgl_nvidia_mega.muse_spark.components.ops import full_attn_wide as op

    assert rules.FULL_ATTN_WIDE_MIN_REQS == min(op.BREAK_EVEN_REQUESTS.values())
    rule = rules.RULES["full_attn_wide"].setup
    assert rule(_facts("tp4_c64", cuda_graph_config=_graphs(9))) == ""
    assert "pays off from 9 requests" in rule(
        _facts("tp4_c64", cuda_graph_config=_graphs(8))
    )
    assert "attention backend" in rule(_facts("tp4_c64", attention_backend="triton"))


def test_full_attn_wide_runs_beside_verify_mk(monkeypatch):
    """verify_mk serves the one-request steps, full_attn_wide (fawxm at 2 KV heads per rank) from 2 requests: both
    run on a PD decode server; skew2's windows yield to verify_mk's."""
    for module in rules.MODULES.values():
        monkeypatch.setattr(importlib.import_module(module), "HOOK_REFUSAL", "")
    slots, off = runtime._decide(_facts("pd_decode"))
    assert {"verify_mk", "full_attn_wide", "rwp"} <= slots
    assert off["skew2"].startswith("verify_mk runs on this server")
    slots, off = runtime._decide(_facts("tp4_c64"))
    assert "full_attn_wide" in slots and "verify_mk" not in slots


def test_full_attn_wide_starts_at_2_requests_where_fawxm_serves():
    rule = rules.RULES["full_attn_wide"].setup
    assert rules.fawx_serves(_facts("pd_decode")) and not rules.fawx_serves(
        _facts("tp4_c64")
    )
    assert rule(_facts("pd_decode", cuda_graph_config=_graphs(2))) == ""
    assert "pays off from 2 requests" in rule(
        _facts("pd_decode", cuda_graph_config=_graphs(1))
    )
    # TP16: 1 KV head per rank, the component kernel's break-even
    assert "pays off from 9 requests" in rule(_facts("tp16_c4"))


def test_ctx_proj_prefill_needs_sequence_parallel_prefill():
    rule = rules.RULES["ctx_proj_prefill_shard"].setup
    assert "--enable-layernorm-sp" in rule(_facts("tp16_c4"))
    assert "runs no prefill pass" in rule(_facts("pd_decode", enable_layernorm_sp=True))


# ---- the settings under the flag ----


def test_ctx_proj_overlap_pins_the_one_request_block(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_overlap as cpo

    # the pinned shard's row cap (the value the flag ran with before it became a constant)
    assert cpo.SHARD_MAX_ROWS == 384
    gate.activate({"ctx_proj_overlap"})
    monkeypatch.setattr(runtime, "server_facts", lambda: _facts("tp8_c4"))
    cpo._one_request_rows.cache_clear()
    try:
        assert cpo._on()
        assert cpo._pin_rows(cpo.SHARD_MAX_ROWS) == [8]
    finally:
        cpo._one_request_rows.cache_clear()


def test_full_attn_wide_follows_the_slot(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    monkeypatch.setattr(msfp, "facts", lambda: _facts("tp4_c64"))
    assert not va._fullw_on()
    gate.activate({"full_attn_wide"})
    assert va._fullw_on()
    gate.activate(set())
    assert not va._fullw_on()


# ---- hooks that register without their switch ----


def _registry(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookRegistry

    seen = {}
    monkeypatch.setattr(
        HookRegistry,
        "register",
        lambda target, hook, kind: seen.setdefault(target, []).append(hook),
    )
    return seen


def _passes_through_until_the_slot_runs(hook, slot, args):
    calls = []
    hook(lambda *a, **k: calls.append("stock"), *args)  # no flag build, no switch
    gate.activate({slot})
    hook(lambda *a, **k: calls.append("stock"), *args)  # the flag's build runs it
    gate.activate(set())
    hook(lambda *a, **k: calls.append("stock"), *args)  # the flag's build left it off
    return calls


def test_input_norm_hook_registers_without_its_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import input_norm

    seen = _registry(monkeypatch)
    assert input_norm.register() is False and input_norm.HOOK_REFUSAL == ""
    assert input_norm.TARGET.endswith("MuseSpark1xModel.embed_and_first_norm")
    (hook,) = seen[input_norm.TARGET]
    ran = []
    monkeypatch.setattr(
        input_norm,
        "embed_and_first_norm",
        lambda original, *a: ran.append(a) or "fused",
    )
    calls = []
    kw = dict(apply_embed_norm=True, sp_active=False)
    stock = lambda *a, **k: calls.append((a, k)) or "stock"  # noqa: E731
    assert hook(stock, "model", "hidden", "batch", **kw) == "stock"  # no flag build
    gate.activate({"input_norm"})
    assert hook(stock, "model", "hidden", "batch", **kw) == "fused"
    gate.activate(set())
    assert hook(stock, "model", "hidden", "batch", **kw) == "stock"
    assert calls == [(("model", "hidden", "batch"), kw)] * 2
    assert ran == [("model", "hidden", "batch", True, False)]


class _Mode:
    def __init__(self, decode):
        self.decode = decode

    def is_decode(self):
        return self.decode

    def is_target_verify(self):
        return False


class _Batch:
    def __init__(self, decode=True):
        self.forward_mode = _Mode(decode)


def test_input_norm_steps_aside_with_the_stock_arguments(monkeypatch):
    """Sequence parallelism, a non-decode batch and a kernel not built at load run the stock step with the arguments
    the model passed."""
    import torch

    from sgl_nvidia_mega.muse_spark.components import input_norm

    calls = []

    def stock(model, hidden, batch, *, apply_embed_norm, sp_active):
        calls.append((apply_embed_norm, sp_active))
        return "stock"

    assert (
        input_norm.embed_and_first_norm(stock, None, None, _Batch(), True, True)
        == "stock"
    )
    assert (
        input_norm.embed_and_first_norm(
            stock, None, None, _Batch(decode=False), False, False
        )
        == "stock"
    )
    assert calls == [(True, True), (False, False)]
    counts = input_norm.bed.counts()[input_norm.NAME]
    assert counts["stock:sequence parallel"] >= 1
    assert counts["stock:not decode/verify"] >= 1
    assert (4096, False) not in input_norm._loaded
    monkeypatch.setattr(input_norm, "_use_pdl", lambda: False)
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    norm = MuseSpark1xRMSNorm.__new__(MuseSpark1xRMSNorm)
    monkeypatch.setattr(
        MuseSpark1xRMSNorm,
        "effective_weight",
        lambda self: torch.zeros(4096, dtype=torch.bfloat16),
    )

    class _Layer:
        input_layernorm = norm

    class _Model:
        hopper_kernels = False
        embed_norm = None
        layers = [_Layer()]
        residual_dtype = torch.float32
        operator_dtype = torch.bfloat16

    hidden = torch.zeros(2, 4096, dtype=torch.bfloat16)
    assert (
        input_norm._eligible(_Model(), hidden, _Batch(), False)
        == "kernel not built at load"
    )


def test_ctx_proj_prefill_hooks_register_without_the_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as cpp

    seen = _registry(monkeypatch)
    assert cpp.register() is False and cpp.HOOK_REFUSAL == ""
    assert set(seen) == {cpp.TARGET_GATHER, cpp.TARGET_PROJ}
    (gather,) = seen[cpp.TARGET_GATHER]
    monkeypatch.setitem(cpp._state, "worker", None)
    calls = []
    gather(lambda *a, **k: calls.append("stock"), "model", "taps", num_tokens=8)
    gate.activate({"ctx_proj_prefill_shard"})
    # no worker has projected yet in this process: the extend exit runs stock
    gather(lambda *a, **k: calls.append("stock"), "model", "taps", num_tokens=8)
    gate.activate(set())
    assert calls == ["stock", "stock"]


def test_ctx_proj_overlap_hooks_register_without_the_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_overlap as cpo

    seen = _registry(monkeypatch)
    assert cpo.register() is False and cpo.HOOK_REFUSAL == ""
    assert set(seen) == {
        cpo.TARGET_VERIFY,
        cpo.TARGET_PROJ,
        cpo.TARGET_KV,
        cpo.TARGET_LOAD,
    }
    launched = []
    monkeypatch.setattr(cpo, "launch", lambda *a, **k: launched.append(1))
    (verify,) = seen[cpo.TARGET_VERIFY]
    kw = {"hidden_states": "hidden", "can_run_cuda_graph": True}
    assert verify(lambda *a, **k: "out", "worker", **kw) == "out"
    (proj,) = seen[cpo.TARGET_PROJ]
    assert proj(lambda *a, **k: "stock", "worker", "hidden") == "stock"
    (load,) = seen[cpo.TARGET_LOAD]
    assert load("result", "draft model") == "result"
    assert launched == []


def test_verify_attn_hook_registers_without_a_switch_and_passes_through(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    monkeypatch.setattr(msfp, "facts", lambda: _facts("tp4_c64"))

    seen = _registry(monkeypatch)
    assert va.register() is False and va.HOOK_REFUSAL == ""
    assert va.TARGET.endswith("MuseSpark1xAttention.gated_attention")
    assert va.TARGET_ATTEND.endswith("MuseSpark1xAttention.attend")
    (swat,) = seen[va.TARGET]
    (fullw,) = seen[va.TARGET_ATTEND]
    ran = []
    monkeypatch.setattr(
        va, "_around_gated_attention", lambda original, *a: ran.append("swa_t") or "own"
    )
    monkeypatch.setattr(
        va, "_around_attend", lambda original, *a: ran.append("full") or "own"
    )

    class _Ra:
        sliding_window_size = -1

    class _Attn:
        attn = _Ra()

    attn = _Attn()
    calls = []
    stock = lambda *a, **k: calls.append(k) or "stock"  # noqa: E731
    # no flag build: both pass through
    assert swat(stock, attn, "pos", "qkv", "batch") == "stock"
    assert fullw(stock, attn, "q", "k", "v", "batch", kv_stored=True) == "stock"
    gate.activate({"full_attn_wide"})
    assert swat(stock, attn, "pos", "qkv", "batch") == "stock"
    assert fullw(stock, attn, "q", "k", "v", "batch", kv_stored=True) == "own"
    # a sliding-window layer's attend is not full_attn_wide's
    attn.attn.sliding_window_size = 2047
    assert fullw(stock, attn, "q", "k", "v", "batch", kv_stored=True) == "stock"
    gate.activate({"swa_t"})
    assert swat(stock, attn, "pos", "qkv", "batch") == "own"
    # the Hopper prefill tail's row subset stays on SGLang's gated_attention
    assert swat(stock, attn, "pos", "qkv", "batch", "rows") == "stock"
    assert swat(stock, attn, "pos", "qkv", "batch", rows="rows") == "stock"
    assert ran == ["full", "swa_t"]
    assert calls[1] == {"kv_stored": True} and calls[3] == {"kv_stored": True}


def test_prefill_qkn_hook_registers_without_its_switch(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import prefill_qkn as pq
    from sgl_nvidia_mega.muse_spark.components.ops import swa_verify_attn

    monkeypatch.setattr(swa_verify_attn, "qk_arith", lambda: "validated")
    seen = _registry(monkeypatch)
    assert pq.register() is False and pq.HOOK_REFUSAL == ""
    assert pq.TARGET.endswith("MuseSpark1xAttention.qk_norm_store")
    (hook,) = seen[pq.TARGET]
    ran = []
    monkeypatch.setattr(pq, "_reason", lambda *a: ran.append(1) or ("off", None))
    monkeypatch.setattr(pq, "_stock", lambda original, args, kwargs, why: "stock")
    calls = []
    args = ("attn", "pos", "qkv", "batch")
    assert hook(lambda *a: calls.append("stock") or "stock", *args) == "stock"
    assert calls == ["stock"] and ran == []  # no switch, no flag: straight through
    gate.activate({"prefill_qkn"})
    assert hook(lambda *a: "stock", *args) == "stock" and ran == [1]


def test_prefill_qkn_refuses_without_a_validated_triton(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import prefill_qkn as pq
    from sgl_nvidia_mega.muse_spark.components.ops import swa_verify_attn

    monkeypatch.setattr(swa_verify_attn, "qk_arith", lambda: None)
    seen = _registry(monkeypatch)
    assert pq.register() is False and "not validated" in pq.HOOK_REFUSAL
    assert not seen


def test_prefill_qkn_takes_a_call_only_where_the_qk_norm_runs_triton(monkeypatch):
    """The prefill path runs only where SGLang's QK-norm module dispatches the call to its Triton kernel (sglang PR <S19a>)
    and the kernel was built at load; it returns what qk_norm_store returns, kv_stored False."""
    import torch
    from sglang.kernels.spec import KernelBackend

    from sgl_nvidia_mega.muse_spark.components import attn_bindings
    from sgl_nvidia_mega.muse_spark.components import prefill_qkn as pq
    from sgl_nvidia_mega.muse_spark.components.ops import prefill_qkn as op

    class _Mode:
        name = "EXTEND"

    class _Batch:
        forward_mode = _Mode()

    class _Ra:
        tp_q_head_num = 8
        tp_k_head_num = 1
        head_dim = 64

    class _Attn:
        attn = _Ra()
        use_qk_norm = True
        use_o_gate = True
        head_dim = 64
        norm_eps = 1e-6
        rotary_emb = None
        q_size = 8 * 64
        kv_size = 64

        def fused_kv_store(self, forward_batch):
            return None

    attn = _Attn()
    m = 1024
    qkv = torch.zeros(m, 18 * 64, dtype=torch.bfloat16)
    pos = torch.zeros(m, dtype=torch.int64)
    backend = {"value": KernelBackend.TRITON}
    seen = []
    monkeypatch.setattr(
        attn_bindings,
        "qk_norm_backend",
        lambda *a: seen.append(a[2:]) or backend["value"],
    )
    monkeypatch.setattr(op, "_built", set())
    assert pq._reason(attn, pos, qkv, _Batch()) == ("kernel not built at load", None)
    assert seen == [(None, None, None)]  # no RoPE: no positions, no table, no store
    monkeypatch.setattr(op, "_built", {False})
    assert pq._reason(attn, pos, qkv, _Batch()) == (None, None)
    backend["value"] = None
    assert pq._reason(attn, pos, qkv, _Batch()) == ("qk norm backend", None)
    monkeypatch.setattr(op, "qk_norm", lambda qkv, *a: (qkv[:, :512], qkv[:, 512:576]))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    q, k, v, o_gate, stored = pq._prefill_qk_norm(attn, pos, qkv, None)
    assert stored is False
    assert v.shape == (m, 64) and o_gate.shape == (m, 512)


def test_input_norm_says_why_a_point_is_off():
    assert "PD prefill" in rules.RULES["input_norm"].setup(_facts("pd_prefill"))


def test_full_attn_wide_runs_as_the_fawx_overlay_at_2_kv_heads(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.sm103 import msfp
    from sgl_nvidia_mega.muse_spark.sm103.msfp import overlays

    gate.activate({"full_attn_wide"})
    monkeypatch.setattr(msfp, "facts", lambda: _facts("pd_decode"))
    assert not va._fullw_on()  # the overlay serves 2 KV heads per rank
    assert overlays._fawx_serves(2) and not overlays._fawx_serves(4)
    assert overlays._fawx_min_reqs(2) == 2
    monkeypatch.setattr(msfp, "facts", lambda: _facts("tp4_c64"))
    assert va._fullw_on()
    gate.activate(set())
    assert not overlays._fawx_serves(2) and not overlays._fawx_any()
