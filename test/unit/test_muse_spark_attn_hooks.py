# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention slots on SGLang's public Muse Spark steps, on CPU: verify_attn (swa_t on ``gated_attention``,
full_attn_wide on ``attend``), dswa (``gated_attention``: the SWA segment and the full layers' gate merge composed from
``qk_norm_store`` / ``attend`` / ``o_norm_gate``) and hop2aro (``DecoderLayer.forward`` arms ``output_projection`` and
the layer's attention boundary): the order of SGLang's steps each path runs, what each passes through, and the kernels built at
load."""

from __future__ import annotations

import types

import pytest
import torch

from sgl_nvidia_mega.muse_spark import gate


@pytest.fixture(autouse=True)
def clean():
    gate.reset()
    yield
    gate.reset()


# ---- a Muse Spark attention layer's public steps, recorded ----


class _Ra:
    def __init__(self, window=-1, hq=8, hkv=1):
        self.sliding_window_size = window
        self.tp_q_head_num = hq
        self.tp_k_head_num = hkv
        self.head_dim = 64
        self.layer_id = 3


class _Attn:
    """MuseSpark1xAttention's public steps; each call is recorded in ``log``."""

    def __init__(self, window=-1, stored=True, rope=None):
        self.attn = _Ra(window)
        self.layer_idx = 3
        self.use_qk_norm = self.use_o_norm = self.use_o_gate = True
        self.norm_eps = 1e-6
        self.head_dim = 64
        self.q_size, self.kv_size = 8 * 64, 64
        self.rotary_emb = rope
        self.stored = stored
        self.log = []

    def qk_norm_store(self, positions, qkv, forward_batch):
        self.log.append("qk_norm_store")
        q, k, v, g = qkv.split([512, 64, 64, 512], dim=-1)
        return q, k, v, g, self.stored

    def attend(self, q, k, v, forward_batch, *, kv_stored):
        self.log.append(("attend", kv_stored))
        return torch.ones(q.shape[0], 512)

    def o_norm_gate(self, output, o_gate):
        self.log.append("o_norm_gate")
        return output * 2

    def fused_kv_store(self, forward_batch):
        return None


class _Mode:
    def __init__(self, verify=True):
        self.verify = verify

    def is_target_verify(self):
        return self.verify

    def is_decode(self):
        return False


class _Batch:
    def __init__(self, verify=True):
        self.forward_mode = _Mode(verify)


def _qkv(reqs):
    return torch.zeros(reqs * 8, 512 + 64 + 64 + 512)


# ---- verify_attn ----


def test_swa_t_composes_sglangs_steps_around_its_kernel(monkeypatch):
    """Without the QK prologue: SGLang's qk_norm_store (the K/V store), SWA-T on the stored rows, SGLang's o_norm_gate;
    when the QK norm did not store the rows, SGLang's attend stores them."""
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.components.ops import swa_t

    kv = (torch.zeros(4, 64, dtype=torch.float8_e4m3fn),) * 2 + (torch.zeros(16),)
    monkeypatch.setattr(va, "_kv_store_ok", lambda *a: kv)
    monkeypatch.setattr(va, "_swat_qk_args", lambda *a: None)
    launched = []
    monkeypatch.setattr(
        swa_t, "swa_t_verify_attn", lambda q, *a, **k: launched.append(q.dtype) or 1
    )
    view = types.SimpleNamespace(
        page_table="pt", cache_seqlens=torch.zeros(2), bmm1_scale=1.0, bmm2_scale=1.0
    )
    attn = _Attn(window=2047)
    out = va._swat_path(attn, None, _qkv(2), _Batch(), view)
    assert attn.log == ["qk_norm_store", "o_norm_gate"]
    assert launched == [torch.float8_e4m3fn] and out.shape == (16, 512)
    attn = _Attn(window=2047, stored=False)
    va._swat_path(attn, None, _qkv(2), _Batch(), view)
    assert attn.log == ["qk_norm_store", ("attend", False), "o_norm_gate"]
    monkeypatch.setattr(va, "_kv_store_ok", lambda *a: None)
    attn = _Attn(window=2047)
    assert va._swat_path(attn, None, _qkv(2), _Batch(), view) is None
    assert attn.log == []  # nothing ran: SGLang's gated_attention runs the call


def test_full_attn_wide_takes_attend_only_after_the_qk_norm_stored_the_rows(
    monkeypatch,
):
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.components.ops import full_attn_wide

    kv = (torch.zeros(4, 64, dtype=torch.float8_e4m3fn),) * 2 + (torch.zeros(16),)
    monkeypatch.setattr(va, "_kv_store_ok", lambda *a: kv)
    ran = []
    monkeypatch.setattr(full_attn_wide, "full_attn_wide", lambda *a, **k: ran.append(1))
    view = types.SimpleNamespace(
        page_table="pt", cache_seqlens=torch.zeros(2), bmm1_scale=1.0, bmm2_scale=1.0
    )
    q = torch.zeros(16, 512)
    assert va._fullw_path(_Attn(), q, _Batch(), view, kv_stored=False) is None
    assert va._fullw_path(_Attn(rope=object()), q, _Batch(), view, True) is None
    out = va._fullw_path(_Attn(), q, _Batch(), view, kv_stored=True)
    assert ran == [1] and out.shape == (16, 512) and out.dtype == torch.bfloat16


def test_the_attention_slots_read_the_backends_verify_view(monkeypatch):
    """The shared checks read the backend's verify view (S19 P46) and the eager diversion (S19 P48), not the backend's
    private state."""
    import sglang.srt.layers.cp.utils as cp_utils
    from sglang.srt.layers.radix_attention import AttentionType

    from sgl_nvidia_mega.muse_spark.components import attn_bindings
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va

    backend = object()
    exact = []
    monkeypatch.setattr(
        attn_bindings,
        "trtllm_mha_backend",
        lambda exact: exact_.append(exact) or backend,
    )
    exact_ = exact
    monkeypatch.setattr(cp_utils, "is_cp_active", lambda fb: False)
    view = types.SimpleNamespace(
        is_ragged_verify=False,
        max_seq_len_q=8,
        kv_dtype=torch.float8_e4m3fn,
        is_nvfp4_kvcache=False,
        is_xqa_impl=False,
        uses_native_fp4=False,
    )
    monkeypatch.setattr(attn_bindings, "verify_view", lambda b, layer, fb: view)
    diverts = {"value": False}
    monkeypatch.setattr(
        attn_bindings, "diverts_to_eager", lambda layer, fb: diverts["value"]
    )
    attn = _Attn()
    attn.attn.attn_type = AttentionType.DECODER
    assert va._common_reason(attn, 16, _Batch()) == (None, view)
    assert va._common_reason(attn, 16, _Batch(verify=False))[0] == "not target verify"
    assert va._common_reason(attn, 12, _Batch())[0] == "row count"
    view.max_seq_len_q = 4
    assert va._common_reason(attn, 16, _Batch())[0] == "verify layout"
    view.max_seq_len_q = 8
    view.kv_dtype = torch.bfloat16
    assert va._common_reason(attn, 16, _Batch())[0] == "kv cache format"
    view.kv_dtype = torch.float8_e4m3fn
    diverts["value"] = True
    assert va._common_reason(attn, 16, _Batch())[0] == "piecewise prefill context"
    assert set(exact) == {True}
    monkeypatch.setattr(attn_bindings, "trtllm_mha_backend", lambda exact: None)
    diverts["value"] = False
    assert va._common_reason(attn, 16, _Batch())[0] == "attention backend"


def test_verify_attn_builds_its_kernels_at_load(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import attn_bindings
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va
    from sgl_nvidia_mega.muse_spark.components.ops import full_attn_wide, swa_t
    from sgl_nvidia_mega.muse_spark.runtime import slots
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    text = types.SimpleNamespace(
        layers=[
            types.SimpleNamespace(
                self_attn=types.SimpleNamespace(attn=_Ra(window, hq=8 * hkv, hkv=hkv))
            )
            for window, hkv in ((2047, 4), (-1, 4), (2047, 4))
        ]
    )
    monkeypatch.setattr(attn_bindings, "text_model", lambda model: text)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(va, "_swat_qk_validated", lambda: True)
    monkeypatch.setattr(slots, "fawx_serves", lambda f: False)
    monkeypatch.setattr(msfp, "facts", lambda: None)
    built = []
    monkeypatch.setattr(swa_t, "preload", lambda *a, **k: built.append(("swa_t", a, k)))
    monkeypatch.setattr(
        full_attn_wide, "preload", lambda *a, **k: built.append(("fullw", a, k))
    )
    monkeypatch.setitem(va._state, "swat_built", False)
    monkeypatch.setitem(va._state, "fullw_built", False)
    va.build(text)
    assert built == []  # no slot runs
    gate.activate({"swa_t", "full_attn_wide"})
    va.build(text)
    lo, hi = slots.SWA_T_REQS[4]
    device = torch.device("cuda", 0)
    assert built == [
        ("fullw", (32, 4, device, True), {}),
        (
            "swa_t",
            (hi, device, 0, True),
            {"min_reqs": lo, "qk": True, "kv_heads": 4},
        ),
    ] or built == [
        (
            "swa_t",
            (hi, device, 0, True),
            {"min_reqs": lo, "qk": True, "kv_heads": 4},
        ),
        ("fullw", (32, 4, device, True), {}),
    ]
    assert va._state["swat_built"] and va._state["fullw_built"]


# ---- dswa ----


def _dswa(monkeypatch, fawx):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.m11 import dswa_plugin as d

    monkeypatch.setattr(d, "_on", lambda: True)
    monkeypatch.setattr(d, "_fawx", lambda: fawx)
    return d


class _Fawx:
    def __init__(self, takes):
        self.takes, self.log = takes, []

    def arm_gate(self, gate, eps):
        self.log.append(("arm", gate.shape, eps))

    def take_gate(self):
        self.log.append("take")
        return self.takes

    def gate_vec(self):
        return 8


def test_dswa_passes_through_rows_and_other_arguments(monkeypatch):
    d = _dswa(monkeypatch, _Fawx(True))
    calls = []
    stock = lambda *a, **k: calls.append((a[4:], k)) or "stock"  # noqa: E731
    attn = _Attn()
    assert (
        d._gated_attention_around(stock, attn, None, _qkv(2), _Batch(), "rows")
        == "stock"
    )
    assert (
        d._gated_attention_around(stock, attn, None, _qkv(2), _Batch(), rows="r")
        == "stock"
    )
    assert calls == [(("rows",), {}), ((), {"rows": "r"})] and attn.log == []
    monkeypatch.setattr(d, "_on", lambda: False)
    assert d._gated_attention_around(stock, attn, None, _qkv(2), _Batch()) == "stock"


@pytest.mark.parametrize("takes", [True, False])
def test_dswa_full_gate_arms_fawx_around_sglangs_attend(monkeypatch, takes):
    """A full layer: qk_norm_store, the gate slot armed with the o_gate slice and the layer's eps, attend; the stock
    o_norm_gate only when fawx did not take the gate."""
    fawx = _Fawx(takes)
    d = _dswa(monkeypatch, fawx)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = _Attn()
    out = d._gated_attention_around(None, attn, None, _qkv(2), _Batch())
    assert fawx.log == [("arm", (16, 512), 1e-6), "take"]
    tail = [] if takes else ["o_norm_gate"]
    assert attn.log == ["qk_norm_store", ("attend", True), *tail]
    assert torch.equal(out, torch.ones(16, 512) * (1 if takes else 2))


def test_dswa_full_gate_clears_the_slot_when_attend_raises(monkeypatch):
    fawx = _Fawx(True)
    d = _dswa(monkeypatch, fawx)
    attn = _Attn()

    def boom(*a, **k):
        raise ValueError("attend")

    attn.attend = boom
    with pytest.raises(ValueError):
        d._gated_attention_around(None, attn, None, _qkv(2), _Batch())
    assert fawx.log[-1] == "take"


def test_dswa_full_gate_stays_stock_outside_its_window(monkeypatch):
    d = _dswa(monkeypatch, _Fawx(True))
    stock = lambda *a, **k: "stock"  # noqa: E731
    for reqs, batch in ((1, _Batch()), (9, _Batch()), (2, _Batch(verify=False))):
        attn = _Attn()
        assert (
            d._gated_attention_around(stock, attn, None, _qkv(reqs), batch) == "stock"
        )
        assert attn.log == []
    d = _dswa(monkeypatch, None)
    assert d._gated_attention_around(stock, _Attn(), None, _qkv(2), _Batch()) == "stock"


def test_dswa_swa_layer_runs_stock_until_built_at_load(monkeypatch):
    d = _dswa(monkeypatch, _Fawx(True))
    kv = (torch.zeros(4, 64, dtype=torch.float8_e4m3fn),) * 2 + (torch.zeros(16),)
    monkeypatch.setattr(d, "_eligible", lambda *a: ("view", kv, 2))
    monkeypatch.setitem(d._st, "preloaded", set())
    from sgl_nvidia_mega.muse_spark.sm103.msfp.m11.dswa_plugin.ops import (
        swa_verify_attn,
    )

    monkeypatch.setattr(swa_verify_attn, "_loaded", set())
    stock = lambda *a, **k: "stock"  # noqa: E731
    attn = _Attn(window=2047)
    assert d._gated_attention_around(stock, attn, None, _qkv(2), _Batch()) == "stock"
    assert d._st["skip"].get("not built at load", 0) >= 1 and attn.log == []


# ---- hop2aro ----


def _hop2aro(monkeypatch):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.hop2aro import hop2aro_plugin as h

    monkeypatch.setitem(h._ARMED, "call", None)
    return h


def test_hop2aro_policy_follows_sglangs_norm_residual_launch_config(monkeypatch):
    """The aro's (roles, prefetch, min_blocks) at every row count of its sets equal the table it used to carry."""
    import sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit as nr

    h = _hop2aro(monkeypatch)
    monkeypatch.setattr(
        nr, "current_arch", lambda: types.SimpleNamespace(is_sm_at_least=lambda v: True)
    )

    def table(m, num_sm):
        roles = 2 if m >= 192 else 1
        if m <= num_sm:
            return roles, m < 192, 1
        return roles, False, 2

    for num_sm in (148, 152):
        for lo, hi in h._SET + h._WIDE_SET:
            for m in range(lo, hi + 1):
                assert h._policy(m, num_sm) == table(m, num_sm), (m, num_sm)


class _OProj:
    def __init__(self):
        self.calls = []

    def __call__(self, x, **kwargs):
        self.calls.append(kwargs)
        return x + 1, None


def test_hop2aro_arms_only_its_layers_projection(monkeypatch):
    h = _hop2aro(monkeypatch)
    attn = types.SimpleNamespace(layer_idx=5, o_proj=_OProj())
    stock = lambda attn, x: "stock"  # noqa: E731
    x = torch.zeros(48, 4)
    assert h._output_projection_around(stock, attn, x) == "stock"  # nothing armed
    h._ARMED["call"] = h._Call(types.SimpleNamespace(layer_idx=4), 48, False)
    assert h._output_projection_around(stock, attn, x) == "stock"  # another layer armed
    h._ARMED["call"] = call = h._Call(types.SimpleNamespace(layer_idx=5), 48, False)
    out = h._output_projection_around(stock, attn, x)
    assert torch.equal(out, x + 1) and attn.o_proj.calls == [{"skip_all_reduce": True}]
    assert call.o_calls == 1 and call.p_ep is None


def test_hop2aro_dense_layer_falls_back_to_the_stock_all_reduce_and_boundary(
    monkeypatch,
):
    import sglang.srt.runtime_context as rc

    h = _hop2aro(monkeypatch)
    monkeypatch.setattr(h, "_key", lambda m: ("k",))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    reduced = []
    group = types.SimpleNamespace(all_reduce=lambda t: reduced.append(t) or t * 8)
    monkeypatch.setattr(
        rc, "get_parallel", lambda: types.SimpleNamespace(attn_tp_group=group)
    )
    boundary = types.SimpleNamespace(jit_kernel_kwargs=lambda dtype: {})
    layer = types.SimpleNamespace(
        layer_idx=5,
        is_moe_layer=False,
        operator_dtype=torch.bfloat16,
        _fused_attn_boundary=boundary,
    )
    h._ARMED["call"] = call = h._Call(layer, 48, False)
    seen = []

    def stock(b, stream, branch, **kwargs):
        seen.append((b, branch, kwargs))
        return "stock"

    branch = torch.ones(48, 4, dtype=torch.bfloat16)
    kw = {"branch_dtype": torch.bfloat16, "router_dtype": None}
    # another boundary (the FFN boundary, another layer's): SGLang's, nothing counted
    other = types.SimpleNamespace()
    assert h._attention_boundary_around(stock, other, torch.zeros(48, 4), branch, **kw)
    assert seen.pop() == (other, branch, kw) and not reduced and call.b_calls == 0
    assert (
        h._attention_boundary_around(stock, boundary, torch.zeros(48, 4), branch, **kw)
        == "stock"
    )
    assert len(reduced) == 1 and seen[0][0] is boundary and seen[0][2] == kw
    assert torch.equal(seen[0][1], branch * 8)
    assert call.b_calls == 1


def test_hop2aro_layer_forward_checks_each_step_ran_once(monkeypatch):
    h = _hop2aro(monkeypatch)
    monkeypatch.setattr(h, "_on", lambda: True)
    monkeypatch.setattr(h, "_active", lambda layer, m, fb: True)
    monkeypatch.setattr(h, "_nv_active", lambda m: False)
    layer = types.SimpleNamespace(layer_idx=7)
    x = torch.zeros(48, 4)

    def forward_both(layer, positions, stream, attn_input, fb):
        call = h._ARMED["call"]
        call.o_calls += 1
        call.b_calls += 1
        return "out"

    assert h._layer_forward_around(forward_both, layer, None, x, x, "fb") == "out"
    assert h._ARMED["call"] is None
    with pytest.raises(RuntimeError, match="o_proj calls 0"):
        h._layer_forward_around(lambda *a: "out", layer, None, x, x, "fb")
    assert h._ARMED["call"] is None
    # the Hopper prefill tail's row subset: the stock forward, nothing armed
    seen = []
    assert (
        h._layer_forward_around(
            lambda *a, **k: seen.append(h._ARMED["call"]) or "stock",
            layer,
            None,
            x,
            x,
            "fb",
            "rows",
        )
        == "stock"
    )
    assert seen == [None]
