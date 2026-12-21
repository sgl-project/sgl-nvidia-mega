# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""QNORM_DEFER on CPU: where the chain engages it (1-8 rows, wqkv_a on the low-latency
GEMM with a split-K 4 or 8 tactic, no indexer), the hand-off from wqkv_a's epilogue to
wq_b's (the step's deferred norm), and its precedence over the q_norm_gemm / q_cluster
deferrals. The kernels are tested on GPU by the L0 through these call sites."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import chain, prepare


def _attn(indexer=None):
    attn = SimpleNamespace(
        indexer=indexer,
        layer_id=0,
        attn_tp_size=4,
        n_local_heads=16,
        head_dim=512,
        q_lora_rank=1280,
        fuse_wqa_wkv=True,
    )
    attn.q_norm = SimpleNamespace(
        weight=torch.ones(1280).bfloat16(), variance_epsilon=1e-6
    )
    attn.wq_b = SimpleNamespace(weight=torch.empty(0), weight_scale_inv_swizzled=None)
    attn.wqkv_a = SimpleNamespace(
        weight=torch.empty(0), weight_scale_inv_swizzled=torch.empty(0), bias=None
    )
    return attn


@pytest.fixture
def kernel(monkeypatch):
    """The sm107 kernel module, faked: launches recorded."""
    calls = []
    fake = SimpleNamespace(
        SPLIT_KS=(4, 8),
        QnormDeferWorkspace=lambda q, device: SimpleNamespace(set_gamma=lambda g: None),
        precompile=lambda *a: calls.append("precompile"),
        qnorm_defer_wqkv_a=lambda *a: (
            calls.append(("wqkv_a", a[-1])) or torch.zeros(a[2].shape[0], 1792)
        ),
        qnorm_defer_wq_b=lambda *a: (
            calls.append(("wq_b", a[3], a[5])) or torch.zeros(a[3], 16 * 512)
        ),
    )
    monkeypatch.setattr(chain, "qnorm_defer_kernel", fake)
    monkeypatch.setattr(chain, "qnorm_defer_applies", lambda attn: attn.indexer is None)
    return calls


def _ops(monkeypatch, attn, *, qnorm_defer=True, q_norm_gemm=True, split_k=4):
    monkeypatch.setattr(chain, "wq_b_ll_applies", lambda attn: True)
    monkeypatch.setattr(chain, "qkv_a_ll_applies", lambda attn: True)
    monkeypatch.setattr(chain, "index_q_mxfp8_applies", lambda attn: False)
    monkeypatch.setattr(
        chain,
        "qnorm_defer_tactics",
        lambda attn, rows: (
            ((128, 12, 1, split_k), (128, 10, 1, 1))
            if 0 < rows <= 8 and split_k in (4, 8)
            else None
        ),
    )
    monkeypatch.setattr(chain.q_norm_gemm, "reason", lambda *a, **k: "", raising=False)
    return chain.ChainOps(
        attn,
        rope_in_attention=True,
        qkv_a_ll=True,
        q_norm_gemm=q_norm_gemm,
        qnorm_defer=qnorm_defer,
    )


def _x(rows):
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

    return Mxfp8SwizzledInput(
        torch.zeros(rows, 5120, dtype=torch.uint8), torch.zeros(128, 160)
    )


def _q_front(cops, attn, x):
    """The prepare paths' order: wqkv_a, the defer decision, the norm, wq_b."""
    qkv_a = cops.qkv_a(attn, x)
    rows = qkv_a.shape[0]
    defer = attn.indexer is None and prepare._defers_norm(cops, attn, rows)
    _, q = cops.compute_q_a(attn, x, qkv_a, defer=defer)
    return q, cops.compute_q_b(attn, q, None, None)


@pytest.mark.parametrize("rows", [1, 6, 8])
def test_wqkv_a_hands_wq_b_the_deferred_norm(monkeypatch, kernel, rows):
    attn = _attn()
    cops = _ops(monkeypatch, attn)
    assert cops.qnorm_defer and "precompile" in kernel
    q, out = _q_front(cops, attn, _x(rows))
    assert q == chain.QnormDeferred(rows, (128, 10, 1, 1))
    assert ("wqkv_a", (128, 12, 1, 4)) in kernel
    assert ("wq_b", rows, (128, 10, 1, 1)) in kernel
    assert out.shape == (rows, 16, 512)
    assert cops._deferred is None  # taken by the norm


def test_a_split_k_1_or_2_tactic_keeps_the_q_norm_gemm(monkeypatch, kernel):
    attn = _attn()
    cops = _ops(monkeypatch, attn, split_k=2)
    with (
        mock.patch.object(chain.mxfp8_ll, "linear", return_value=torch.zeros(6, 1792)),
        mock.patch.object(chain.q_norm_gemm, "q_norm_linear", create=True) as fused,
    ):
        fused.return_value = torch.zeros(6, 16 * 512)
        q, _ = _q_front(cops, attn, _x(6))
    assert isinstance(q, chain.DeferredNorm) and fused.called
    assert not any(c[0] == "wqkv_a" for c in kernel if isinstance(c, tuple))


def test_indexer_layers_and_wide_rows_never_take_it(monkeypatch, kernel):
    assert not _ops(monkeypatch, _attn(indexer=object())).qnorm_defer
    attn = _attn()
    cops = _ops(monkeypatch, attn)
    cops.qkv_a(attn, _x(6))
    assert cops._deferred is not None
    # the next step's wqkv_a past 8 rows clears the hand-off: a later 6-row norm is
    # attn_q_norm_gemm's again
    with mock.patch.object(chain.ops, "qkv_a", return_value=torch.zeros(12, 1792)):
        cops.qkv_a(attn, _x(12))
    assert cops._deferred is None
    _, q = cops.normalize_q_lora(attn, torch.zeros(6, 1280), defer=True)
    assert isinstance(q, chain.DeferredNorm)


def test_without_the_flag_the_chain_is_unchanged(monkeypatch, kernel):
    attn = _attn()
    cops = _ops(monkeypatch, attn, qnorm_defer=False)
    assert not cops.qnorm_defer
    with mock.patch.object(
        chain.mxfp8_ll, "linear", return_value=torch.zeros(6, 1792)
    ) as ll:
        cops.qkv_a(attn, _x(6))
    assert ll.called and cops._deferred is None and "precompile" not in kernel


@pytest.mark.parametrize(
    "qkv_a_ll, slot, want",
    [
        (True, True, True),  # the default: attn_qkv_a + attn_qnorm_defer
        (True, False, False),  # attn_qnorm_defer off: the parent's norm paths
        (False, True, False),  # no low-latency wqkv_a: nothing to defer from
    ],
)
def test_the_step_gates_it_on_slot_attn_qnorm_defer(qkv_a_ll, slot, want):
    import importlib

    # the package's ``step`` is the layer function; the module by its full name
    step_mod = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention.step")
    seen = []
    attn = SimpleNamespace(
        layer_id=3,
        compress_ratio=1,
        indexer=None,
        compressor=None,
        alt_streams=None,
        use_fused_wo_a=False,
        n_local_heads=16,  # attention TP4 (chain.swapab_max_rows reads it)
    )
    with (
        mock.patch.object(
            chain, "ChainOps", lambda *a, **k: seen.append(k) or SimpleNamespace()
        ),
        mock.patch.object(chain, "swapab_applies", return_value=False),
        mock.patch.object(chain, "fused_wo_a_applies", return_value=False),
    ):
        step_mod.AttentionStep(
            attn,
            chain_ops=True,
            qkv_a_ll=qkv_a_ll,
            q_norm_gemm=True,
            q_cluster=True,
            qnorm_defer=slot,
        )
    assert [k["qnorm_defer"] for k in seen] == [want, want]


def test_the_slot_is_a_default_on_numerics_change_on_attn_qkv_a(monkeypatch):
    from sgl_nvidia_mega.deepseek_v41 import runtime

    assert "attn_qnorm_defer" in runtime.DEFAULT_ON_SLOTS
    assert "attn_qnorm_defer" in runtime.NUMERICS_CHANGE_SLOTS
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"attn", "attn_qnorm_defer"}))
    assert any("needs slot 'attn_qkv_a'" in r for r in runtime.slot_reasons())
