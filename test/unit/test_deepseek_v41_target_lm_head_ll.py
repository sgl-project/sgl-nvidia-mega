# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot target_lm_head_ll (default at attention TP8): the target's 1-8 rows on FlashInfer's low-latency MXFP8 GEMM
(W8A8) over the shard's MXFP8 copy, the input from ``head``'s one combine + RMSNorm +
MXFP8 launch when it wrote it for these rows."""

from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import logits, runtime

N, K = 16160, 5120


def test_slot_is_a_default_needs_the_mxfp8_copy_and_is_a_numerics_change(
    monkeypatch,
):
    assert "target_lm_head_ll" in runtime.DEFAULT_ON_SLOTS
    # built for an LM-head shard with pinned tactics (sm107 mxfp8_ll.lm_head_tuned)
    assert "target_lm_head_ll" in runtime.SM107_ONLY_SLOTS
    assert "target_lm_head_ll" not in runtime.OPT_IN_SLOTS
    assert "target_lm_head_ll" in runtime.NUMERICS_CHANGE_SLOTS
    monkeypatch.setattr(
        runtime, "SLOTS", frozenset({"target_lm_head", "target_lm_head_ll"})
    )
    assert any(
        "'target_lm_head_ll' needs slot 'target_lm_head_mxfp8'" in r
        for r in runtime.slot_reasons()
    )
    full = set(runtime.SHIPPED_SLOTS) | {"target_lm_head_mxfp8", "target_lm_head_ll"}
    monkeypatch.setattr(runtime, "SLOTS", frozenset(full))
    assert runtime.slot_reasons() == []


def test_without_the_mxfp8_copy_the_slot_does_not_engage():
    method = logits.LowMLmHeadMethod(torch.zeros(4, 8), ll=True)
    assert method.ll is False


def _norm():
    return SimpleNamespace(
        weight=torch.ones(K, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
        cast_x_before_out_mul=False,
        variance_size_override=None,
    )


@pytest.mark.parametrize(
    "rows, ll, hc, ok", [(6, True, 4, True), (9, True, 4, False), (6, False, 4, False)]
)
def test_fused_head_takes(rows, ll, hc, ok):
    residual = torch.zeros(rows, hc, K, dtype=torch.bfloat16)
    method = SimpleNamespace(ll=ll)
    pre = torch.zeros(rows, hc)
    assert logits.fused_head_takes(method, residual, pre, _norm()) is ok


gpu = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 7),),
    reason="needs an SM107 GPU",
)


def _weight(seed=0):
    from sgl_nvidia_mega.deepseek_v41.sm107 import lm_head_mxfp8

    g = torch.Generator(device="cuda").manual_seed(seed)
    w = (torch.randn(N, K, generator=g, device="cuda") * 0.02).to(torch.bfloat16)
    return w, lm_head_mxfp8.quantize(w)


@gpu
@pytest.mark.parametrize("rows", [1, 2, 4, 6, 8])
def test_ll_logits_track_the_stream_within_the_spec(rows):
    from sgl_nvidia_mega.deepseek_v41.sm107 import lm_head_mxfp8
    from sgl_nvidia_mega.deepseek_v41.spec import NUMERICS

    w, q = _weight()
    x = torch.randn(rows, K, device="cuda").to(torch.bfloat16)
    method = logits.LowMLmHeadMethod(w, mxfp8=q, ll=True)
    ours = method.apply(None, x)
    stream = lm_head_mxfp8.matmul(x, q)
    exact = x.float() @ w.float().T
    rel = lambda a: ((a.float() - exact).abs().max() / exact.abs().max()).item()
    assert ours.shape == (rows, N) and ours.dtype == torch.bfloat16
    assert rel(ours) <= NUMERICS.tolerances["target_lm_head_ll.logits.rel"]
    # the rows' MXFP8 adds at most a few times the weight-only error
    assert rel(ours) <= 4 * rel(stream) + 1e-3


@gpu
@pytest.mark.parametrize("rows", [1, 4, 6, 8])
def test_head_writes_the_quant_the_ll_head_reads(rows, monkeypatch):
    from sgl_nvidia_mega.deepseek_v41.sm107 import mxfp8_ll

    w, q = _weight(1)
    method = logits.LowMLmHeadMethod(w, mxfp8=q, ll=True)
    residual = torch.randn(rows, 4, K, device="cuda").to(torch.bfloat16)
    pre = torch.rand(rows, 4, device="cuda")
    norm = SimpleNamespace(
        weight=(1 + 0.1 * torch.randn(K, device="cuda")).to(torch.bfloat16),
        variance_epsilon=1e-6,
        cast_x_before_out_mul=False,
        variance_size_override=None,
    )
    st = SimpleNamespace(
        model=SimpleNamespace(norm=norm, hc_mult=4),
        bound={"logits": SimpleNamespace(quant_method=method)},
    )
    hidden, _ = logits.head(st, residual, pre)
    assert method.stash is not None and method.stash[0] is hidden
    # the head's quant equals FlashInfer's quant of the same rows, bit for bit
    want_q, want_sf = mxfp8_ll.quantize(hidden)
    _, got_q, got_sf = method.stash
    assert torch.equal(got_q.view(torch.uint8), want_q.view(torch.uint8))
    n = mxfp8_ll.scale_bytes(rows, K)
    assert torch.equal(
        got_sf.view(torch.uint8).flatten()[:n], want_sf.view(torch.uint8).flatten()[:n]
    )
    # apply reads the stash (no second quant) and drops it
    calls = []
    real = mxfp8_ll.quantize
    monkeypatch.setattr(mxfp8_ll, "quantize", lambda x: calls.append(1) or real(x))
    fused = method.apply(None, hidden)
    assert calls == [] and method.stash is None
    again = method.apply(None, hidden)
    assert calls == [1]
    assert torch.equal(fused, again)
