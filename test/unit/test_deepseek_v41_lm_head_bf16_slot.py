# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot draft_lm_head_bf16 on CPU: registration, grid planning, shape guards, and
DraftLmHead / _Step wiring."""

from types import SimpleNamespace

import torch

from sgl_nvidia_mega.deepseek_v41 import draft_slots, plan, runtime, sampler
from sgl_nvidia_mega.deepseek_v41.sm103 import lm_head_bf16 as lh


def _weight(n=256, k=512):
    torch.manual_seed(0)
    return (torch.randn(n, k) * 0.02).to(torch.bfloat16)


def test_slot_is_default_on_draft_slot_and_not_measurement_only():
    assert "draft_lm_head_bf16" in runtime.DEFAULT_ON_SLOTS
    assert "draft_lm_head_bf16" in runtime.SHIPPED_SLOTS
    assert "draft_lm_head_bf16" in runtime.DRAFT_SLOTS
    assert "draft_lm_head_bf16" in runtime.NUMERICS_CHANGE_SLOTS
    assert "draft_lm_head_bf16" not in runtime.OPT_IN_SLOTS
    assert "draft_lm_head_bf16" not in plan.MEASUREMENT_ONLY_SLOTS


def test_slot_requires_draft_lm_head(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"draft_lm_head_bf16"}))
    assert any(
        "'draft_lm_head_bf16' needs slot 'draft_lm_head'" in r
        for r in runtime.slot_reasons()
    )
    monkeypatch.setattr(
        runtime,
        "SLOTS",
        frozenset({"markov", "draft_lm_head", "draft_lm_head_bf16"}),
    )
    assert not any("draft_lm_head_bf16" in r for r in runtime.slot_reasons())


def test_plan_grid_balances_tail_waves_with_noise_headroom():
    # GB300 (152 SMs, 608 slots) TP8: 505 tiles = 3*152 + 49 -> 456 full + 49*2 = 554 CTAs
    # (54 free slots >= 40 for concurrent 40-CTA _shard_noise)
    assert lh.plan_grid(16160, 5120, 152) == (554, 456, 49, 2)
    # B300 (148 SMs, 592 slots) TP8: 444 + 61*2 = 566 would leave only 26 < 40 slots,
    # so keep 505 unsplit (87 free slots for _shard_noise)
    assert lh.plan_grid(16160, 5120, 148) == (505, 505, 0, 1)
    # GB300 TP4 (1216 slots in 2 waves): 1010 tiles = 6*152 + 98 -> 912 + 98*2 = 1108 CTAs
    # (108 free slots >= 40)
    assert lh.plan_grid(32320, 5120, 152) == (1108, 912, 98, 2)
    # Small shape below one wave: no split
    assert lh.plan_grid(256, 512, 152) == (8, 8, 0, 1)


def test_unsupported_reason_checks_shapes_and_dtypes():
    w = _weight(256, 512)
    nw = torch.ones(512, dtype=torch.bfloat16)
    assert lh.unsupported_reason(w, nw) == ""
    assert "multiple of 32" in lh.unsupported_reason(_weight(48, 512))
    assert "multiple of 256" in lh.unsupported_reason(_weight(256, 384))
    assert "BF16" in lh.unsupported_reason(w.float())
    assert "BF16" in lh.unsupported_reason(w, nw.float())
    assert "K=512" in lh.unsupported_reason(w, torch.ones(256, dtype=torch.bfloat16))


def test_draft_lm_head_fuses_norm_at_1_to_8_rows_and_falls_back(monkeypatch):
    w = _weight(256, 512)
    nw = torch.ones(512, dtype=torch.bfloat16)
    norm = SimpleNamespace(weight=nw, variance_epsilon=1e-6)
    fused_calls = []

    def fake_rmsnorm_matmul(x, norm_weight, weight, *, eps=1e-6, out=None):
        fused_calls.append((x.shape[0], eps))
        rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return ((x.float() * rstd * norm_weight.float()) @ weight.float().t()).to(
            torch.bfloat16
        )

    monkeypatch.setattr(lh, "rmsnorm_matmul", fake_rmsnorm_matmul)
    monkeypatch.setattr(lh, "precompile", lambda *a, **k: None)

    head = sampler.DraftLmHead(
        SimpleNamespace(weight=w),
        low_m=True,
        pinned=True,
        bf16_fused=True,
        norm=norm,
    )
    assert head.bf16_fused
    assert head.fuses_norm(5) and head.kind(5) == "BF16 fused norm"
    assert not head.fuses_norm(10) and head.kind(10) == "low-M"

    head.tune((5, 10))
    x = torch.randn(5, 512, dtype=torch.bfloat16)
    y = head.forward_with_norm(x)
    assert y.shape == (5, 256) and fused_calls == [(5, 1e-6)]


def test_step_skips_separate_norm_when_fused(monkeypatch):
    w = _weight(256, 512)
    nw = torch.ones(512, dtype=torch.bfloat16)
    norm_called = []

    class _Norm:
        weight = nw
        variance_epsilon = 1e-6

        def __call__(self, x):
            norm_called.append(x.shape[0])
            return x

    fused_calls = []
    monkeypatch.setattr(
        lh,
        "rmsnorm_matmul",
        lambda x, norm_w, weight, *, eps=1e-6, out=None: (
            fused_calls.append(x.shape[0])
            or torch.zeros(x.shape[0], weight.shape[0], dtype=torch.bfloat16)
        ),
    )

    head = sampler.DraftLmHead(
        SimpleNamespace(weight=w),
        low_m=True,
        pinned=True,
        bf16_fused=True,
        norm=_Norm(),
    )
    lm = SimpleNamespace(
        collapse_hc_head=lambda h: h,
        stages=[SimpleNamespace(norm=_Norm())],
    )
    sampled = []
    chain = SimpleNamespace(
        tail=False,
        sample=lambda **kw: sampled.append(kw["base_logits"].shape),
    )
    step = sampler._Step(
        lm=lm,
        chain=chain,
        lm_head=head,
        bs=1,
        gamma=5,
        greedy_draft=True,
        noise=None,
        draft_tokens=torch.zeros(5, dtype=torch.int64),
        step_logits=None,
        step_temperatures=torch.ones(1, dtype=torch.float32),
    )
    step(torch.randn(5, 512, dtype=torch.bfloat16), torch.zeros(1, dtype=torch.int64))
    assert norm_called == []
    assert fused_calls == [5]
    assert sampled == [(1, 5, 256)]


def test_draft_slots_reports_draft_lm_head_bf16():
    built = SimpleNamespace(
        draft_sampler=object(),
        low_m=True,
        widths=(5,),
        _view=SimpleNamespace(model=SimpleNamespace(layers=[])),
        _bound={},
    )
    table = draft_slots.states(built, frozenset({"draft_lm_head_bf16"}))
    assert table["draft_lm_head_bf16"][0] == draft_slots.BUILT


def test_rmsnorm_matmul_matches_bf16_reference_on_cuda():
    import pytest

    if not torch.cuda.is_available():
        pytest.skip("requires SM103 CUDA device")
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (10, 3):
        pytest.skip(f"requires SM103, got sm_{major}{minor}")

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(61)
    n, k = 16160, 5120
    w = (torch.randn((n, k), device=dev, generator=gen) * 0.02).bfloat16()
    nw = (1.0 + 0.1 * torch.randn((k,), device=dev, generator=gen)).bfloat16()
    for rows in (1, 5, 8):
        x = (torch.randn((rows, k), device=dev, generator=gen) * 0.5).bfloat16()
        rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref = ((x.float() * rstd * nw.float()).bfloat16().float() @ w.float().t()).to(
            torch.bfloat16
        )
        got = lh.rmsnorm_matmul(x, nw, w, eps=1e-6)
        torch.cuda.synchronize(dev)
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
