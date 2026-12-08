# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot attn_compressor_fast on CPU: gating, reason checks, and fallback dispatch."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sgl_nvidia_mega.deepseek_v41 import runtime
from sgl_nvidia_mega.deepseek_v41.attention import compressor, prepare

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_deepseek_v41_attention_indexer import _fb, _Stream  # noqa: E402

sys.path.pop(0)


def test_the_slot_runs_by_default_and_is_labelled_numerics_change():
    assert "attn_compressor_fast" in runtime.DEFAULT_ON_SLOTS
    assert "attn_compressor_fast" in runtime.SHIPPED_SLOTS
    assert "attn_compressor_fast" in runtime.NUMERICS_CHANGE_SLOTS


def test_the_slot_needs_attn(monkeypatch):
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"attn_compressor_fast"}))
    reasons = runtime.slot_reasons()
    assert any("needs slot 'attn'" in r for r in reasons), reasons
    monkeypatch.setattr(runtime, "SLOTS", frozenset({"attn", "attn_compressor_fast"}))
    assert runtime.slot_reasons() == []


def test_compressor_reason_checks():
    w_ok = SimpleNamespace(
        bias=None, weight=torch.empty(1024, 5120, dtype=torch.bfloat16)
    )
    comp_c2 = SimpleNamespace(
        use_fused_compress=True, use_fused_gate=True, wkv_gate=w_ok
    )
    comp_c1 = SimpleNamespace(use_fused_compress=True, use_fused_gate=False, wkv=w_ok)
    assert compressor.reason(SimpleNamespace(compressor=None, compress_ratio=2)) != ""
    assert (
        compressor.reason(SimpleNamespace(compressor=comp_c2, compress_ratio=4)) != ""
    )
    assert (
        compressor.reason(SimpleNamespace(compressor=comp_c2, compress_ratio=2)) == ""
    )
    assert (
        compressor.reason(SimpleNamespace(compressor=comp_c1, compress_ratio=1)) == ""
    )
    w_bias = SimpleNamespace(bias=torch.zeros(1024), weight=w_ok.weight)
    assert (
        compressor.reason(
            SimpleNamespace(
                compressor=SimpleNamespace(
                    use_fused_compress=True, use_fused_gate=True, wkv_gate=w_bias
                ),
                compress_ratio=2,
            )
        )
        != ""
    )


def _run_low_ratio(handled: bool):
    log = []
    current = _Stream("main", log)
    streams = [_Stream(n, log) for n in ("kv", "query", "sources")]
    attn = SimpleNamespace(
        alt_streams=streams,
        compressor=object(),
        indexer=SimpleNamespace(),
        fuse_wqa_wkv=False,
        compress_ratio=2,
    )
    stream_of = {"cur": current}
    fast = SimpleNamespace(
        run=lambda *a: log.append(("fast", stream_of["cur"].name)) or handled
    )
    q_ops = SimpleNamespace(
        compressor_stream=_Stream("hi", log),
        compressor=fast,
        compute_q_a=lambda attn, x, qkv_a: log.append("q_a") or ("q_lora", "q"),
        compute_q_b=lambda *a: log.append("q_b") or "q",
        index_q_input=lambda attn, q_lora, q: "index_input",
        kv_to_cache=lambda *a: log.append("kv"),
    )
    view = SimpleNamespace(
        metadata=SimpleNamespace(),
        low_ratio_sources=lambda **kw: log.append(
            (
                "sglang_compressor" if not kw.get("run_indexer", True) else "indexer",
                stream_of["cur"].name,
            )
        ),
    )

    def stream_ctx(s):
        prev = stream_of["cur"]
        stream_of["cur"] = s

        class Ctx:
            def __enter__(self):
                return s

            def __exit__(self, *a):
                stream_of["cur"] = prev

        return Ctx()

    with (
        mock.patch.object(torch.cuda, "current_stream", lambda: stream_of["cur"]),
        mock.patch.object(torch.cuda, "stream", stream_ctx),
    ):
        prepare.low_ratio(
            attn, torch.zeros(6, 4), torch.zeros(6), _fb(), view, None, None, q_ops
        )
    return log


def test_prepare_low_ratio_uses_fast_compressor_and_falls_back_when_declined():
    log_fast = _run_low_ratio(True)
    assert ("fast", "hi") in log_fast
    assert ("sglang_compressor", "hi") not in log_fast
    assert ("indexer", "sources") in log_fast

    log_fallback = _run_low_ratio(False)
    assert ("fast", "hi") in log_fallback
    assert ("sglang_compressor", "hi") in log_fallback
    assert ("indexer", "sources") in log_fallback
