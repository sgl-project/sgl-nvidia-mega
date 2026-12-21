# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot attn_compressor_fast on CPU: gating, reason checks, LowRatioCompressorOps
hooks, and prepare.low_ratio dispatch."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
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


def _run_low_ratio(fast_compressor):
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
    q_ops = SimpleNamespace(
        compressor_stream=_Stream("hi", log),
        compressor=fast_compressor,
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
                kw.get("compressor_ops"),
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


def test_prepare_low_ratio_forwards_compressor_ops_to_sglang_binding():
    fast = object()
    log_fast = _run_low_ratio(fast)
    assert ("sglang_compressor", "hi", fast) in log_fast
    assert ("indexer", "sources", None) in log_fast

    log_stock = _run_low_ratio(None)
    assert ("sglang_compressor", "hi", None) in log_stock
    assert ("indexer", "sources", None) in log_stock


def test_project_declines_out_of_range_or_non_bf16():
    layer = SimpleNamespace(
        compress_ratio=2,
        compressor=SimpleNamespace(
            wkv_gate=SimpleNamespace(weight=torch.empty(1024, 16, dtype=torch.bfloat16))
        ),
    )
    assert (
        compressor.StepCompressor.project(
            layer, torch.empty(0, 16, dtype=torch.bfloat16)
        )
        is None
    )
    assert (
        compressor.StepCompressor.project(
            layer, torch.empty(compressor.MAX_ROWS + 1, 16, dtype=torch.bfloat16)
        )
        is None
    )
    assert (
        compressor.StepCompressor.project(
            layer, torch.empty(6, 16, dtype=torch.float32)
        )
        is None
    )
    non_contig = torch.empty(12, 16, dtype=torch.bfloat16)[::2]
    assert compressor.StepCompressor.project(layer, non_contig) is None


def test_fused_compress_index_k_supports_and_layout_id():
    from sgl_nvidia_mega.deepseek_v41.sm103.attention import (
        fused_compress_index_k as fci,
    )

    assert fci.layout_id("v41_new") == fci.LAYOUT_V41_NEW
    assert fci.layout_id("V41_FP4_NEW") == fci.LAYOUT_V41_FP4_NEW
    assert fci.layout_id("uniform_fp8") == -1
    assert fci.supports(6, (128, 512), 2, 128, "v41_fp4_new")
    assert fci.supports(6, (128, 512), 1, 256, fci.LAYOUT_V41_NEW)
    assert not fci.supports(0, (128, 512), 2, 128, "v41_fp4_new")
    assert not fci.supports(6, (128, 512), 4, 128, "v41_fp4_new")
    assert not fci.supports(6, (128, 512), 2, 96, "v41_fp4_new")
    assert not fci.supports(6, (128, 512), 2, 128, "uniform_fp8")


def test_prepare_low_ratio_index_q_first_stream_placement():
    from sgl_nvidia_mega.deepseek_v41.attention import chain, indexer

    def run(with_compressor: bool):
        log = []
        current = _Stream("main", log)
        current.record_event = lambda: "evt"
        streams = [_Stream(n, log) for n in ("kv", "query", "sources")]
        hi = _Stream("hi", log)
        attn = SimpleNamespace(
            alt_streams=streams,
            compressor=object() if with_compressor else None,
            indexer=SimpleNamespace(
                wq_b=SimpleNamespace(weight="w", weight_scale_inv_swizzled="ws")
            ),
            fuse_wqa_wkv=False,
            compress_ratio=2,
        )
        stream_of = {"cur": current}
        plugin = SimpleNamespace(
            check=False,
            serves=lambda *a: True,
            head_weights=lambda *a: log.append(("hw", stream_of["cur"].name)) or "hw",
            pack=lambda *a: (
                log.append(("pack", stream_of["cur"].name))
                or indexer.Query(torch.zeros(1), torch.zeros(1), torch.zeros(1))
            ),
            topk=lambda *a: log.append(("topk", stream_of["cur"].name)),
            query_early=lambda *a: False,
        )
        fast = object()
        q_ops = SimpleNamespace(
            compressor_stream=hi,
            compressor=fast,
            indexer=plugin,
            wq_b_ll=True,
            index_q_first=True,
            compute_q_a=lambda *a: (
                "q_lora",
                chain.Mxfp8Rows(torch.zeros(6, 4), torch.zeros(4)),
            ),
            index_q_b=lambda *a: ("raw", "q_for_wqb"),
            compute_q_b=lambda *a: torch.zeros(1),
            kv_to_cache=lambda *a: log.append(("kv", stream_of["cur"].name)),
        )
        view = SimpleNamespace(
            metadata=SimpleNamespace(),
            low_ratio_sources=lambda **kw: log.append(
                ("comp", stream_of["cur"].name, kw.get("compressor_ops"))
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
            mock.patch.object(torch.Tensor, "record_stream", lambda self, s: None),
            mock.patch.object(
                indexer, "request_rows", lambda view, fb, rows: (torch.zeros(6), None)
            ),
        ):
            prepare.low_ratio(
                attn, torch.zeros(6, 4), torch.zeros(6), _fb(), view, None, None, q_ops
            )
        return log, fast

    log_with, fast = run(with_compressor=True)
    assert ("comp", "hi", fast) in log_with
    assert ("topk", "hi") in log_with
    assert ("wait", "sources", "hi") not in log_with

    log_without, _ = run(with_compressor=False)
    assert ("topk", "main") in log_without
    assert ("wait", "sources", "main") not in log_without
    assert ("wait", "main", "sources") not in log_without


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SM103 CUDA device")
def test_step_compressor_build_check_on_cuda():
    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (10, 3):
        pytest.skip(f"requires SM103, got sm_{major}{minor}")
    compressor.StepCompressor(torch.cuda.current_device())


def test_step_compressor_builds_for_sglang_index_page_size(monkeypatch, caplog):
    seen = {}
    monkeypatch.setattr(compressor, "_index_k_page_size", lambda: 64)
    monkeypatch.setattr(
        compressor.fused_index_k,
        "precompile",
        lambda dev, *, page_size, ratios: seen.update(
            ik_dev=dev, ik_page_size=page_size, ik_ratios=ratios
        ),
    )
    monkeypatch.setattr(
        compressor.fused_compress_index_k,
        "precompile",
        lambda dev, *, ratios: seen.update(fci_dev=dev, fci_ratios=ratios),
    )
    monkeypatch.setattr(
        compressor.StepCompressor,
        "check",
        staticmethod(
            lambda dev, *, page_size: seen.update(
                check_dev=dev, check_page_size=page_size
            )
        ),
    )
    with caplog.at_level("INFO", logger=compressor.logger.name):
        sc = compressor.StepCompressor(0)
    assert sc.page_size == 64
    assert seen == {
        "ik_dev": 0,
        "ik_page_size": 64,
        "ik_ratios": (1, 2),
        "fci_dev": 0,
        "fci_ratios": (1, 2),
        "check_dev": 0,
        "check_page_size": 64,
    }
    assert any("page_size=64" in r.message for r in caplog.records)


def test_unloaded_fused_kernels_decline_even_outside_capture(monkeypatch):
    indexer = SimpleNamespace(
        wk=SimpleNamespace(
            bias=None, weight=torch.empty(128, 512, dtype=torch.bfloat16)
        ),
        k_norm=SimpleNamespace(
            weight=SimpleNamespace(data=torch.ones(128, dtype=torch.bfloat16)),
            eps=1e-6,
        ),
    )
    comp = SimpleNamespace(
        norm=SimpleNamespace(
            weight=SimpleNamespace(data=torch.ones(512, dtype=torch.bfloat16)),
            eps=1e-6,
        ),
    )
    layer = SimpleNamespace(compress_ratio=2, compressor=comp, indexer=indexer)

    monkeypatch.setattr(compressor.fused_index_k, "is_loaded", lambda *a: False)
    monkeypatch.setattr(
        compressor.fused_index_k,
        "fused_index_k",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not compile")),
    )
    assert not compressor.StepCompressor.fused_index_k(
        layer=layer,
        latent=torch.empty(6, 512, dtype=torch.bfloat16),
        freqs_cis=torch.empty(16, 64, dtype=torch.float32),
        pos=torch.arange(6, dtype=torch.int64),
        out_loc=torch.arange(6, dtype=torch.int64),
        index_k_cache=torch.empty(2, 64 * 68, dtype=torch.uint8),
    )

    monkeypatch.setattr(
        compressor.fused_compress_index_k, "is_loaded", lambda *a: False
    )
    monkeypatch.setattr(
        compressor.fused_compress_index_k,
        "fused_compress_index_k",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not compile")),
    )
    assert not compressor.StepCompressor.fused_compress_and_index_k(
        layer=layer,
        projected=torch.empty(6, 1024, dtype=torch.float32),
        freqs_cis=torch.empty(16, 64, dtype=torch.float32),
        pos=torch.arange(6, dtype=torch.int64),
        req=torch.zeros(6, dtype=torch.int64),
        raw_out_loc=torch.arange(6, dtype=torch.int64),
        out_loc=torch.arange(6, dtype=torch.int64),
        kv_cache=torch.empty(2, 128 * 528, dtype=torch.uint8),
        index_k_cache=torch.empty(2, 64 * 68, dtype=torch.uint8),
        page_size=128,
        kv_layout="v41_new",
        kv_score=torch.empty(8, 1024, dtype=torch.float32),
        ring_size=8,
        draft_len=6,
    )
