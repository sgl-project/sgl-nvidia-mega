# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""QKV_NORM_STORE on CPU: where the chain engages it (1-8 rows of the fused wqkv_a output
on a layer with an indexer, the radix V4 window cache, SGLang's FP8 KV path), what the
launch gets (the layer's cache and page size, this step's out_loc and positions), and the
low-ratio prepare's order with it: no KV-store launch on the side stream, the attnE
mirror still after the store. The kernel is tested on GPU by the L0 through these call
sites."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import chain, prepare

PAGE = 256
STRIDE = -(-584 * PAGE // 576) * 576


def _attn(indexer=True):
    attn = SimpleNamespace(
        indexer=SimpleNamespace() if indexer else None,
        compressor=None,
        layer_id=3,
        compress_ratio=1,
        attn_tp_size=4,
        n_local_heads=16,
        head_dim=512,
        q_lora_rank=1280,
        fuse_wqa_wkv=True,
        eps=1e-6,
        freqs_cis=torch.polar(torch.ones(64, 32), torch.zeros(64, 32)),
    )
    attn.q_norm = SimpleNamespace(
        weight=torch.ones(1280).bfloat16(), variance_epsilon=1e-6
    )
    attn.kv_norm = SimpleNamespace(weight=torch.ones(512).bfloat16())
    return attn


class _Pool:
    def __init__(self, *, uniform_fp8=False, request_window=None, width=584):
        self.uniform_fp8, self.request_window, self.width = (
            uniform_fp8,
            request_window,
            width,
        )
        self.cache = torch.zeros(4, STRIDE, dtype=torch.uint8)

    def get_swa_key_buffer_radix(self, layer_id):
        return self.cache

    def get_swa_key_page_size(self):
        return PAGE

    def get_swa_key_bytes_per_token(self):
        return self.width


def _view(pool=None):
    return SimpleNamespace(
        kv_pool=pool or _Pool(),
        swa_out_cache_loc=lambda fb: torch.arange(8, dtype=torch.int32),
    )


@pytest.fixture
def kernel(monkeypatch):
    """The sm107 kernel module, faked: launches recorded."""
    calls = []

    def launch(qkv_a, q_rank, q_w, q_eps, kv_w, kv_eps, freqs, pos, loc, cache, page):
        calls.append((qkv_a.shape[0], freqs.shape, cache.data_ptr(), page))
        rows = qkv_a.shape[0]
        return (
            torch.zeros(rows, q_rank).bfloat16(),
            torch.zeros(rows, q_rank, dtype=torch.uint8),
            torch.zeros(q_rank // 32 * 128, dtype=torch.uint8),
        )

    fake = SimpleNamespace(
        MAX_ROWS=8,
        KV_DIM=512,
        page_stride=lambda page: -(-584 * page // 576) * 576,
        qkv_norm_store_mxfp8=launch,
    )
    monkeypatch.setattr(chain, "qkv_norm_store_kernel", fake)
    monkeypatch.setattr(
        chain, "swapab", SimpleNamespace(LAYOUT=SimpleNamespace(bytes_per_token=584))
    )
    monkeypatch.setattr(
        chain, "qkv_norm_store_applies", lambda attn: attn.indexer is not None
    )
    monkeypatch.setattr(chain, "wq_b_ll_applies", lambda attn: True)
    monkeypatch.setattr(chain, "qkv_a_ll_applies", lambda attn: False)
    monkeypatch.setattr(chain, "index_q_mxfp8_applies", lambda attn: False)
    return calls


def _ops(attn, flag=True):
    return chain.ChainOps(attn, rope_in_attention=True, qkv_norm_store=flag)


@pytest.mark.parametrize("rows", [1, 6, 8])
def test_the_norm_launch_stores_the_kv_rows(kernel, rows):
    attn, view = _attn(), _view()
    cops = _ops(attn)
    assert cops.qkv_norm_store
    out = cops.norm_and_store(
        attn, torch.zeros(rows, 1792).bfloat16(), torch.zeros(rows), None, view
    )
    assert out is not None
    y, q = out
    assert y.shape == (rows, 1280) and isinstance(q, chain.Mxfp8Rows) and not q.wide
    assert kernel == [(rows, (64, 64), view.kv_pool.cache.data_ptr(), PAGE)]


@pytest.mark.parametrize(
    "case",
    [
        "rows",
        "uniform_fp8",
        "request_window",
        "layout",
        "bf16_source",
        "no_indexer",
        "no_flag",
        "stride",
    ],
)
def test_it_declines_where_the_two_kernels_must_run(kernel, case):
    from sglang.srt.environ import envs

    attn = _attn(indexer=case != "no_indexer")
    pool = _Pool(
        uniform_fp8=case == "uniform_fp8",
        request_window=object() if case == "request_window" else None,
        width=656 if case == "layout" else 584,
    )
    if case == "stride":
        pool.cache = torch.zeros(4, STRIDE + 64, dtype=torch.uint8)
    rows = 12 if case == "rows" else 6
    cops = _ops(attn, flag=case != "no_flag")
    with mock.patch.object(
        envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE,
        "get",
        return_value=case == "bf16_source",
    ):
        out = cops.norm_and_store(
            attn,
            torch.zeros(rows, 1792).bfloat16(),
            torch.zeros(rows),
            None,
            _view(pool),
        )
    assert out is None and kernel == []


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait", self.name, other.name))


def _low_ratio(stored, log):
    current = _Stream("main", log)
    streams = [_Stream(n, log) for n in ("kv", "query", "sources")]
    attn = SimpleNamespace(
        alt_streams=streams,
        compressor=None,
        indexer=SimpleNamespace(),
        fuse_wqa_wkv=True,
        compress_ratio=1,
        layer_id=3,
    )
    rows_q = chain.Mxfp8Rows(torch.zeros(6, 4), torch.zeros(4))
    q_ops = SimpleNamespace(
        indexer=None,
        wq_b_ll=True,
        qkv_a=lambda attn, x: log.append("qkv_a") or torch.zeros(6, 1792),
        norm_and_store=lambda *a: (
            log.append("norm_and_store") or (("q_lora", rows_q) if stored else None)
        ),
        compute_q_a=lambda attn, x, qkv_a: log.append("q_a") or ("q_lora", rows_q),
        compute_q_b=lambda attn, q, *a: log.append(("q_b", q is rows_q)) or "q",
        index_q_input=lambda attn, q_lora, q: "index_input",
        kv_to_cache=lambda *a: log.append(("kv", stream_of["cur"].name)),
    )
    view = SimpleNamespace(low_ratio_sources=lambda **kw: log.append("sources"))
    stream_of = {"cur": current}

    def stream_ctx(s):
        prev = stream_of["cur"]
        stream_of["cur"] = s

        class Ctx:
            def __enter__(self):
                return s

            def __exit__(self, *a):
                stream_of["cur"] = prev

        return Ctx()

    def mirror(attn, rows, fb, view):
        log.append(("mirror", stream_of["cur"].name))

    with (
        mock.patch.object(torch.cuda, "current_stream", lambda: stream_of["cur"]),
        mock.patch.object(torch.cuda, "stream", stream_ctx),
        mock.patch.object(prepare.attnE, "after_kv_store", mirror),
    ):
        return prepare.low_ratio(
            attn, torch.zeros(6, 4), torch.zeros(6), None, view, None, None, q_ops
        )


def test_the_prepare_skips_the_side_stream_store():
    log = []
    assert _low_ratio(True, log) == "q"
    assert "q_a" not in log and not [e for e in log if e[0] == "kv"]
    assert ("q_b", True) in log
    # the mirror on the KV stream, forked after the merged launch, joined at the end
    store = log.index("norm_and_store")
    fork = log.index(("wait", "kv", "main"), store)
    assert (
        store < fork < log.index(("mirror", "kv")) < log.index(("wait", "main", "kv"))
    )


def test_a_declined_step_keeps_both_kernels():
    log = []
    _low_ratio(False, log)
    assert log.index("norm_and_store") < log.index("q_a")
    assert log.index(("kv", "kv")) < log.index(("mirror", "kv"))


def test_the_step_asks_every_chain_for_it():
    import importlib

    # the package's ``step`` is the layer function; the module by its full name
    step_mod = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention.step")
    seen = []
    attn = SimpleNamespace(
        layer_id=3,
        compress_ratio=1,
        indexer=SimpleNamespace(),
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
        step_mod.AttentionStep(attn, chain_ops=True)
    assert [k["qkv_norm_store"] for k in seen] == [True, True]
