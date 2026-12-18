# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""KV_STORE_EARLY_TRIGGER on CPU: where the chain's ``kv_to_cache`` runs QKV_NORM_STORE's
KV programs alone (6-8 rows of the fused wqkv_a output's KV columns, the radix V4 window
cache, SGLang's FP8 KV path, int32 out_loc; SGLang's store elsewhere), what the launch
gets, and the pairing: ``chain.stores_window_early`` holds at the rows where the chain
runs the launch, so the step gathers swap-AB's window head after its PDL wait on the
layers without an indexer too. The kernel is tested on GPU (bitwise vs SGLang's store,
a race test) by the L0 through these call sites."""

import importlib
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import chain, ops, prepare

PAGE = 256
STRIDE = -(-584 * PAGE // 576) * 576


def _attn(indexer=False):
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


def _view(rows, pool=None, loc_dtype=torch.int32):
    loc = torch.arange(rows, dtype=loc_dtype)
    return SimpleNamespace(kv_pool=pool or _Pool(), swa_out_cache_loc=lambda fb: loc)


@pytest.fixture
def kernel(monkeypatch):
    """The sm107 kernel module and SGLang's store, faked: launches recorded."""
    calls = []

    def launch(kv, kv_w, kv_eps, freqs, pos, loc, cache, page):
        calls.append(
            ("mega", kv.shape, kv.data_ptr(), freqs.shape, loc, cache.data_ptr(), page)
        )

    fake = SimpleNamespace(
        MAX_ROWS=8,
        KV_DIM=512,
        page_stride=lambda page: -(-584 * page // 576) * 576,
        kv_store_fp8=launch,
    )
    monkeypatch.setattr(chain, "qkv_norm_store_kernel", fake)
    monkeypatch.setattr(
        chain, "swapab", SimpleNamespace(LAYOUT=SimpleNamespace(bytes_per_token=584))
    )
    monkeypatch.setattr(chain, "kv_store_applies", lambda attn: True)
    monkeypatch.setattr(chain, "qkv_norm_store_applies", lambda attn: False)
    monkeypatch.setattr(chain, "wq_b_ll_applies", lambda attn: True)
    monkeypatch.setattr(chain, "qkv_a_ll_applies", lambda attn: False)
    monkeypatch.setattr(chain, "index_q_mxfp8_applies", lambda attn: False)
    monkeypatch.setattr(
        ops, "kv_to_cache", lambda *a: calls.append(("sglang", a[-1] is not None))
    )
    return calls


def _ops(attn, flag=True):
    return chain.ChainOps(attn, rope_in_attention=True, kv_store=flag)


@pytest.mark.parametrize("rows", [6, 7, 8])
@pytest.mark.parametrize("indexer", [False, True])
def test_the_store_runs_as_the_mega_launch(kernel, rows, indexer):
    attn = _attn(indexer)
    view = _view(rows)
    cops = _ops(attn)
    assert cops.kv_store and cops.kv_to_cache == cops.store_kv
    qkv_a = torch.zeros(rows, 1792).bfloat16()
    pos = torch.zeros(rows, dtype=torch.int64)
    cops.kv_to_cache(attn, None, pos, None, view, qkv_a)
    assert len(kernel) == 1
    name, shape, ptr, freqs, loc, cache, page = kernel[0]
    # the KV columns of the fused output, in place
    assert name == "mega" and shape == (rows, 512)
    assert ptr == qkv_a.data_ptr() + 1280 * qkv_a.element_size()
    assert freqs == (64, 64) and torch.equal(loc, torch.arange(rows, dtype=torch.int32))
    assert cache == view.kv_pool.cache.data_ptr() and page == PAGE


@pytest.mark.parametrize(
    "case",
    [
        "uniform_fp8",
        "request_window",
        "layout",
        "bf16_source",
        "stride",
        "unfused",
        "loc_int64",
        "rows",
        "few_rows",
    ],
)
def test_it_declines_to_sglangs_store(kernel, case):
    from sglang.srt.environ import envs

    attn, rows = _attn(), {"rows": 9, "few_rows": 5}.get(case, 6)
    pool = _Pool(
        uniform_fp8=case == "uniform_fp8",
        request_window=object() if case == "request_window" else None,
        width=656 if case == "layout" else 584,
    )
    if case == "stride":
        pool.cache = torch.zeros(4, STRIDE + 64, dtype=torch.uint8)
    view = _view(rows, pool, torch.int64 if case == "loc_int64" else torch.int32)
    qkv_a = None if case == "unfused" else torch.zeros(rows, 1792).bfloat16()
    with mock.patch.object(
        envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE,
        "get",
        return_value=case == "bf16_source",
    ):
        _ops(attn).kv_to_cache(attn, None, torch.zeros(rows), None, view, qkv_a)
    assert kernel == [("sglang", qkv_a is not None)]


@pytest.mark.parametrize("flag, applies", [(False, True), (True, False)])
def test_off_the_chain_keeps_sglangs_store(kernel, monkeypatch, flag, applies):
    monkeypatch.setattr(chain, "kv_store_applies", lambda attn: applies)
    cops = _ops(_attn(), flag=flag)
    assert not cops.kv_store
    cops.kv_to_cache(None, None, None, None, None, None)
    assert kernel == [("sglang", False)]


@pytest.fixture
def store_rows(monkeypatch):
    monkeypatch.setattr(chain, "qkv_norm_store_kernel", SimpleNamespace(MAX_ROWS=8))


@pytest.mark.parametrize(
    "rows, want",
    [(1, False), (5, False), (6, True), (8, True), (9, False), (48, False)],
)
def test_the_window_lands_early_where_the_launch_runs(store_rows, rows, want):
    assert chain.stores_window_early(SimpleNamespace(kv_store=True), rows) is want
    assert chain.stores_window_early(SimpleNamespace(kv_store=False), rows) is False
    assert chain.stores_window_early(SimpleNamespace(), rows) is False
    # QKV_NORM_STORE (the indexer layers) at every row up to 8
    both = SimpleNamespace(kv_store=True, qkv_norm_store=True)
    assert chain.stores_window_early(both, rows) is (rows <= 8)


@pytest.mark.parametrize(
    "kv_before_wait, store, rows, want",
    [
        (True, True, 6, True),  # the store's dependents may launch before it stores
        (True, True, 4, False),  # below the launch's rows: SGLang's store
        (True, True, 12, False),  # past the launch's rows: SGLang's store
        (True, False, 6, False),  # SGLang's store: released after it loads
        (False, True, 6, False),  # every gather after the wait already
    ],
)
def test_the_step_routes_the_head_after_the_wait_without_an_indexer(
    store_rows, kv_before_wait, store, rows, want
):
    step_mod = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention.step")
    attn = SimpleNamespace(
        layer_id=10,
        compress_ratio=1,
        n_local_heads=16,
        indexer=None,
        compressor=None,
        alt_streams=None,
        use_fused_wo_a=False,
    )
    built = []
    cops = SimpleNamespace(kv_store=store)
    with (
        mock.patch.object(chain, "ChainOps", lambda *a, **k: built.append(k) or cops),
        mock.patch.object(chain, "swapab_applies", return_value=False),
    ):
        st = step_mod.AttentionStep(attn, chain_ops=True, kv_before_wait=kv_before_wait)
    assert [k["kv_store"] for k in built] == [True, True]
    seen = {}

    class Stop(Exception):
        pass

    def sparse_decode(*a, **kw):
        seen.update(kw)
        raise Stop

    attn.maybe_use_decode_attn_tp = lambda fb: nullcontext()
    view = SimpleNamespace(kv_pool=SimpleNamespace(uniform_fp8=False))
    with (
        mock.patch.object(prepare, "low_ratio", return_value="q"),
        mock.patch.object(st, "takes_swapab", return_value=True),
        mock.patch.object(
            st, "_prepare_path", side_effect=lambda *a: prepare.low_ratio
        ),
        mock.patch.object(chain, "sparse_decode", side_effect=sparse_decode),
        pytest.raises(Stop),
    ):
        st.run(torch.zeros(rows, 4), None, None, view=view)
    assert seen["kv_before_wait"] is kv_before_wait
    assert seen["extra_after_wait"] is False
    assert seen["swa_head_after_wait"] is want
