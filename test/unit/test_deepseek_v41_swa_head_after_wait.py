# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""QKV_NORM_STORE releases its dependents at entry (SWAPAB_SWA_HEAD_AFTER_WAIT
pairing), so swap-AB gathers the window's newest tile after its PDL wait wherever the
store may run: the step routes ``swa_head_after_wait`` (``chain.stores_window_early``) on
the low-ratio prepare with kv_before_wait, at 1-8 rows of a layer whose ChainOps run the
store, and swap-AB turns it into the partial kernel's SWA_HEAD_AFTER_WAIT only with PDL and
kv_before_wait, at 16 and 8 heads alike. The kernel and the store are tested on GPU (bitwise
vs the release-fence form, and a race test) by the L0."""

import importlib
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import chain, prepare
from sgl_nvidia_mega.deepseek_v41.sm107.attention import swapab

GLUON = "sgl_nvidia_mega.deepseek_v41.sm107.attention.swapab_gluon"


class _Kernel:
    def __init__(self, calls, name):
        self.calls, self.name = calls, name

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((self.name, grid, kwargs))

        return launch


@pytest.fixture
def launches(monkeypatch):
    calls = []
    fake = ModuleType(GLUON)
    fake.partial_gluon = _Kernel(calls, "partial")
    monkeypatch.setitem(sys.modules, GLUON, fake)
    monkeypatch.setattr(swapab, "_combine", _Kernel(calls, "combine"))

    def cluster(fn, rows, args, kwargs, tiles, exchange):
        calls.append(("cluster", (rows, tiles, exchange), kwargs))

    monkeypatch.setattr(swapab, "_launch_cluster", cluster)
    return calls


def _attend(rows, heads=16, **kw):
    q = torch.zeros(rows, 1, heads, 512, dtype=torch.bfloat16)
    tail = (
        torch.zeros(4, 64, 1, 584, dtype=torch.uint8),
        torch.zeros(rows, 1, 128, dtype=torch.int32),
        torch.full((rows,), 128, dtype=torch.int32),
        torch.zeros(heads),
        torch.zeros(40, 16, 1, 584, dtype=torch.uint8),
        torch.zeros(rows, 1, 512, dtype=torch.int32),
        torch.full((rows,), 512, dtype=torch.int32),
    )
    freqs = torch.zeros(8, 64, dtype=torch.float32)
    rope = (freqs, torch.zeros(rows, dtype=torch.int64))
    return swapab.swapab_attention(
        q, *tail, max_rows=48, narrow_combine=True, q_rope=rope, **kw
    )


def _partial(calls):
    return calls[0][2]


@pytest.mark.parametrize(
    "rows, heads, extra",
    [
        (1, 16, {}),
        (6, 16, {}),
        (8, 16, {}),
        (6, 8, {}),
        (6, 8, {"cluster_merge": True}),
    ],
)
def test_the_head_after_the_wait_reaches_the_kernel_with_pdl_and_kv_before_wait(
    launches, rows, heads, extra
):
    _attend(
        rows, heads, pdl=True, kv_before_wait=True, swa_head_after_wait=True, **extra
    )
    kw = _partial(launches)
    assert kw["SWA_HEAD_AFTER_WAIT"] and kw["KV_BEFORE_WAIT"] and kw["USE_GDC"]


@pytest.mark.parametrize(
    "pdl, kv_before_wait, head",
    [(True, True, False), (True, False, True), (False, False, True)],
)
def test_elsewhere_the_window_is_gathered_as_before(
    launches, pdl, kv_before_wait, head
):
    _attend(6, pdl=pdl, kv_before_wait=kv_before_wait, swa_head_after_wait=head)
    assert "SWA_HEAD_AFTER_WAIT" not in _partial(launches)


@pytest.fixture
def store_rows(monkeypatch):
    monkeypatch.setattr(chain, "qkv_norm_store_kernel", SimpleNamespace(MAX_ROWS=8))


@pytest.mark.parametrize(
    "store, rows, want",
    [(True, 1, True), (True, 8, True), (True, 9, False), (False, 1, False)],
)
def test_the_store_runs_early_only_where_chainops_runs_it(
    store_rows, store, rows, want
):
    assert (
        chain.stores_window_early(SimpleNamespace(qkv_norm_store=store), rows) is want
    )
    assert chain.stores_window_early(SimpleNamespace(), rows) is False


@pytest.mark.parametrize(
    "kv_before_wait, store, rows, want",
    [
        (True, True, 6, True),  # the store's dependents may launch before it stores
        (True, True, 9, False),  # past the store's rows
        (True, False, 6, False),  # a layer the store does not run on
        (False, True, 6, False),  # every gather after the wait already
    ],
)
def test_the_step_routes_the_head_after_the_wait(
    store_rows, kv_before_wait, store, rows, want
):
    step_mod = importlib.import_module("sgl_nvidia_mega.deepseek_v41.attention.step")
    attn = SimpleNamespace(
        layer_id=3,
        compress_ratio=1,
        n_local_heads=16,
        indexer=object(),
        compressor=object(),
        alt_streams=None,
        use_fused_wo_a=False,
    )
    ops = SimpleNamespace(qkv_norm_store=store)
    with (
        mock.patch.object(chain, "ChainOps", lambda *a, **k: ops),
        mock.patch.object(chain, "swapab_applies", return_value=False),
    ):
        st = step_mod.AttentionStep(attn, chain_ops=True, kv_before_wait=kv_before_wait)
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
    assert seen["swa_head_after_wait"] is want
