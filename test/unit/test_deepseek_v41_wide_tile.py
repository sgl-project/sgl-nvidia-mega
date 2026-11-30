# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The low-latency MXFP8 GEMM's wide tile on CPU: which (shape, rows) have a tactic
(Rubin TP4's wq_b, wo_b and indexer wq_b at 9-48 rows, none at TP8's wo_b), and where
the chain takes it: wq_b's norm writes plain 128x4 scales for it where the layer's
indexer wq_b (which reads the same quant) has the tile too and attention TP8's wq_b
keeps its own pins, wo_b's TP-partial runs on it where hop A does not publish, and
attention TP4's wqkv_a reads hop B's plain rows on it where its row tiles would take
a second wave."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import chain, ops
from sgl_nvidia_mega.deepseek_v41.sm107 import mxfp8_ll as ll107

WQ_B, WO_B = (8192, 1280), (5120, 2048)
# TP4's indexer wq_b and attention TP8's wq_b share a shape
INDEX_WQ_B = TP8_WQ_B = (4096, 1280)
TP8_WO_B = (5120, 1024)


def _weight(shape):
    return SimpleNamespace(shape=shape, device=SimpleNamespace(index=0))


@pytest.fixture
def rubin(monkeypatch):
    monkeypatch.setattr(ll107, "supported", lambda: True)
    monkeypatch.setattr(ll107, "_sm_version", lambda index: 107)


@pytest.mark.parametrize(
    "rows, tile", [(9, 16), (16, 16), (17, 24), (25, 32), (48, 48)]
)
def test_the_tile_is_the_rows_rounded_up_to_8_at_least_16(rows, tile):
    assert ll107.wide_tile(rows) == tile


def test_tp4_wq_b_wo_b_and_index_wq_b_have_a_tactic_at_9_to_48_rows_only(rubin):
    for shape in (WQ_B, WO_B, INDEX_WQ_B):
        w = _weight(shape)
        assert all(ll107.wide_tactic(w, r) is not None for r in range(9, 49))
        assert ll107.wide_tactic(w, 8) is None and ll107.wide_tactic(w, 49) is None


def test_tp8_wo_b_keeps_its_kernels(rubin):
    assert all(ll107.wide_tactic(_weight(TP8_WO_B), r) is None for r in range(1, 65))


def test_the_wide_tactics_keep_the_row_tile_pins_k_split():
    # the K split sets each output's K order: the same split is bitwise
    for (sm, n, k, tile), tactic in ll107.WIDE_TILE_TACTICS.items():
        pin = ll107.BUCKET_TACTICS[(sm, n, k, ll107.row_bucket(tile))]
        assert tactic[3] == pin[3], (n, k, tile)


def _attn(indexer=None, heads=16):
    attn = SimpleNamespace(
        indexer=indexer, layer_id=0, n_local_heads=heads, head_dim=512
    )
    attn.q_norm = SimpleNamespace(weight="g", variance_epsilon=1e-6)
    attn.wq_b = SimpleNamespace(weight="w", weight_scale_inv_swizzled="w_sf")
    return attn


def _indexer(wide: bool):
    weight = "iw" if wide else "narrow"
    return SimpleNamespace(
        wq_b=SimpleNamespace(weight=weight, weight_scale_inv_swizzled="iw_sf")
    )


@pytest.mark.parametrize(
    "rows, indexer, heads, wide",
    [
        (12, None, 16, True),
        (48, None, 16, True),
        (12, _indexer(True), 16, True),  # TP4 indexer layer: both wq_b take the tile
        (48, _indexer(True), 16, True),
        (12, _indexer(False), 16, False),  # the indexer wq_b has no tile: row tiles
        (12, None, 8, False),  # attention TP8's wq_b keeps its consumer pins
        (12, _indexer(True), 8, False),
    ],
)
def test_wq_b_takes_the_wide_tile_on_plain_scales(
    monkeypatch, rows, indexer, heads, wide
):
    attn = _attn(indexer, heads)
    monkeypatch.setattr(chain, "wq_b_ll_applies", lambda a: True)
    monkeypatch.setattr(
        chain,
        "wide_tactic",
        lambda linear, r: None if linear.weight == "narrow" else (128, 10, 1, 1),
    )
    cops = chain.ChainOps.__new__(chain.ChainOps)
    cops.wq_b_ll, cops.rope_in_attention = True, True
    norm = mock.Mock(return_value=("y", "q", "sf"))
    with mock.patch.object(chain.q_norm_quant, "rmsnorm_mxfp8", norm):
        _, q = cops.normalize_q_lora(attn, torch.zeros(rows, 4))
    assert norm.call_args.kwargs["row_tiles"] is not wide
    assert q == chain.Mxfp8Rows("q", "sf", wide)
    out = torch.zeros(rows, heads * 512)
    with (
        mock.patch.object(chain.mxfp8_ll, "linear_wide", create=True) as lw,
        mock.patch.object(chain.mxfp8_ll, "linear") as ll,
    ):
        (lw if wide else ll).return_value = out
        cops.compute_q_b(attn, q, None, None)
    assert lw.called is wide and ll.called is not wide


@pytest.mark.parametrize("wide", [True, False])
def test_the_index_query_reads_the_chain_quant_on_its_tile(wide):
    from sgl_nvidia_mega.deepseek_v41.attention import indexer

    attn = _attn(_indexer(True))
    q = chain.Mxfp8Rows("q", "sf", wide)
    plugin = indexer.StepIndexer.__new__(indexer.StepIndexer)
    cops = chain.ChainOps.__new__(chain.ChainOps)
    with (
        mock.patch.object(indexer.mxfp8_ll, "linear_wide", create=True) as lw,
        mock.patch.object(indexer.mxfp8_ll, "linear") as ll,
        mock.patch.object(indexer.StepIndexer, "pack", lambda self, a, out, *r: out),
    ):
        lw.return_value, ll.return_value = "wide", "rows"
        assert plugin.query(attn, q, None, None) == ("wide" if wide else "rows")
        assert (lw if wide else ll).call_args.args == ("q", "sf", "iw", "iw_sf")
        # slot attn_index_q_first: the same tile from the chain's launch
        out, _ = cops.index_q_b(attn, q, "iw", "iw_sf")
        assert out == ("wide" if wide else "rows")


def _wo_b_attn():
    return SimpleNamespace(
        attn_tp_size=4,
        wo_b=SimpleNamespace(weight="w", weight_scale_inv_swizzled="w_sf", bias=None),
    )


def _plain(rows):
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

    return Mxfp8SwizzledInput(
        torch.zeros(rows, 2048, dtype=torch.uint8), torch.zeros(128, 64)
    )


@pytest.mark.parametrize(
    "rows, publish, skip_ar, wide",
    [
        (24, None, False, True),
        (12, None, False, True),
        (8, None, False, False),  # 1-8 rows: SGLang's low-latency wo_b
        (12, "hop A", False, False),  # hop A publishes
        (24, None, True, False),  # the all-reduce is wo_b's own
    ],
)
def test_wo_b_takes_the_wide_tile_where_hop_a_does_not_publish(
    monkeypatch, rows, publish, skip_ar, wide
):
    from sglang.srt.models import deepseek_v4_mhc as mhc

    monkeypatch.setattr(chain, "wide_tactic", lambda linear, r: (128, 12, 1, 1))
    monkeypatch.setattr(
        "sglang.srt.layers.moe.utils.should_skip_mlp_all_reduce", lambda: skip_ar
    )
    attn, o = _wo_b_attn(), _plain(rows)
    with (
        mock.patch.object(chain.mxfp8_ll, "linear_wide", create=True) as lw,
        mock.patch.object(ops, "wo_b", return_value="ops") as stock,
    ):
        lw.return_value = torch.zeros(rows, 5120)
        out = chain.wo_b(attn, o, publish)
    assert lw.called is wide and stock.called is not wide
    if wide:
        assert isinstance(out, mhc.AttnOutput)
        assert lw.call_args.args[2:] == ("w", "w_sf")


WQKV_A = (1792, 5120)


@pytest.mark.parametrize(
    "sms, wide_rows",
    [(212, range(25, 33)), (216, range(25, 33)), (224, ()), (148, range(25, 33))],
)
def test_wqkv_a_takes_the_wide_tile_only_past_one_wave(
    monkeypatch, rubin, sms, wide_rows
):
    # its row tiles at 25-32 rows: 4 tiles x 14 column tiles x split K 4 = 224 CTAs
    monkeypatch.setattr(ll107, "sm_count", lambda index: sms)
    monkeypatch.setattr(
        ll107,
        "select_tactic",
        lambda sm, n, k, bucket, consumer=None: ll107.BUCKET_TACTICS[
            (sm, n, k, bucket)
        ],
    )
    w = _weight(WQKV_A)
    assert [r for r in range(9, 49) if ll107.one_wave_wide(w, r)] == list(wide_rows)


@pytest.mark.parametrize("tp, wide", [(4, True), (8, False)])
def test_only_attention_tp4_s_wqkv_a_takes_it(monkeypatch, tp, wide):
    monkeypatch.setattr(chain, "wide_tactic", lambda linear, r: (128, 8, 1, 4))
    monkeypatch.setattr(
        chain.mxfp8_ll, "one_wave_wide", lambda w, r: True, raising=False
    )
    attn = SimpleNamespace(attn_tp_size=tp, wqkv_a=SimpleNamespace(weight="w"))
    assert chain.qkv_a_wide(attn, 30) is wide
    assert chain.qkv_a_wide(attn, 30, any_tp=True)
    assert not chain.qkv_a_wide(attn, 8)


@pytest.mark.parametrize("wide", [True, False])
def test_the_chain_runs_plain_rows_past_one_wave_on_the_wide_tile(monkeypatch, wide):
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

    monkeypatch.setattr(chain, "qkv_a_wide", lambda attn, rows: wide)
    attn = SimpleNamespace(wqkv_a=mock.Mock(return_value=("sglang", None)), layer_id=0)
    attn.wqkv_a.weight, attn.wqkv_a.weight_scale_inv_swizzled = "w", "w_sf"
    cops = chain.ChainOps.__new__(chain.ChainOps)
    cops.qkv_a_ll, cops.qkv_a_bf16 = True, False
    x = Mxfp8SwizzledInput(
        torch.zeros(30, 5120, dtype=torch.uint8), torch.zeros(128, 160)
    )
    with mock.patch.object(chain.mxfp8_ll, "linear_wide", create=True) as lw:
        lw.return_value = "wide"
        assert cops.qkv_a(attn, x) == ("wide" if wide else "sglang")
    assert lw.called is wide


@pytest.mark.parametrize("wide", [True, False])
def test_hop_b_writes_plain_rows_where_the_wide_wqkv_a_reads_them(monkeypatch, wide):
    from sgl_nvidia_mega.deepseek_v41.boundary import boundaries

    monkeypatch.setattr(chain, "qkv_a_wide", lambda attn, rows: wide)
    b = boundaries.Boundaries.__new__(boundaries.Boundaries)
    b._next_layer, b.row_tile_layers = {3: 4}, frozenset({4})
    b._attn = {4: SimpleNamespace(attn_tp_size=4)}
    assert b._row_tiles(3, 30) is not wide
