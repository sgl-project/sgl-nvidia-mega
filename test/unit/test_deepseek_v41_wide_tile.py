# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The low-latency MXFP8 GEMM's wide tile on CPU: which (shape, rows) have a tactic
(Rubin TP4's wq_b and wo_b at 9-48 rows, none at TP8's shapes), and where the chain
takes it: wq_b's norm writes plain 128x4 scales for it on layers without an indexer,
and wo_b's TP-partial runs on it where hop A does not publish."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.attention import chain, ops
from sgl_nvidia_mega.deepseek_v41.sm107 import mxfp8_ll as ll107

WQ_B, WO_B = (8192, 1280), (5120, 2048)
TP8_WQ_B, TP8_WO_B = (4096, 1280), (5120, 1024)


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


def test_tp4_wq_b_and_wo_b_have_a_tactic_at_9_to_48_rows_only(rubin):
    for shape in (WQ_B, WO_B):
        w = _weight(shape)
        assert all(ll107.wide_tactic(w, r) is not None for r in range(9, 49))
        assert ll107.wide_tactic(w, 8) is None and ll107.wide_tactic(w, 49) is None


@pytest.mark.parametrize("shape", [TP8_WQ_B, TP8_WO_B])
def test_tp8_shapes_keep_their_kernels(rubin, shape):
    assert all(ll107.wide_tactic(_weight(shape), r) is None for r in range(1, 65))


def test_the_wide_tactics_keep_the_row_tile_pins_k_split():
    # the K split sets each output's K order: the same split is bitwise
    for (sm, n, k, tile), tactic in ll107.WIDE_TILE_TACTICS.items():
        if (n, k) in (WQ_B, WO_B):
            pin = ll107.BUCKET_TACTICS[(sm, n, k, ll107.row_bucket(tile))]
            assert tactic[3] == pin[3], (n, k, tile)


def _attn(indexer=None):
    attn = SimpleNamespace(indexer=indexer, layer_id=0, n_local_heads=16, head_dim=512)
    attn.q_norm = SimpleNamespace(weight="g", variance_epsilon=1e-6)
    attn.wq_b = SimpleNamespace(weight="w", weight_scale_inv_swizzled="w_sf")
    return attn


@pytest.mark.parametrize(
    "rows, indexer, wide", [(12, None, True), (48, None, True), (12, "idx", False)]
)
def test_wq_b_takes_the_wide_tile_on_plain_scales_without_an_indexer(
    monkeypatch, rows, indexer, wide
):
    attn = _attn(indexer)
    monkeypatch.setattr(chain, "wq_b_ll_applies", lambda a: True)
    monkeypatch.setattr(chain, "wide_tactic", lambda linear, r: (128, 10, 1, 1))
    cops = chain.ChainOps.__new__(chain.ChainOps)
    cops.wq_b_ll, cops.rope_in_attention = True, True
    norm = mock.Mock(return_value=("y", "q", "sf"))
    with mock.patch.object(chain.q_norm_quant, "rmsnorm_mxfp8", norm):
        _, q = cops.normalize_q_lora(attn, torch.zeros(rows, 4))
    # the plugin indexer's wq_b reads the row-tile quant on indexer layers
    assert norm.call_args.kwargs["row_tiles"] is not wide
    assert q == chain.Mxfp8Rows("q", "sf", wide)
    out = torch.zeros(rows, 16 * 512)
    with (
        mock.patch.object(chain.mxfp8_ll, "linear_wide", create=True) as lw,
        mock.patch.object(chain.mxfp8_ll, "linear") as ll,
    ):
        (lw if wide else ll).return_value = out
        cops.compute_q_b(attn, q, None, None)
    assert lw.called is wide and ll.called is not wide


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
