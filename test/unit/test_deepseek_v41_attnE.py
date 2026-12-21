# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""attnE's shadow on CPU, with the sm107 kernels stubbed: what it declares to SGLang's
KV budget and allocates (what SGLang charged for the declaration), when it declines,
which rows a joining request converts, a step's mirrors and table packs, and the steps
SGLang's own forward runs (planned, then converted). The kernels are checked on GPU
against their torch references."""

import dataclasses
import types
from types import SimpleNamespace

import pytest
import torch
from sglang.kernels.plugin_kernels.nvidia.spec import (
    KvSideRowQuery,
    SupportsKvSideRows,
    SupportsPrefixReady,
)
from sglang.srt.kernel_plugins.nvidia import binding
from sglang.srt.layers.attention import deepseek_v4_backend as backend

from sgl_nvidia_mega.deepseek_v41 import arch
from sgl_nvidia_mega.deepseek_v41.attention import attnE
from sgl_nvidia_mega.deepseek_v41.runtime.executor import (
    MegakernelDecode,
    MegakernelDecodeAttnE,
)

# layer id -> compress ratio; the indexer layers (index top-k 4 here) and the layers
# with a compressor (the ratio-1/2 kv sources)
RATIOS = [0, 1, 2, 4, 1, 2, 1]
INDEXERS = {1, 2, 6}
COMPRESSORS = {1, 2, 4}
SWA_PAGE, COMP_PAGE = {"swa": 4}, {1: 2, 2: 2, 4: 2}
TOPK = 4
# the declaration applied to _view's buffers (SGLang's charge): one 512-byte row per
# window row of the ratio-1/2 layers 1, 2, 4, 5, 6 (3 pages x 4) and per compressed
# row of the ratio-1 (2 buffers x 5 pages x 2) and ratio-2 (6 pages x 2) pools
CHARGED = (5 * 3 * 4 + (5 + 5) * 2 + 6 * 2) * 512


def _query(ratio, layout="V4", paged=True, pool="dsv4"):
    return KvSideRowQuery(
        pool=pool, kv_layout=layout, paged_swa=paged, compress_ratio=ratio
    )


def _view(charged=None, layout="V4", paged=True):
    def pages(n):
        return torch.zeros(n, 8, dtype=torch.uint8)

    swa = {layer: pages(3) for layer in range(len(RATIOS))}
    # compressed storage: one buffer per kv source of ratios 1/2, per layer of ratio 4
    compressed = {1: (pages(5), pages(5)), 2: (pages(6),), 4: (pages(7),)}
    source = {0: None, 1: (1, 0), 2: (2, 0), 3: (4, 0), 4: (1, 1), 5: (2, 0), 6: (1, 1)}
    view = binding.Dsv4PoolView(
        kv_layout=layout,
        paged_swa=paged,
        sliding_window=8,
        swa_page_size=SWA_PAGE["swa"],
        swa_buffers=swa,
        compressed_page_size=COMP_PAGE,
        compressed_buffers=compressed,
        layer_source=source,
        compress_ratios=dict(enumerate(RATIOS)),
        translate_full_to_swa=lambda locs: locs + 1000,
        side_bytes_charged=0,
    )
    if charged is None:
        charged = CHARGED if attnE.side_row_bytes(_query(1, layout, paged))[0] else 0
    return binding.PreparationView(
        dsv4=dataclasses.replace(view, side_bytes_charged=charged)
    )


def _lm():
    layers = []
    for layer_id, ratio in enumerate(RATIOS):
        attn = SimpleNamespace(
            layer_id=layer_id,
            compress_ratio=ratio,
            indexer=SimpleNamespace(index_topk=TOPK) if layer_id in INDEXERS else None,
            compressor=object() if layer_id in COMPRESSORS else None,
            freqs_cis=torch.polar(torch.ones(16, 32), torch.rand(16, 32)),
            softmax_scale=0.125,
        )
        layers.append(SimpleNamespace(self_attn=attn))
    return SimpleNamespace(model=SimpleNamespace(layers=layers))


def _built():
    built = MegakernelDecodeAttnE.__new__(MegakernelDecodeAttnE)
    built.lm = _lm()
    built.widths = (6, 12, 18, 24)
    return built


class _Ops(types.ModuleType):
    """sm107 attention.attnE_shadow, recorded."""

    def __init__(self):
        super().__init__("attnE_shadow")
        self.calls = []
        self.AttnEInputs = SimpleNamespace

    def cos_sin_table(self, freqs):
        return torch.cat([freqs[:, 0::2], freqs[:, 1::2]], dim=1)

    def convert_v4_rows(self, buf, page_size, slots, copy, *, slot_div=1, pdl=False):
        self.calls.append(("convert", id(copy), slots.tolist(), slot_div, pdl))

    def pack_table(self, swa, swa_len, extra, extra_len, table, lens, *, pdl=False):
        self.calls.append(("pack", table.shape[0], pdl))


@pytest.fixture
def ops(monkeypatch):
    stub = _Ops()
    monkeypatch.setattr(arch, "kernel_module", lambda path: stub)
    monkeypatch.setattr(attnE, "_shadow", None)
    monkeypatch.setattr(attnE, "_off", None)
    monkeypatch.setattr(attnE, "_captured_serving", False)
    return stub


def test_the_declaration_is_one_row_per_ratio_1_2_row_on_paged_v4():
    assert attnE.side_row_bytes(_query(1)) == (512, 512)
    assert attnE.side_row_bytes(_query(2)) == (512, 512)
    for query in (
        _query(0),
        _query(4),
        _query(128),
        _query(1, layout="V41"),
        _query(1, paged=False),
        _query(1, pool="other"),
    ):
        assert attnE.side_row_bytes(query) == (0, 0)


def test_only_the_attnE_build_offers_side_rows_and_prefix_ready():
    built = _built()
    assert isinstance(built, SupportsKvSideRows) and isinstance(
        built, SupportsPrefixReady
    )
    plain = MegakernelDecode.__new__(MegakernelDecode)
    assert not isinstance(plain, SupportsKvSideRows)
    assert not isinstance(plain, SupportsPrefixReady)


def test_prepare_allocates_exactly_what_sglang_charged(ops):
    view = _view()
    built = _built()
    built.prepare_side_rows(view)
    assert built.kv_side_bytes_allocated == view.dsv4.side_bytes_charged == CHARGED
    shadow = attnE._shadow
    assert sorted(shadow.swa) == [1, 2, 4, 5, 6]
    assert sorted(shadow.compressed) == [(1, 0), (1, 1), (2, 0)]
    assert shadow.index_source == {1: 1, 2: 2, 4: 1, 5: 2, 6: 6}
    assert shadow.table.shape == (attnE.TABLE_ROWS, attnE.SWA_COLUMNS + TOPK)
    # a recapture's prepare keeps the shadow
    built.prepare_side_rows(view)
    assert attnE._shadow is shadow
    assert attnE.span() == (attnE.MIN_ROWS, attnE.MAX_ROWS)


@pytest.mark.parametrize("layout,paged", [("V41", True), ("V4", False)])
def test_a_pool_without_side_rows_declines(ops, layout, paged):
    built = _built()
    view = _view(layout=layout, paged=paged)
    assert view.dsv4.side_bytes_charged == 0
    built.prepare_side_rows(view)
    assert attnE._shadow is None and built.kv_side_bytes_allocated == 0
    assert attnE.span() is None
    attnE.prefix_ready([0], [5], torch.zeros(1, 8, dtype=torch.int32))
    assert ops.calls == []


def test_a_joining_request_converts_its_compressed_groups_and_last_window(ops):
    _built().prepare_side_rows(_view())
    shadow = attnE._shadow
    ops.calls.clear()
    req_to_token = torch.arange(3 * 40, dtype=torch.int64).view(3, 40)
    attnE.prefix_ready([2, 0], [30, 5], req_to_token)
    by_copy = {}
    for _, copy, slots, slot_div, pdl in ops.calls:
        by_copy[copy] = (slots, slot_div)
        assert not pdl
    ratio1 = req_to_token[2, 0:30:1].tolist() + req_to_token[0, 0:5:1].tolist()
    ratio2 = req_to_token[2, 1:30:2].tolist() + req_to_token[0, 1:5:2].tolist()
    span = 8 + attnE.JOIN_WINDOW_EXTRA
    window = req_to_token[2, 30 - span : 30].tolist() + req_to_token[0, 0:5].tolist()
    for key, (_, copy) in shadow.compressed.items():
        assert by_copy[id(copy)] == ((ratio1, 1) if key[0] == 1 else (ratio2, 2))
    for _, copy in shadow.swa.values():
        assert by_copy[id(copy)] == ([w + 1000 for w in window], 1)
    assert len(ops.calls) == len(shadow.compressed) + len(shadow.swa)


class _Metadata:
    def __init__(self, rows):
        self.swa_page_indices = torch.zeros(rows, 128, dtype=torch.int32)
        self.swa_topk_lengths = torch.zeros(rows, dtype=torch.int32)
        self.c1_out_loc = torch.arange(rows, dtype=torch.int32)
        self.c2_out_loc = torch.arange(rows, dtype=torch.int32) + 100

    def sparse_page_indices(self, ratio):
        return torch.zeros(self.c1_out_loc.shape[0], TOPK, dtype=torch.int32)

    def sparse_topk_lengths(self, ratio):
        return torch.zeros(self.c1_out_loc.shape[0], dtype=torch.int32)


def _step(rows):
    fb = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: False, is_target_verify=lambda: True
        )
    )
    view = SimpleNamespace(
        metadata=SimpleNamespace(core_attn_metadata=_Metadata(rows)),
        swa_out_cache_loc=lambda fb: torch.arange(rows, dtype=torch.int32) + 500,
    )
    return fb, view


@pytest.mark.parametrize("rows", [6, 24])
def test_a_step_mirrors_every_write_and_packs_where_the_index_run_changes(
    ops, monkeypatch, rows
):
    monkeypatch.setattr(backend, "DSV4AttnMetadata", _Metadata)
    built = _built()
    built.prepare_side_rows(_view())
    shadow = attnE._shadow
    attn = {a.self_attn.layer_id: a.self_attn for a in built.lm.model.layers}
    fb, view = _step(rows)
    served = attnE.MIN_ROWS <= rows <= attnE.MAX_ROWS
    for _ in range(2):  # two forwards: the bookkeeping restarts at the first layer
        ops.calls.clear()
        got = {}
        for layer_id in sorted(attn):
            a = attn[layer_id]
            attnE.after_kv_store(a, rows, fb, view)
            if a.compressor is not None or a.indexer is not None:
                attnE.after_sources(a, rows, fb, view)
            got[layer_id] = attnE.inputs(a, rows, fb, view)
        converts = [c for c in ops.calls if c[0] == "convert"]
        packs = [c for c in ops.calls if c[0] == "pack"]
        # every ratio-1/2 layer's window rows; the compressed rows of its kv sources
        swa_copies = {id(c) for _, c in shadow.swa.values()}
        assert sum(c[1] in swa_copies for c in converts) == len(shadow.swa)
        assert len(converts) - len(shadow.swa) == len(COMPRESSORS & set(shadow.swa))
        assert all(c[4] == attnE.PDL for c in converts)  # all on the side streams
        # at attnE's rows, a pack where the layer order enters another index run
        # (layers 1, 2, 4, 5, 6 read the runs of 1, 2, 1, 2, 6); none outside them
        assert len(packs) == (5 if served else 0)
        for layer_id in (0, 3):
            assert got[layer_id] is None
        for layer_id in shadow.swa:
            assert (got[layer_id] is not None) == served
        if served:
            inputs = got[4]
            assert inputs.swa_shadow is shadow.swa[4][1]
            assert inputs.comp_shadow is shadow.compressed[(1, 1)][1]
            assert inputs.table.shape[0] == rows and inputs.softmax_scale == 0.125


def test_inputs_mirror_what_no_side_stream_did(ops, monkeypatch):
    monkeypatch.setattr(backend, "DSV4AttnMetadata", _Metadata)
    built = _built()
    built.prepare_side_rows(_view())
    a = built.lm.model.layers[1].self_attn
    fb, view = _step(16)
    ops.calls.clear()
    assert attnE.inputs(a, 16, fb, view) is not None
    converts = [c for c in ops.calls if c[0] == "convert"]
    # the window and compressed rows, on the main stream (no PDL), then the pack
    assert [c[4] for c in converts] == [False, False]
    assert ops.calls[-1] == ("pack", 16, False)


def test_a_layer_of_another_model_is_not_mirrored(ops, monkeypatch):
    monkeypatch.setattr(backend, "DSV4AttnMetadata", _Metadata)
    _built().prepare_side_rows(_view())
    stranger = _lm().model.layers[1].self_attn
    fb, view = _step(16)
    ops.calls.clear()
    attnE.after_kv_store(stranger, 16, fb, view)
    assert attnE.inputs(stranger, 16, fb, view) is None and ops.calls == []


def _plan_inputs(rows, mode="verify"):
    fb, view = _step(rows)
    fb.forward_mode = SimpleNamespace(
        is_decode=lambda: mode == "decode",
        is_target_verify=lambda: mode == "verify",
    )
    fb.batch_size = max(1, rows // 6)
    return torch.zeros(rows, dtype=torch.int64), fb, view


def _graphs(monkeypatch, capturing: bool, serves: bool):
    from sgl_nvidia_mega.deepseek_v41 import spec

    monkeypatch.setattr(spec, "capturing_decode_graphs", lambda: capturing)
    monkeypatch.setattr(spec, "serves_this_step", lambda: serves)


@pytest.mark.parametrize("rows", [30, 24, 12])
def test_an_eager_step_sglang_runs_is_planned_then_converted_after_its_forward(
    ops, monkeypatch, rows
):
    monkeypatch.setattr(backend, "DSV4AttnMetadata", _Metadata)
    _graphs(monkeypatch, capturing=False, serves=False)
    monkeypatch.setattr(
        MegakernelDecode, "_forward", lambda *a, **k: pytest.fail("megakernel ran")
    )
    built = _built()
    built.prepare_side_rows(_view())
    shadow = attnE._shadow
    input_ids, fb, view = _plan_inputs(rows)
    step = built.plan(input_ids, fb)
    assert step is not None and (step.mode, step.rows) == ("target_verify", rows)
    calls = []

    def original(*args):
        calls.append(len(ops.calls))  # nothing converted before SGLang's forward
        return "sglang"

    ops.calls.clear()
    step = type(step)(mode=step.mode, rows=step.rows, view=view)
    assert built.forward(step, original, input_ids, None, fb) == "sglang"
    assert calls == [0]
    converts = [c for c in ops.calls if c[0] == "convert"]
    swa_copies = {id(c): k for k, (_, c) in shadow.swa.items()}
    window = [c for c in converts if c[1] in swa_copies]
    # every ratio-1/2 layer's window rows at the step's SWA locs, every kv source's
    # compressed rows at its out locs, on the forward's stream (no PDL), no table
    assert sorted(swa_copies[c[1]] for c in window) == sorted(shadow.swa)
    assert all(c[2] == [500 + i for i in range(rows)] for c in window)
    assert len(converts) - len(window) == len(COMPRESSORS & set(shadow.swa))
    assert all(not c[4] for c in converts)
    assert not [c for c in ops.calls if c[0] == "pack"]


def test_a_covered_step_plans_and_runs_as_before(ops, monkeypatch):
    _graphs(monkeypatch, capturing=True, serves=True)
    monkeypatch.setattr(MegakernelDecode, "_forward", lambda *a, **k: "megakernel")
    built = _built()
    built.prepare_side_rows(_view())
    input_ids, fb, view = _plan_inputs(24)
    step = built.plan(input_ids, fb)
    assert (step.mode, step.rows) == ("target_verify", 24)
    ops.calls.clear()
    out = built.forward(step, lambda *a: pytest.fail("SGLang ran"), input_ids, None, fb)
    assert out == "megakernel" and ops.calls == []


def test_without_a_shadow_sglangs_steps_are_left_to_sglang(ops, monkeypatch):
    _graphs(monkeypatch, capturing=True, serves=True)
    built = _built()
    built.prepare_side_rows(_view(layout="V41"))  # declines: no shadow
    assert built.plan(*_plan_inputs(30)[:2]) is None
    plain = MegakernelDecode.__new__(MegakernelDecode)
    plain.widths = built.widths
    assert plain.plan(*_plan_inputs(30)[:2]) is None


def test_a_decode_step_is_watched_and_other_modes_are_not(ops, monkeypatch):
    _graphs(monkeypatch, capturing=False, serves=False)  # an eager decode step
    built = _built()
    built.prepare_side_rows(_view())
    step = built.plan(*_plan_inputs(8, mode="decode")[:2])
    assert (step.mode, step.rows) == ("decode", 8)
    assert built.plan(*_plan_inputs(8, mode="extend")[:2]) is None


def test_a_graph_sglang_captures_stays_sglangs_and_turns_attnE_off(
    ops, monkeypatch, caplog
):
    """SGLang's own capture of a width the build does not cover: plan gives SGLang no
    step (so SGLang counts the graph as its own), attnE is off for the server, the
    graphs captured after it (narrower: SGLang captures the widest first) take
    swap-AB, and nothing mirrors or syncs any more."""
    from sgl_nvidia_mega.deepseek_v41.attention import chain

    monkeypatch.setattr(backend, "DSV4AttnMetadata", _Metadata)
    _graphs(monkeypatch, capturing=True, serves=True)
    built = _built()
    built.prepare_side_rows(_view())
    with caplog.at_level("WARNING"):
        assert built.plan(*_plan_inputs(30)[:2]) is None
    assert (
        "NVIDIA megakernel: attnE off: SGLang captures its own decode graph of batch "
        "size 5 (30 rows), whose KV writes the shadow would miss (to keep attnE: set "
        "--cuda-graph-max-bs within the megakernel's build widths, or disable slot "
        "attn_e)" in caplog.text
    )
    assert attnE.span() is None and not attnE.watches(_plan_inputs(24)[1].forward_mode)
    # a covered width is still the megakernel's, without attnE
    input_ids, fb, view = _plan_inputs(24)
    assert built.plan(input_ids, fb).rows == 24
    monkeypatch.setattr(chain, "_v4_step", lambda fb, view: True)
    assert not chain.attnE_takes(24, fb, view)
    ops.calls.clear()
    a = built.lm.model.layers[1].self_attn
    attnE.after_kv_store(a, 24, fb, view)
    attnE.after_sources(a, 24, fb, view)
    assert attnE.inputs(a, 24, fb, view) is None and ops.calls == []
    # an eager step SGLang runs: nothing to sync any more
    _graphs(monkeypatch, capturing=False, serves=False)
    assert built.plan(*_plan_inputs(30)[:2]) is None


def test_sglangs_own_graph_after_one_that_attends_on_the_shadow_is_refused(
    ops, monkeypatch
):
    monkeypatch.setattr(backend, "DSV4AttnMetadata", _Metadata)
    _graphs(monkeypatch, capturing=True, serves=True)
    built = _built()
    built.prepare_side_rows(_view())
    # a covered graph captured with attnE (SGLang capturing the narrow widths first)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    a = built.lm.model.layers[1].self_attn
    fb, view = _step(24)
    assert attnE.inputs(a, 24, fb, view) is not None
    with pytest.raises(RuntimeError, match="set --cuda-graph-max-bs within"):
        built.plan(*_plan_inputs(30)[:2])
