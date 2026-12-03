# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""CPU tests of the K3.1 DFlash2 Domino draft layers on the MK chain (draft/domino.py,
sm103/draft/layers.py): admission, the widths it builds, the projection tactics' shared
memory budget, the producer's staging split, and the step plan."""

import types

import pytest
import torch

domino = pytest.importorskip("sgl_nvidia_mega.kimi_k31.draft.domino")
layers = pytest.importorskip("sgl_nvidia_mega.kimi_k31.sm103.draft.layers")


def test_plugin_maps_the_domino_draft():
    from sgl_nvidia_mega import plugin

    specs = dict(plugin.SPECS) if not isinstance(plugin.SPECS, dict) else plugin.SPECS
    assert (
        specs["DFlash2DominoDraftModel"] == "sgl_nvidia_mega.kimi_k31.draft.domino:SPEC"
    )
    # the selector draft keeps its own chain
    assert specs["DFlash2DraftModel"] == "sgl_nvidia_mega.kimi_k31.draft.serving:SPEC"


def test_spec_requirements():
    spec = domino.SPEC
    assert spec.requires.tp_sizes == frozenset({8, 16})
    assert spec.max_rows == layers.MAX_ROWS == 64
    assert spec.numerics.tolerances["draft_hidden.rel"] == 2**-5


@pytest.mark.parametrize(
    "block, expect",
    [
        (5, (5, 10, 15, 20, 25, 30, 35, 40)),
        (8, (8, 16, 24, 32, 40, 48, 56, 64)),
    ],
)
def test_chain_widths_are_whole_blocks_of_up_to_eight_requests(block, expect):
    widths = tuple(
        range(block, 64 + 1, block)
    )  # binding._kimi_build_widths for a draft
    assert domino.chain_widths(widths, block) == expect
    # a width that is not whole blocks, or past B8, is not built
    assert domino.chain_widths((block + 1, 9 * block), block) == ()


@pytest.mark.parametrize("rows", [5, 8, 10, 16, 20, 24, 32, 40, 48, 56, 64])
def test_projection_tactic_fits_shared_memory(rows):
    m, n, split, stages = layers.projection_tactic(rows)
    assert (m, split) == (64, 4)
    assert n >= rows and n % 8 == 0 and n - rows < 8  # one N tile: weights read once
    assert 2 <= stages <= 8
    # SplitKGemm: stages x (64 + N) x 128 BF16, plus the split-K mailbox
    smem = stages * (64 + n) * 128 * 2 + (split - 1) * 64 * n * 4
    assert smem <= 200 * 1024 < 232448


@pytest.mark.parametrize("rows", [5, 8, 20, 40, 64])
def test_gate_up_tactic_fits_one_wave(rows):
    # TP8: 3584 gate|up outputs = 56 M tiles; split 4 would launch 224 CTAs on 152 SMs
    m, n, split, stages = layers.gate_up_tactic(rows, 3584)
    assert (3584 // m) * split <= 152 and split == 2
    assert stages * (64 + n) * 128 * 2 + (split - 1) * 64 * n * 4 <= 200 * 1024
    # TP16 (1792 outputs) keeps the projection tactic's split 4 (112 CTAs)
    assert layers.gate_up_tactic(rows, 1792)[2] == 4


def test_draft_query_tiles_64_requests():
    from sgl_nvidia_mega.kimi_k31.sm103.draft.mla import DraftMlaQuery

    query = DraftMlaQuery(12, 40)
    assert query.tokens == 64 and query.grid == (8, 12, 1)
    assert DraftMlaQuery(12, 5).tokens == 16


def test_producer_staging_keeps_eight_register_blocks():
    assert layers.staged_blocks(768) == 0  # TP16 o_proj
    assert layers.staged_blocks(1536) == 4  # TP8 o_proj (12 K blocks)
    assert layers.staged_blocks(1792) == 6  # TP8 down (14 K blocks)


def _conv(block, taps=2, group=16):
    return types.SimpleNamespace(block_size=block, taps=taps, group_size=group)


def _norm(eps=1e-5, width=7168):
    return types.SimpleNamespace(weight=torch.ones(width), variance_epsilon=eps)


def _layer(block=5, eps=1e-5, conv=True):
    attn = types.SimpleNamespace(
        q_lora_rank=1536, o_proj=types.SimpleNamespace(weight=torch.empty(7168, 1536))
    )
    return types.SimpleNamespace(
        attention_conv=_conv(block) if conv else None,
        mlp_conv=_conv(block) if conv else None,
        input_layernorm=_norm(eps),
        post_attention_layernorm=_norm(eps),
        self_attn=attn,
        mlp=types.SimpleNamespace(
            gate_up_proj=types.SimpleNamespace(
                weight=torch.empty(3584, 7168, dtype=torch.bfloat16)
            )
        ),
    )


def _model(**kw):
    n = kw.pop("n", 5)
    is_mla = kw.pop("is_mla", True)
    final_eps = kw.pop("final_eps", 1e-5)
    return types.SimpleNamespace(
        draft_config=types.SimpleNamespace(is_mla=is_mla),
        layers=[_layer(**kw) for _ in range(n)],
        norm=_norm(final_eps),
    )


def test_refusal_reasons():
    assert domino.refusal_reasons(_model(), 5) == []
    assert any("not MLA" in r for r in domino.refusal_reasons(_model(is_mla=False), 5))
    # the worker sets the convs' block after the build: a config block of 8 serves K4's 5
    assert domino.refusal_reasons(_model(block=8), 5) == []
    assert any(
        "no grouped conv" in r for r in domino.refusal_reasons(_model(conv=False), 5)
    )
    assert any(
        "eps differ" in r for r in domino.refusal_reasons(_model(final_eps=1e-6), 5)
    )


def _built(widths=(5, 10, 20, 40)):
    built = domino.DominoDraftLayers.__new__(domino.DominoDraftLayers)
    built.chain, built.widths, built._serve = object(), widths, True
    return built


def _batch(verify):
    mode = types.SimpleNamespace(is_target_verify=lambda: verify)
    return types.SimpleNamespace(forward_mode=mode)


def test_plan_serves_target_verify_widths_only():
    built = _built()
    step = built.plan(torch.empty(20), _batch(True))
    assert (step.mode, step.rows) == ("target_verify", 20)
    assert built.plan(torch.empty(25), _batch(True)) is None  # not built
    assert built.plan(torch.empty(20), _batch(False)) is None  # prefill / extend
    built.chain = None
    assert built.plan(torch.empty(20), _batch(True)) is None


def test_the_runtime_is_offered_no_aux_and_no_head():
    # The K3.1 DFlash runtime keeps the corrector head and rollout; the chain is not a
    # DRAFT_CHAINS member, so no chain collective runs for the aux or the head.
    assert domino.DominoDraftLayers.draft_aux_rows == ()
    assert domino.DominoDraftLayers.draft_head_requests == ()
    from sgl_nvidia_mega.kimi_k31.dflash.protocol import DRAFT_CHAINS

    assert not any(isinstance(c, domino.DominoDraftLayers) for c in DRAFT_CHAINS)


def _decide(monkeypatch, pool, dcp, module_dcp=1):
    pytest.importorskip("sglang.srt.mem_cache.memory_pool")
    import sglang.srt.model_executor.forward_context as fc
    import sglang.srt.runtime_context as rc

    built = _built()
    built.model = _model()
    for i, layer in enumerate(built.model.layers):
        layer.self_attn.dcp_size = module_dcp
        layer.self_attn.attn_mqa = types.SimpleNamespace(layer_id=i)
    built._tp_rank = 0
    monkeypatch.setattr(
        fc, "get_attn_backend", lambda: types.SimpleNamespace(token_to_kv_pool=pool)
    )
    monkeypatch.setattr(
        rc,
        "get_parallel",
        lambda: types.SimpleNamespace(attn_dcp_size=dcp, attn_dcp_rank=0),
    )
    return built, built._decide()


def _mla_pool(replicated, dtype=torch.float8_e4m3fn):
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    pool = object.__new__(MLATokenToKVPool)
    pool.__dict__.update(
        dtype=dtype,
        dsa_kv_cache_store_fp8=False,
        dcp_replicated=replicated,
        start_layer=0,
        kv_buffer=[torch.empty(16, 1, 576, dtype=torch.uint8) for _ in range(5)],
    )
    return pool


def test_the_mk_attention_serves_only_a_rank_local_draft_attention(monkeypatch):
    # a replicated pool whose modules attend rank-local (SGLang's rank-local window draft)
    built, serve = _decide(monkeypatch, _mla_pool(True), dcp=8)
    assert serve is True and len(built._caches) == 5
    # no DCP at all
    assert _decide(monkeypatch, _mla_pool(False), dcp=1)[1] is True
    # DCP-sharded draft KV, or modules that still run DCP: SGLang's MLA sublayer
    assert _decide(monkeypatch, _mla_pool(False), dcp=8)[1] == "hook"
    assert _decide(monkeypatch, _mla_pool(True), dcp=8, module_dcp=8)[1] == "hook"


def test_a_pool_that_is_not_plain_fp8_mla_keeps_sglangs_attention(monkeypatch):
    pool = types.SimpleNamespace(dtype=torch.bfloat16, dsa_kv_cache_store_fp8=False)
    assert _decide(monkeypatch, pool, dcp=8)[1] == "hook"
    assert _decide(monkeypatch, _mla_pool(True, torch.bfloat16), dcp=8)[1] == "hook"


def test_the_decision_is_not_taken_inside_a_capture(monkeypatch):
    built = _built()
    built._serve = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="capture"):
        built.plan(torch.empty(20), _batch(True))


@pytest.mark.parametrize(
    "block, expect",
    [
        (5, (5, 10, 15, 20, 25, 30, 35, 40)),
        (8, (8, 16, 24, 32, 40)),
    ],
)
def test_tp8_chain_widths_stop_at_the_measured_row_cap(block, expect):
    """At TP8 the chain serves up to 40 rows (K4 x 8, K7 x 5); wider draft graphs keep
    SGLang's layers. Other TPs keep the mailbox cap."""
    widths = tuple(range(block, 64 + 1, block))
    assert domino.MAX_CHAIN_ROWS[8] == 40
    assert domino.chain_widths(widths, block, tp=8) == expect
    assert domino.chain_widths(widths, block, tp=16) == domino.chain_widths(
        widths, block
    )
