# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark components hand a step back to SGLang's own code, with a reason, when the setup is not the one their
kernels reproduce. Each case below builds a stand-in model on the CPU that differs from a served one in one property
and checks the reason the component gives for it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang")

BF16 = torch.bfloat16


def _cuda_rows(m: int, hdim: int = 8192):
    """The attributes of a CUDA bf16 hidden tensor the eligibility checks read before any launch."""
    return SimpleNamespace(
        shape=(m, hdim), dtype=BF16, is_cuda=True, dim=lambda: 2, device=None
    )


# ----------------------------------------------------------------------------------------------------------------------
# draft_boundary


@pytest.fixture
def boundary(monkeypatch):
    import sglang.srt.runtime_context as rc

    from sgl_nvidia_mega.muse_spark.components import draft_boundary

    monkeypatch.setattr(rc, "get_forward", lambda: SimpleNamespace(sp_active=False))
    monkeypatch.setattr(draft_boundary, "_jit_norm_schedule_ok", lambda h, m: True)
    monkeypatch.setattr(draft_boundary, "_plain_residual_norm", lambda n: True)
    return draft_boundary


def _conv(block, **over):
    conv = dict(
        taps=2,
        group_size=16,
        block_size=block,
        base_kernel=SimpleNamespace(dtype=BF16),
    )
    conv.update(over)
    return SimpleNamespace(**conv)


def _draft_layer(block, *, post_norm=None, conv=None):
    return SimpleNamespace(
        post_self_attn_layernorm=post_norm,
        post_feedforward_layernorm=None,
        input_layernorm=object(),
        post_attention_layernorm=object(),
        attention_conv=conv or _conv(block),
        mlp_conv=_conv(block),
        self_attn=SimpleNamespace(o_proj=None),
        mlp=SimpleNamespace(down_proj=None),
    )


def _draft_model(layers, *, is_mla=False, use_hc=False, target_width=None):
    # A draft as wide as its target has identity width adapters; a narrower one widens with a Linear
    adapter = (
        torch.nn.Identity()
        if target_width is None
        else torch.nn.Linear(8, target_width, bias=False)
    )
    return SimpleNamespace(
        draft_config=SimpleNamespace(is_mla=is_mla),
        use_hc=use_hc,
        input_adapter=adapter,
        output_adapter=adapter,
        layers=layers,
        norm=object(),
    )


def test_boundary_hands_back_rows_beyond_its_norm_schedule(boundary, monkeypatch):
    monkeypatch.setattr(boundary, "_jit_norm_schedule_ok", lambda h, m: False)
    model = _draft_model([_draft_layer(boundary.BLOCK)])
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK)) == (
        "norm schedule",
        None,
    )


def test_boundary_hands_back_an_mla_draft(boundary):
    model = _draft_model([_draft_layer(boundary.BLOCK)], is_mla=True)
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "mla draft"
    )


def test_boundary_hands_back_an_hc_draft(boundary):
    # An HC draft's layers have no post sublayer norms and its forward ends in the HC mixer: it is handed back before
    # the layers are read.
    model = _draft_model([SimpleNamespace()], use_hc=True)
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "hc draft"
    )


def test_boundary_hands_back_a_narrow_draft(boundary):
    # A draft narrower than its target runs width adapters around its layers, which the fused forward does not.
    model = _draft_model([_draft_layer(boundary.BLOCK)], target_width=16)
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "narrow draft"
    )


def test_boundary_hands_back_a_post_sublayer_norm(boundary):
    model = _draft_model([_draft_layer(boundary.BLOCK, post_norm=object())])
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "post sublayer norm"
    )


def test_boundary_hands_back_a_fused_convolution(boundary, monkeypatch):
    import sglang.srt.models.dflash as dflash

    monkeypatch.setattr(dflash, "muse_gfx95_like", True)
    model = _draft_model([_draft_layer(boundary.BLOCK)])
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "fused convolution"
    )


def test_boundary_hands_back_a_projection_that_is_not_row_parallel(
    boundary, monkeypatch
):
    from sglang.srt.layers.linear import RowParallelLinear

    # A pre-packed NVFP4 draft MLP (TP 1) replaces down_proj with a module without RowParallelLinear's all-reduce
    monkeypatch.setattr(boundary, "_reduce_group", lambda linear: "tp group")
    layer = _draft_layer(boundary.BLOCK)
    layer.self_attn.o_proj = RowParallelLinear.__new__(RowParallelLinear)
    layer.mlp.down_proj = SimpleNamespace(in_features=8, out_features=8)
    model = _draft_model([layer])
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "projection not row-parallel"
    )


def test_boundary_hands_back_a_norm_it_does_not_reproduce(boundary, monkeypatch):
    monkeypatch.setattr(boundary, "_plain_residual_norm", lambda n: False)
    model = _draft_model([_draft_layer(boundary.BLOCK)])
    assert boundary._model_eligible(model, _cuda_rows(boundary.BLOCK))[0] == (
        "norm configuration"
    )


@pytest.mark.parametrize(
    "attr, value, plain",
    [
        (None, None, True),
        ("override_orig_dtype", torch.float32, False),
        ("use_jit_rmsnorm", False, False),
    ],
)
def test_boundary_reproduces_only_the_jit_fused_add_rmsnorm(
    monkeypatch, attr, value, plain
):
    import sglang.srt.batch_invariant_ops as bio
    from sglang.srt.layers.layernorm import RMSNorm

    from sgl_nvidia_mega.muse_spark.components import draft_boundary

    monkeypatch.setattr(bio, "is_batch_invariant_mode_enabled", lambda: False)
    norm = RMSNorm(64)
    norm.weight = torch.nn.Parameter(torch.ones(64, dtype=BF16))
    norm.use_jit_rmsnorm = True
    norm.override_orig_dtype = None
    if attr is not None:
        setattr(norm, attr, value)
    assert draft_boundary._plain_residual_norm(norm) is plain


# ----------------------------------------------------------------------------------------------------------------------
# draft_candidates


@pytest.fixture
def candidates(monkeypatch):
    import sglang.kernels.ops.sampling.topk as sampling_topk
    import sglang.srt.speculative.dflash_candidate_topk as d

    from sgl_nvidia_mega.muse_spark.components import draft_candidates

    monkeypatch.setattr(sampling_topk, "_flashinfer_top_k", object())
    monkeypatch.setattr(d, "should_apply_lm_head_quant_method", lambda h, q: False)
    monkeypatch.setattr(d, "is_dense_head_weight", lambda w: True)
    monkeypatch.setattr(d, "get_parallel", lambda: SimpleNamespace(tp_size=4))
    return draft_candidates


def _head_model(top_k, lm_head, **extra):
    extra.setdefault("hot_head_weight", None)
    extra.setdefault("merge_candidates_fused", False)
    return SimpleNamespace(
        lm_head=lm_head, candidate_selector=SimpleNamespace(top_k=top_k), **extra
    )


def test_candidates_hand_back_the_merged_candidates_path(candidates):
    model = _head_model(candidates.TOP_K, object(), merge_candidates_fused=True)
    assert candidates._eligible(model, _cuda_rows(8)) == (
        "merged candidates path",
        None,
    )


def test_candidates_hand_back_a_hot_vocabulary(candidates):
    # --speculative-token-map: SGLang takes the top-k over the hot rows only.
    model = _head_model(candidates.TOP_K, object(), hot_head_weight=torch.zeros(4, 8))
    assert candidates._eligible(model, _cuda_rows(8)) == ("hot vocab", None)


def test_candidates_hand_back_a_replicated_head(candidates):
    model = _head_model(candidates.TOP_K, torch.nn.Embedding(32, 8))
    assert candidates._eligible(model, _cuda_rows(8)) == ("replicated head", None)


@pytest.mark.parametrize(
    "head_tp, group_world",
    [
        (16, 16),
        (4, 8),
        (8, 8),
    ],  # beyond the kernel's sizes; group mismatch; SGLang's tp_size is 4
)
def test_candidates_hand_back_a_tensor_parallel_size_mismatch(
    candidates, head_tp, group_world
):
    head = SimpleNamespace(
        weight=None, tp_size=head_tp, tp_group=SimpleNamespace(world_size=group_world)
    )
    model = _head_model(candidates.TOP_K, head)
    assert candidates._eligible(model, _cuda_rows(8)) == (
        "tensor-parallel size",
        None,
    )


# ----------------------------------------------------------------------------------------------------------------------
# ctx_proj_prefill


@pytest.fixture
def dflash(monkeypatch):
    dflash = pytest.importorskip("sglang.srt.models.dflash")
    monkeypatch.setattr(dflash, "muse_gfx95_like", False)
    return dflash


def _dflash_draft(
    dflash, *, fc_tp_columns=None, shards_context_fc=False, cls_name="DFlashDraftModel"
):
    cls = getattr(dflash, cls_name)
    dm = cls.__new__(cls)
    torch.nn.Module.__init__(dm)
    dm.fc_tp_columns = fc_tp_columns
    dm.shards_context_fc = shards_context_fc
    return dm


def test_ctx_proj_prefill_serves_the_local_fc_projection(dflash, monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as mod

    monkeypatch.setattr(mod, "_eligible_fc", lambda dm: True)
    assert mod._eligible_draft(_dflash_draft(dflash)) is True


@pytest.mark.parametrize(
    "projected_by_target, eligible", [(False, True), (True, False)]
)
def test_ctx_proj_prefill_follows_the_dflash2_projection(
    dflash, monkeypatch, projected_by_target, eligible
):
    # DFlash2's project_target_hidden is DFlashDraftModel's unless the target already projected the context
    # (project_context_shard): then it applies only hidden_norm and the component has nothing to project.
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as mod

    monkeypatch.setattr(mod, "_eligible_fc", lambda dm: True)
    dm = _dflash_draft(dflash, cls_name="DFlash2DraftModel")
    dm.context_projected_by_target = projected_by_target
    assert mod._eligible_draft(dm) is eligible


@pytest.mark.parametrize(
    "fc_tp_columns, shards, gfx95",
    [((0, 128), False, False), (None, True, True)],
    ids=["tp-split fc", "sharded gfx95 projection"],
)
def test_ctx_proj_prefill_hands_back_a_collective_projection(
    dflash, monkeypatch, fc_tp_columns, shards, gfx95
):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as mod

    monkeypatch.setattr(mod, "_eligible_fc", lambda dm: True)
    monkeypatch.setattr(dflash, "muse_gfx95_like", gfx95)
    dm = _dflash_draft(dflash, fc_tp_columns=fc_tp_columns, shards_context_fc=shards)
    assert mod._eligible_draft(dm) is False


@pytest.mark.parametrize(
    "quantizable, fc_is_quantized, eligible",
    [(False, False, True), (True, False, True), (True, True, False)],
)
def test_ctx_proj_prefill_hands_back_a_quantized_fc(
    dflash, quantizable, fc_is_quantized, eligible
):
    from sgl_nvidia_mega.muse_spark.components import ctx_proj_prefill as mod

    dm = _dflash_draft(dflash)
    dm.fc = torch.nn.Linear(8, 4, bias=False, dtype=BF16)
    dm.quantizable = quantizable
    dm._fc_is_quantized = fc_is_quantized
    assert mod._eligible_fc(dm) is eligible


# ----------------------------------------------------------------------------------------------------------------------
# final_norm


def test_final_norm_hands_back_hopper_kernels(monkeypatch):
    import importlib
    import sys

    from sgl_nvidia_mega.muse_spark.components import final_norm, sgl_compat

    # the name final_norm imports, as sgl_compat.install_aliases() maps it for the server
    alias = "sglang.srt.layers.muse_spark_layers"
    monkeypatch.setitem(
        sys.modules, alias, importlib.import_module(sgl_compat.MODULE_MOVES[alias][0])
    )

    mode = SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False)
    model = SimpleNamespace(hopper_kernels=True, layers=[])
    batch = SimpleNamespace(forward_mode=mode)
    assert final_norm._eligible(model, batch) == "hopper kernels"


# ----------------------------------------------------------------------------------------------------------------------
# draft_boundary: draft QK norm + RoPE


def _draft_attention(d, *, save_kv_cache=True, head_dim=128):
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    a = d.DFlashAttention.__new__(d.DFlashAttention)
    torch.nn.Module.__init__(a)
    a.use_table_qk_norm_rope = True
    a.v_scale = None
    a.attention_sink_bias = None
    a.save_kv_cache = save_kv_cache
    a._can_fuse_fp8_kv = False
    a.head_dim = head_dim
    a.qkv_proj = SimpleNamespace(
        quant_method=UnquantizedLinearMethod.__new__(UnquantizedLinearMethod),
        weight=torch.empty(1, dtype=BF16),
    )
    a.q_norm = SimpleNamespace(weight=torch.ones(head_dim, dtype=BF16))
    a.k_norm = SimpleNamespace(weight=torch.ones(head_dim, dtype=BF16))
    return a


@pytest.mark.parametrize("save_kv_cache, eligible", [(True, True), (False, False)])
def test_draft_qk_hands_back_attention_without_kv_writes(
    dflash, monkeypatch, save_kv_cache, eligible
):
    from sgl_nvidia_mega.muse_spark.components import bed, draft_boundary

    monkeypatch.setattr(bed, "flag", lambda name: True)
    monkeypatch.setattr(dflash, "_is_npu", False)
    layer = SimpleNamespace(
        self_attn=_draft_attention(dflash, save_kv_cache=save_kv_cache)
    )
    model = SimpleNamespace(layers=[layer])
    assert draft_boundary._qk_eligible(model) is eligible


@pytest.mark.parametrize("can_fuse_fp8_kv, eligible", [(False, True), (True, False)])
def test_draft_qk_hands_back_the_fused_fp8_kv_store(
    dflash, monkeypatch, can_fuse_fp8_kv, eligible
):
    from sgl_nvidia_mega.muse_spark.components import bed, draft_boundary

    monkeypatch.setattr(bed, "flag", lambda name: True)
    monkeypatch.setattr(dflash, "_is_npu", False)
    attn = _draft_attention(dflash)
    attn._can_fuse_fp8_kv = can_fuse_fp8_kv
    model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    assert draft_boundary._qk_eligible(model) is eligible


# ----------------------------------------------------------------------------------------------------------------------
# draft_kv_append


def test_draft_kv_append_hands_back_the_sliding_window_draft_pool():
    from sgl_nvidia_mega.muse_spark.components import draft_kv_append

    calls = []
    worker = SimpleNamespace(
        draft_model_runner=SimpleNamespace(token_to_kv_pool=object()),
        _fused_kv_helper=object(),
    )
    kw = dict(ctx_cache_loc_2d=object(), commit_lens=object(), ctx_swa_cache_loc=1)
    out = draft_kv_append.append_fused(
        lambda w, *a, **k: calls.append((w, a, k)) or "stock", worker, **kw
    )
    assert out == "stock" and calls == [(worker, (), kw)]


# ----------------------------------------------------------------------------------------------------------------------
# prefill_qkn / verify_attn: HND-paged KV caches


def test_prefill_qkn_hands_back_hnd_pages(monkeypatch):
    import contextlib

    from sgl_nvidia_mega.muse_spark.components import bed, prefill_qkn
    from sgl_nvidia_mega.muse_spark.components.ops import prefill_qkn as op

    n, hq, hk, d = 4, 2, 1, op.HEAD_DIM
    monkeypatch.setattr(
        prefill_qkn, "_store_view", lambda backend, layer: contextlib.nullcontext()
    )
    monkeypatch.setattr(prefill_qkn, "_store_reason", lambda *a: None)
    monkeypatch.setattr(
        op,
        "qk_norm",
        lambda rows, pos, cs, nq, nk, eps: (
            torch.zeros(n, nq * d),
            torch.zeros(n, nk * d),
        ),
    )
    pages = torch.empty(2, hk, 128, d)  # HND: [pages, heads, page, D]
    backend = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda i: (pages, pages))
    )
    spec = SimpleNamespace(
        rows=None, num_q_heads=hq, num_kv_heads=hk, cos_sin=None, eps=1e-6
    )
    q, k, v = torch.zeros(n, hq * d), torch.zeros(n, hk, d), torch.zeros(n, hk, d)
    batch = SimpleNamespace(positions=torch.arange(n))
    seen = {}

    def original(*args, **kwargs):
        seen["kwargs"] = kwargs
        return "stock"

    before = bed.counts().get(prefill_qkn.NAME, {}).get("store:stock:HND pages", 0)
    out = prefill_qkn._extend_hook(
        original,
        backend,
        q,
        k,
        v,
        SimpleNamespace(layer_id=0),
        batch,
        **{prefill_qkn.STORE_KW: spec},
    )
    assert out == "stock" and seen["kwargs"] == {"save_kv_cache": True}
    after = bed.counts()[prefill_qkn.NAME]["store:stock:HND pages"]
    assert after == before + 1


@pytest.mark.parametrize(
    "shape, dtype, slot_rows",
    [
        ((16, 128), torch.float8_e4m3fn, True),
        ((2, 1, 128, 128), torch.float8_e4m3fn, False),  # HND pages
        ((16, 128), BF16, False),
    ],
)
def test_verify_attn_reads_only_fp8_slot_rows(shape, dtype, slot_rows):
    from sgl_nvidia_mega.muse_spark.components import verify_attn

    k = torch.empty(shape, dtype=dtype)
    assert verify_attn._fp8_slot_rows((k, k)) is slot_rows
    assert verify_attn._fp8_slot_rows(None) is False


# ----------------------------------------------------------------------------------------------------------------------
# prefill_qkn / verify_attn: --kv-cache-dtype-skip-layers


def _trtllm_backend(skip_layers=(), dcp_size=1):
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend

    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.data_type = torch.float8_e4m3fn
    backend.is_xqa_impl = False
    backend.forward_metadata = None
    backend._model_dtype_kv_layer_ids = frozenset(skip_layers)
    backend.dcp_size = dcp_size
    return backend


@pytest.mark.parametrize(
    "skip_layers, reason", [((), None), ((3,), "kv-cache-dtype skip layers")]
)
def test_prefill_qkn_store_hands_back_kv_cache_dtype_skip_layers(
    monkeypatch, skip_layers, reason
):
    import sglang.srt.layers.attention.trtllm_mha_backend as trtllm_mha

    from sgl_nvidia_mega.muse_spark.components import prefill_qkn

    monkeypatch.setattr(trtllm_mha, "is_cp_active", lambda batch: False)
    layer = SimpleNamespace(k_scale=None, v_scale=None)
    batch = SimpleNamespace(forward_mode=SimpleNamespace(name="EXTEND"))
    backend = _trtllm_backend(skip_layers)
    assert prefill_qkn._store_reason(backend, layer, batch, True) == reason


@pytest.mark.parametrize(
    "skip_layers, reason",
    [((), "verify layout"), ((3,), "kv-cache-dtype skip layers")],
)
def test_verify_attn_hands_back_kv_cache_dtype_skip_layers(
    monkeypatch, skip_layers, reason
):
    assert _verify_reason(monkeypatch, _trtllm_backend(skip_layers)) == (reason, None)


def _verify_reason(monkeypatch, backend):
    import sglang.srt.layers.radix_attention as ra
    import sglang.srt.model_executor.forward_context as forward_context

    from sgl_nvidia_mega.muse_spark.components import verify_attn

    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)
    layer = SimpleNamespace(
        attn_type=ra.AttentionType.DECODER, use_prefill_attention_wrapper=False
    )
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    qkv = torch.empty(verify_attn.TOKENS, 1)
    return verify_attn._common_reason(SimpleNamespace(attn=layer), qkv, batch)


# ----------------------------------------------------------------------------------------------------------------------
# prefill_qkn / verify_attn: decode context parallelism and the Hopper prefill tail


@pytest.mark.parametrize(
    "dcp_size, reason", [(1, None), (2, "decode context parallel")]
)
def test_prefill_qkn_store_hands_back_decode_context_parallel(
    monkeypatch, dcp_size, reason
):
    import sglang.srt.layers.attention.trtllm_mha_backend as trtllm_mha

    from sgl_nvidia_mega.muse_spark.components import prefill_qkn

    monkeypatch.setattr(trtllm_mha, "is_cp_active", lambda batch: False)
    layer = SimpleNamespace(k_scale=None, v_scale=None)
    batch = SimpleNamespace(forward_mode=SimpleNamespace(name="EXTEND"))
    backend = _trtllm_backend(dcp_size=dcp_size)
    assert prefill_qkn._store_reason(backend, layer, batch, True) == reason


@pytest.mark.parametrize(
    "dcp_size, reason", [(1, "verify layout"), (2, "decode context parallel")]
)
def test_verify_attn_hands_back_decode_context_parallel(monkeypatch, dcp_size, reason):
    backend = _trtllm_backend(dcp_size=dcp_size)
    assert _verify_reason(monkeypatch, backend) == (reason, None)


def _stock_count(name, reason):
    from sgl_nvidia_mega.muse_spark.components import bed

    return bed.counts().get(name, {}).get("stock:" + reason, 0)


def test_verify_attn_hands_back_the_hopper_prefill_tail(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import verify_attn

    def unexpected(*a):
        raise AssertionError("a call with rows must not be checked")

    monkeypatch.setattr(verify_attn, "_common_reason", unexpected)
    calls = []
    rows = torch.arange(3)
    args = (SimpleNamespace(), torch.arange(4), torch.empty(4, 1), SimpleNamespace())
    before = _stock_count("verify_attn", "hopper prefill tail")
    out = verify_attn._around_gated_attention(
        lambda *a: calls.append(a) or "stock", *args, rows
    )
    assert out == "stock" and calls == [(*args, rows)]
    assert _stock_count("verify_attn", "hopper prefill tail") == before + 1


@pytest.mark.parametrize(
    "reason", ["kv-cache-dtype skip layers", "decode context parallel"]
)
def test_verify_attn_logs_a_setup_hand_back_once(monkeypatch, reason):
    from sgl_nvidia_mega.muse_spark.components import verify_attn

    monkeypatch.setattr(
        verify_attn, "_common_reason", lambda attn, qkv, batch: (reason, None)
    )
    off = dict.fromkeys(("swa", "full", "fullv", "swa_t", "swa_t6"), False)
    monkeypatch.setattr(
        verify_attn, "_state", {**verify_attn._state, **off, "fullw": True}
    )
    monkeypatch.setattr(verify_attn, "_warned", set())
    warned = []
    monkeypatch.setattr(verify_attn.logger, "warning", lambda *a: warned.append(a))
    attn = SimpleNamespace(attn=SimpleNamespace(sliding_window_size=None))
    args = (attn, torch.arange(4), torch.empty(4, 1), SimpleNamespace())
    before = _stock_count("verify_attn", reason)
    for _ in range(2):
        assert verify_attn._around_gated_attention(lambda *a: "stock", *args) == "stock"
    assert _stock_count("verify_attn", reason) == before + 2
    assert _stock_count(verify_attn.FULLW, reason) == 0
    assert [a[1:] for a in warned] == [("verify_attn", reason)]


def test_prefill_qkn_hands_back_the_hopper_prefill_tail():
    from sgl_nvidia_mega.muse_spark.components import prefill_qkn

    calls = []
    args = (SimpleNamespace(), torch.arange(4), torch.empty(4, 1), SimpleNamespace())
    rows = torch.arange(3)
    before = _stock_count(prefill_qkn.NAME, "hopper prefill tail")
    out = prefill_qkn.hook(lambda *a: calls.append(a) or "stock", *args, rows)
    assert out == "stock" and calls == [(*args, rows)]
    assert _stock_count(prefill_qkn.NAME, "hopper prefill tail") == before + 1


# ----------------------------------------------------------------------------------------------------------------------
# sgl_shims


def _shim_modules(monkeypatch):
    import sys
    import types

    def forward(self, *a, **k):
        return "main"

    ms = types.ModuleType("sglang.srt.models.muse_spark")
    for cls in ("MuseSpark1xModel", "MuseSparkTextForCausalLM"):
        setattr(ms, cls, type(cls, (), {"forward": forward}))
    monkeypatch.setitem(sys.modules, ms.__name__, ms)
    return ms, forward


def test_sgl_shims_install_main_forwards_at_the_checked_revision(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import bed, sgl_compat, sgl_shims

    ms, main_forward = _shim_modules(monkeypatch)
    monkeypatch.setattr(sgl_shims, "_installed", [])
    monkeypatch.setattr(sgl_compat, "layout", lambda: "main")
    monkeypatch.setattr(bed, "file_sha256", lambda rel: sgl_shims.MUSE_SPARK_MAIN)
    installed = sgl_shims.install()
    assert installed == [
        "MuseSpark1xModel._forward",
        "MuseSparkTextForCausalLM._forward",
        "MuseSpark1xForCausalLM",
    ]
    assert ms.MuseSpark1xModel._forward is main_forward
    assert ms.MuseSparkTextForCausalLM._forward is main_forward
    assert ms.MuseSpark1xModel.forward is not main_forward
    assert ms.MuseSpark1xForCausalLM is ms.MuseSparkTextForCausalLM


def test_sgl_shims_install_nothing_at_another_revision(monkeypatch):
    from sgl_nvidia_mega.muse_spark.components import bed, sgl_compat, sgl_shims

    ms, main_forward = _shim_modules(monkeypatch)
    monkeypatch.setattr(sgl_shims, "_installed", [])
    monkeypatch.setattr(sgl_compat, "layout", lambda: "main")
    monkeypatch.setattr(bed, "file_sha256", lambda rel: "0" * 64)
    assert sgl_shims.install() == []
    assert ms.MuseSpark1xModel.forward is main_forward
    assert "MuseSpark1xForCausalLM" not in vars(ms)
