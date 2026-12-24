# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Qwen3.8 executor's step code on CPU, against SGLang's own forward on stubbed
modules (the same ops in the same order, with the same arguments, and the same
result): the QSA attention step and its QKV + gate projection, the indexer's Q / K
projection, the HC mixes, the GDN input projection, the LM head, the MoE router and
shared expert, and the PLE layer, each with the BF16 pins routed (their GEMMs stand in
as the module calls they replace).

SGLang's modules are the installed ones, so a change to the code these steps split
fails here on CPU; the GPU parity test (test_every_covered_step_is_bitwise) runs the
same steps on the model."""

import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.srt.layers import hyperconnection, logits_processor
from sglang.srt.layers.attention.qsa import qsa_indexer as sglang_indexer
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils import (
    breakable_cuda_graph,
)
from sglang.srt.models import qwen2_moe, qwen3_5, qwen4_exp

from sgl_nvidia_mega.qwen3_8.runtime import attention
from sgl_nvidia_mega.qwen3_8.runtime import bf16_gemm_pins as bp
from sgl_nvidia_mega.qwen3_8.runtime import moe, ple, qsa_indexer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_qwen3_5_steps import _log, _Stream  # noqa: E402

sys.path.pop(0)


@pytest.fixture(autouse=True)
def pinned():
    """The BF16 pins routed, each pinned GEMM standing in as its module's call, and
    SGLang's own modules back in sys.modules, where other test files leave fakes of
    the ones the steps import lazily."""
    with (
        patch.dict(
            sys.modules,
            {
                m.__name__: m
                for m in (breakable_cuda_graph, logits_processor, qwen2_moe, qwen4_exp)
            },
        ),
        patch.object(bp, "_routed", True),
        patch.object(bp, "linear", lambda module, x: module(x)[0]),
    ):
        yield


def _fn(log, name, fn):
    """An op that logs like ``_Log.op`` and returns ``fn`` of its arguments."""

    def run(*args, **kwargs):
        log.op(name)(*args, **kwargs)
        return fn(*args, **kwargs)

    return run


def _same(sglang, plugin):
    """Run both sides on fresh stubs; each returns (log, result)."""
    (want_log, want), (got_log, got) = sglang(), plugin()
    assert got_log == want_log
    if isinstance(want, torch.Tensor):
        assert torch.equal(got, want)
    else:
        assert got == want
    return want_log


# --------------------------------------------------------------- QSA attention


class _Indices:
    def __init__(self, log):
        self.log = log

    def record_stream(self, stream):
        self.log.append(("record_stream", stream.name))


@contextlib.contextmanager
def _capture(log, capture):
    main = _Stream("main", log)

    @contextlib.contextmanager
    def on(stream):
        prev, log.stream = log.stream, stream.name
        try:
            yield
        finally:
            log.stream = prev

    with (
        patch.object(torch.cuda, "current_stream", return_value=main),
        patch.object(torch.cuda, "stream", side_effect=on),
        patch.object(qwen4_exp, "get_is_capture_mode", return_value=capture),
        patch.object(qwen4_exp, "is_in_breakable_cuda_graph", return_value=False),
        patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
    ):
        yield


def _qsa_layer(log, rows):
    q, k, v, gate, o = (torch.full((rows, 4), float(i)) for i in range(5))
    indices = _Indices(log)
    log.known.update(q=q, k=k, v=v, gate=gate, o=o, indices=indices)
    return SimpleNamespace(
        is_qsa=True,
        alt_stream=_Stream("alt", log),
        kv_fp4_quant=False,  # Qwen3.8's qwen4_exp checkpoint (sglang#55684)
        _prepare_qkv_gate=log.op("prepare_qkv_gate", (q, k, v, gate)),
        _compute_qsa_topk_indices=log.op("indexer", indices),
        attn=log.op("attention", o),
        o_proj=_fn(log, "o_proj", lambda x: (x * 2, None)),
    )


@pytest.mark.parametrize("capture", [False, True])
def test_the_pinned_qsa_step_issues_what_sglangs_self_attention_issues(capture):
    def run(which):
        x = torch.zeros(7, 4)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, _original_forward_mode=None
        )
        log = _log(x=x, positions="pos", batch=batch)
        layer = _qsa_layer(log, 7)
        with _capture(log, capture):
            if which == "sglang":
                out = qwen4_exp.Qwen4ExpAttentionDecoderLayer.self_attention(
                    layer, positions="pos", hidden_states=x, forward_batch=batch
                )
            else:
                out = attention._self_attention(layer, x, "pos", batch)
        return log, out

    log = _same(lambda: run("sglang"), lambda: run("plugin"))
    # the indexer overlaps on the alternate stream only at capture
    assert ("indexer", "alt" if capture else "main") in [e[:2] for e in log]


def _qkv_layer(log):
    g = torch.Generator().manual_seed(5)
    q_norm = SimpleNamespace(weight=torch.randn(4, generator=g), variance_epsilon=1e-6)
    k_norm = SimpleNamespace(weight=torch.randn(4, generator=g))
    rope = SimpleNamespace(cos_sin_cache=torch.randn(16, 4, generator=g), rotary_dim=4)
    log.known.update(
        q_norm=q_norm.weight, k_norm=k_norm.weight, cos_sin=rope.cos_sin_cache
    )
    return SimpleNamespace(
        attn_output_gate=True,
        q_size=8,
        kv_size=4,
        num_heads=2,
        num_kv_heads=1,
        head_dim=4,
        q_norm=q_norm,
        k_norm=k_norm,
        rotary_emb=rope,
        qkv_proj=_fn(log, "qkv_proj", lambda x: (x.repeat(1, 6)[:, :24], None)),
    )


def test_the_pinned_qkv_gate_is_sglangs_cuda_branch():
    """``_qkv_gate`` with the pins routed against
    ``Qwen3_5AttentionDecoderLayer.forward_prepare_cuda_fused`` (6 rows: the PDL-fix
    launch serves 4 rows only)."""

    def kernel(q_gate, k, *args, **kwargs):
        rows = q_gate.shape[0]
        return q_gate[:, :8].reshape(rows, 2, 4), k.reshape(rows, 1, 4), q_gate[:, 8:]

    def run(which):
        x = torch.arange(24.0).reshape(6, 4)
        positions = torch.arange(6)
        log = _log(x=x, positions=positions)
        layer = _qkv_layer(log)
        fused = _fn(log, "qk_norm_rope_gate", kernel)
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda t: True)),
            # qwen3_5 imports the kernel on CUDA only
            patch.object(
                qwen3_5, "fused_qk_gemma_rmsnorm_rope_gate", fused, create=True
            ),
            patch(
                "sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate."
                "fused_qk_gemma_rmsnorm_rope_gate",
                fused,
            ),
        ):
            if which == "sglang":
                out = qwen3_5.Qwen3_5AttentionDecoderLayer.forward_prepare_cuda_fused(
                    layer, positions, x
                )
            else:
                out = attention._qkv_gate(layer, x, positions, "fb")
        return log, torch.cat([t.reshape(6, -1) for t in out], dim=-1)

    _same(lambda: run("sglang"), lambda: run("plugin"))


# ------------------------------------------------------------- QSA indexer


def _indexer(log):
    g = torch.Generator().manual_seed(7)
    q_layernorm = _fn(log, "q_layernorm", lambda t: t * 2)
    q_layernorm.weight = torch.randn(4, generator=g)
    q_layernorm.variance_epsilon = 1e-6
    rope = SimpleNamespace(
        cos_sin_cache=torch.randn(16, 4, generator=g), rotary_dim=4, is_neox_style=True
    )
    log.known.update(ln=q_layernorm.weight, cos_sin=rope.cos_sin_cache)
    return SimpleNamespace(
        layer_id=3,
        index_n_heads=2,
        index_kv_heads=1,
        index_head_dim=4,
        index_qk_proj=_fn(log, "index_qk_proj", lambda x: (x.repeat(1, 3), None)),
        q_layernorm=q_layernorm,
        rotary_emb=rope,
        apply_rope=_fn(log, "apply_rope", lambda positions, q: q + 1),
        _use_fused_prep=log.op("use_fused_prep", True),
        _rope_axis_map=log.op("rope_axis_map", "axes"),
    )


@pytest.mark.parametrize("path", ["unpooled", "pooled", "fused_store"])
def test_the_pinned_indexer_projection_is_sglangs_project_qk(path):
    def store(qk, *args, **kwargs):
        return qk[:, :8].reshape(-1, 2, 4) * 3

    def run(which):
        x = torch.arange(24.0).reshape(6, 4)
        positions = torch.arange(6)
        log = _log(x=x, positions=positions)
        indexer = _indexer(log)
        pool = cache_loc = None
        if path != "unpooled":
            pool = SimpleNamespace(
                qsa_compressed_dtype=torch.float64,
                qsa_rope_position_buffer="rope_positions",
                get_qsa_key_state_buffer=log.op("key_state", torch.zeros(8, 2, 4)),
            )
        if path == "fused_store":
            cache_loc = torch.arange(6)
            log.known["loc"] = cache_loc
        with patch(
            "sglang.kernels.ops.attention.qsa_indexer.qsa_index_q_norm_rope_store",
            _fn(log, "q_norm_rope_store", store),
        ):
            if which == "sglang":
                out = sglang_indexer.QSAIndexer.project_qk(
                    indexer, x, positions, pool=pool, cache_loc=cache_loc
                )
            else:
                out = qsa_indexer._project_qk(
                    indexer, x, positions, pool=pool, cache_loc=cache_loc
                )
        q, token_k, stored = out
        return log, (q.tolist(), q.dtype, token_k.tolist(), stored)

    _same(lambda: run("sglang"), lambda: run("plugin"))


# -------------------------------------------------------------------- HC mix


def _gated_residual(log, per_branch):
    g = torch.Generator().manual_seed(9)
    down, up = torch.randn(6, 8, generator=g), torch.randn(8, 6, generator=g)
    log.known.update(down=down, up=up)
    gr = hyperconnection.GatedResidual.__new__(hyperconnection.GatedResidual)
    torch.nn.Module.__init__(gr)
    gr.__dict__.update(
        hc_count=2,
        hidden_size=4,
        params_dtype=torch.float64,
        config=SimpleNamespace(hc_per_branch_norm=per_branch, hc_lowrank=6),
        hc_norm=_fn(log, "hc_norm", lambda t: t * 2),
        input_mix_weight_down=SimpleNamespace(weight=down),
        input_mix_weight_up=SimpleNamespace(weight=up),
        _jit_mix_ok=False,
        _sm120_mix_ok=False,
        _sm120_boundary_ok=False,
        _flydsl_mix_ok=lambda: False,
        _fused_hc_ok=False,
        _gate_stream=None,
        _mix_compute=_fn(log, "mix_compute", lambda x, d, u, hc, h: x[:, :h] + 1),
    )
    return gr


@pytest.mark.parametrize(
    "per_branch, prepared", [(False, False), (True, False), (True, True)]
)
def test_the_pinned_hc_mix_is_sglangs_mix(per_branch, prepared):
    def run(which):
        x = torch.arange(24.0).reshape(3, 8)
        norm = x * 5 if prepared else None
        log = _log(x=x, norm=norm)
        gr = _gated_residual(log, per_branch)
        with (
            patch.object(bp, "_mix_gemms_pinned", return_value=True),
            patch.object(bp, "_pinned_mix_compute", return_value=gr._mix_compute),
            patch.object(
                hyperconnection, "flydsl_hc_mix_supported", return_value=False
            ),
            patch.object(hyperconnection, "fused_hc_mix_supported", return_value=False),
        ):
            if which == "sglang":
                mixed, (inp, normed, partials) = hyperconnection.GatedResidual.mix(
                    gr, x, prepared_norm=norm
                )
            else:
                mixed, (inp, normed, partials) = bp.gated_mix(gr, x, norm)
        return log, (mixed.tolist(), mixed.dtype, normed.tolist(), inp is x, partials)

    log = _same(lambda: run("sglang"), lambda: run("plugin"))
    assert [e[0] for e in log] == ["hc_norm"] * (not prepared) + ["mix_compute"]


def _mixing_layer(log, with_ple, with_norms):
    norms = SimpleNamespace(attn_input="attn_norm", ffn_input="ffn_norm")
    log.known.update(attn_norm="attn_norm", ffn_norm="ffn_norm")
    return SimpleNamespace(
        ple="ple" if with_ple else None,
        _hc_norms=norms if with_norms else None,
        _add_ple_embedding=log.op("add_ple", "with_ple"),
        attn_hyper_connection=SimpleNamespace(mix=log.op("attn_mix", "attn_read")),
        mlp_hyper_connection=SimpleNamespace(mix=log.op("ffn_mix", "ffn_read")),
    )


@pytest.mark.parametrize("with_ple", [False, True])
@pytest.mark.parametrize("with_norms", [False, True])
def test_the_pinned_layer_reads_are_sglangs(with_ple, with_norms):
    mixin = qwen4_exp.Qwen4ExpLayerExtensionMixin

    def run(which, read):
        log = _log(residual="residual", with_ple="with_ple")
        layer = _mixing_layer(log, with_ple, with_norms)
        mixes = lambda gr, x, norm=None: gr.mix(x, prepared_norm=norm)  # noqa: E731
        with patch.object(bp, "gated_mix", mixes):
            if which == "sglang":
                out = getattr(mixin, f"_{read}")(layer, "residual")
            else:
                out = getattr(bp, read)(layer, "residual")
        return log, out

    for read in ("attn_mix", "ffn_mix"):
        _same(lambda: run("sglang", read), lambda: run("plugin", read))


# ------------------------------------------------------------ GDN input projection


def _gdn(log, packed):
    gdn = qwen3_5.Qwen3_5GatedDeltaNet.__new__(qwen3_5.Qwen3_5GatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    weight = None
    if packed:  # qkvz rows 0-5, ba rows 6-7
        weight = (torch.arange(32.0).reshape(8, 4) / 8).to(torch.bfloat16)
        log.known.update(weight=weight)
    gdn.__dict__.update(
        _fused_in_proj_weight=weight,
        _fused_in_proj_qkvz_width=6,
        alt_stream=None,
        _fused_input_proj_cpu_enabled=SimpleNamespace(value=False),
        in_proj_qkvz=_fn(log, "in_proj_qkvz", lambda x: (x.repeat(1, 2)[:, :6], None)),
        in_proj_ba=_fn(log, "in_proj_ba", lambda x: (x[:, :2] * 2, None)),
    )
    return gdn


@pytest.mark.parametrize(
    "rows, dtype, packed",
    [
        (6, torch.bfloat16, True),
        (1024, torch.bfloat16, True),
        (1025, torch.bfloat16, True),
        (6, torch.float32, True),
        (6, torch.bfloat16, False),
    ],
)
def test_the_pinned_in_proj_is_sglangs_cuda_packed_branch(rows, dtype, packed):
    """``in_proj`` against ``Qwen3_5GatedDeltaNet._forward_input_proj``: in its CUDA
    packed branch (a packed weight, BF16, at most 1024 rows) the pinned GEMM stands in
    as its ``bf16_gemm_dispatch``; elsewhere both run the two projections."""

    def gemm(x, weight, bias):
        return x @ weight.T

    def run(which):
        x = (torch.arange(rows * 4.0).reshape(rows, 4) / 64).to(dtype)
        log = _log(x=x)
        gdn = _gdn(log, packed)
        dispatch = _fn(log, "bf16_gemm_dispatch", gemm)
        if which == "sglang":
            with patch.object(qwen3_5, "bf16_gemm_dispatch", dispatch):
                out = qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj(gdn, x)
        else:
            with (
                patch.object(bp, "_dispatch", lambda x, w: dispatch(x, w, None)),
                # SGLang's own dispatch has no pins: a packed call must not reach it
                patch.object(
                    qwen3_5, "bf16_gemm_dispatch", _fn(log, "unpinned_dispatch", gemm)
                ),
            ):
                out = bp.in_proj(gdn, x)
        return log, [(t.tolist(), t.dtype) for t in out]

    log = _same(lambda: run("sglang"), lambda: run("plugin"))
    branch = packed and dtype == torch.bfloat16 and rows <= 1024
    assert [e[0] for e in log] == (
        ["bf16_gemm_dispatch"] if branch else ["in_proj_qkvz", "in_proj_ba"]
    )


# ------------------------------------------------------------------- LM head

_matmul = torch.matmul


def _processor(fp32_output):
    processor = logits_processor.LogitsProcessor.__new__(
        logits_processor.LogitsProcessor
    )
    torch.nn.Module.__init__(processor)
    processor.__dict__.update(
        use_fp32_lm_head=False,
        use_fp32_lm_head_output=fp32_output,
        rl_on_policy_target=None,
    )
    return processor


@pytest.mark.parametrize(
    "out_rows, out_dtype, fp32_output",
    [
        (None, None, False),
        (6, torch.bfloat16, False),
        (5, torch.bfloat16, False),  # another shape: not written
        (6, torch.float32, False),  # another dtype: not written
        (None, None, True),  # FP32 logits: SGLang's FP32 branch, not the plain one
    ],
)
def test_the_pinned_lm_head_is_sglangs_plain_bf16_branch(
    out_rows, out_dtype, fp32_output
):
    """``logits_processor``'s view against ``LogitsProcessor._compute_lm_head``: in its
    plain BF16 branch the pinned GEMM stands in as the branch's matmul, with the
    logits buffer where the branch writes it."""

    def run(which):
        g = torch.Generator().manual_seed(17)
        hidden = torch.randn(6, 4, generator=g).to(torch.bfloat16)
        lm_head = SimpleNamespace(
            weight=torch.randn(12, 4, generator=g).to(torch.bfloat16)
        )
        log = _log(hidden=hidden, weight=lm_head.weight)
        out = None
        if out_rows is not None:
            out = torch.zeros(out_rows, 12, dtype=out_dtype)
            log.known.update(out=out)
        processor = _processor(fp32_output)
        matmul = _fn(log, "matmul", _matmul)

        def pin(x, weight, stock, out=None):
            if out is None:
                return matmul(x, weight.T)
            return matmul(x, weight.T, out=out)

        if which == "plugin":
            # SGLang's own matmul has no pins: the plain branch must not reach it
            matmul_in_sglang = _fn(log, "unpinned_matmul", _matmul)
        else:
            matmul_in_sglang = matmul
        with (
            patch.object(torch.Tensor, "is_cuda", property(lambda t: True)),
            patch.object(torch, "matmul", matmul_in_sglang),
            patch.object(
                torch, "mm", _fn(log, "mm", lambda a, b, **kw: a.float() @ b.float())
            ),
            patch.object(bp, "gemm", pin),
            patch.object(bp, "_logits_views", {}),
        ):
            if which == "sglang":
                logits = logits_processor.LogitsProcessor._compute_lm_head(
                    processor, hidden, lm_head, out=out
                )
            else:
                logits = bp.logits_processor(processor)._compute_lm_head(
                    hidden, lm_head, out=out
                )
        return log, (logits.tolist(), logits.dtype)

    log = _same(lambda: run("sglang"), lambda: run("plugin"))
    assert [e[0] for e in log] == ["mm" if fp32_output else "matmul"]


# ----------------------------------------------------------------------- MoE


def _moe_block(log):
    shared = qwen2_moe.Qwen2MoeMLP.__new__(qwen2_moe.Qwen2MoeMLP)
    torch.nn.Module.__init__(shared)
    shared.__dict__.update(
        gate_up_proj=_fn(log, "gate_up_proj", lambda x: (x.repeat(1, 2), None)),
        act_fn=_fn(log, "act_fn", lambda t: t[:, :4] * t[:, 4:]),
        down_proj=_fn(log, "down_proj", lambda t: (t + 1, None)),
    )
    topk = SimpleNamespace(format="bypassed")
    log.known.update(topk=topk)
    return SimpleNamespace(
        gate=_fn(log, "gate", lambda x: (x[:, :2] * 3, None)),
        topk=log.op("topk", topk),
        supports_deferred_finalize=True,
        enable_shared_expert_fusion=False,
        experts=SimpleNamespace(
            forward_deferred_finalize=log.op("experts_deferred", "deferred")
        ),
        shared_expert=shared,
        shared_expert_gate=SimpleNamespace(weight="gate_weight"),
    )


def test_the_pinned_moe_router_and_shared_expert_are_sglangs():
    checker = SimpleNamespace(
        format_is_bypassed=lambda t: t.format == "bypassed",
        format_is_standard=lambda t: t.format == "standard",
    )

    def run(which, part):
        x = torch.arange(12.0).reshape(3, 4)
        log = _log(x=x)
        mlp = _moe_block(log)
        block = qwen2_moe.Qwen2MoeSparseMoeBlock
        with (
            patch.object(qwen2_moe, "TopKOutputChecker", checker),
            patch.object(
                qwen2_moe, "can_run_silu_fp4_quant_fusion", return_value=False
            ),
        ):
            if part == "router" and which == "sglang":
                out = block._forward_router_experts(mlp, x, defer_finalize=True)
            elif part == "router":
                out = moe._router_experts(mlp, x)
            elif which == "sglang":
                out = block._forward_shared_experts(mlp, x, apply_gate=False)
            else:
                out = moe._shared_experts(mlp, x)
        return log, out

    for part in ("router", "shared"):
        _same(lambda: run("sglang", part), lambda: run("plugin", part))


# ----------------------------------------------------------------------- PLE


class _Mode:
    def __init__(self, verify):
        self.verify = verify

    def is_target_verify(self):
        return self.verify


def _ple_layer(log):
    g = torch.Generator().manual_seed(13)
    wk, wv = torch.randn(3, 8, generator=g), torch.randn(3, 4, generator=g)
    embedding = _fn(log, "ple_embedding", lambda batch, fb: torch.ones(5, 3))
    embedding.enable_ple_fusion = False
    embedding.ngram_embedding = None
    norms = {"key": 0.5, "query": 0.25, "conv": 2.0}
    return SimpleNamespace(
        layer_id=3,
        hidden_size=4,
        hc_count=2,
        _prefetch_state=None,
        ple_embedding=embedding,
        key_proj=_fn(log, "key_proj", lambda e: (e @ wk, None)),
        value_proj=_fn(log, "value_proj", lambda e: (e @ wv, None)),
        norm_key="key",
        norm_query="query",
        norm_conv="conv",
        _apply_ple_norm=lambda norm, x: x * norms[norm] + 0.125,
        _short_conv=_fn(log, "short_conv", lambda x, fb, batch: x * 3),
    )


@pytest.mark.parametrize("verify", [False, True])
def test_the_ple_layer_is_sglangs(verify):
    """``ple.forward`` with its kernels off against ``Qwen4ExpPLELayer.forward``: a
    decode on the fast path, and a target verify without PLE fusion."""

    def run(which):
        hidden = torch.arange(48.0).reshape(6, 8) / 10
        log = _log(hidden=hidden, fb="fb")
        layer = _ple_layer(log)
        batch = SimpleNamespace(
            processed_tokens=5,
            physical_tokens=6,
            mode=_Mode(verify),
            use_decode_fast_path=not verify,
            valid_tokens=torch.tensor([True, True, False, True, True]),
        )
        log.known["batch"] = batch
        pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda layer_id, part: SimpleNamespace(
                    view=SimpleNamespace(layer_cache=lambda i: None), view_layer_id=0
                )
            )
        )
        st = SimpleNamespace(ran=lambda *args: None)
        options = ple.Options(
            fused_gate=False, extend_conv=False, extend_conv_cudnn=False, gather_rows=0
        )
        with (
            patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
            patch.object(qwen4_exp, "_get_ple_forward_mode", return_value=None),
            patch(
                "sglang.kernels.ops.elementwise.qwen4_gate.can_fuse_qwen4_gate_value",
                return_value=False,
            ),
            patch(
                "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
                return_value=pool,
            ),
        ):
            if which == "sglang":
                out = qwen4_exp.Qwen4ExpPLELayer.forward(layer, hidden, "fb", batch)
            else:
                out = ple.forward(options, layer, hidden, "fb", batch, st)
        return log, out

    _same(lambda: run("sglang"), lambda: run("plugin"))
