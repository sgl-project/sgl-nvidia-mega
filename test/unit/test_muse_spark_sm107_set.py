# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark's two component sets: the Rubin set lives in muse_spark/sm107, the GB300 set in muse_spark/components, and
the loader registers the Rubin set only on an architecture spec.COMPONENT_ISAS lists for it."""

from __future__ import annotations

from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components

MUSE_SPARK = Path(components.__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "vocab_rows, num_org, output_rows", [(32, 18, 32), (18, 18, 18)]
)
def test_draft_head_leaves_vocabulary_alignment_to_sglang(
    monkeypatch, vocab_rows, num_org, output_rows
):
    from types import SimpleNamespace

    import torch
    from sglang.srt.speculative.dflash_candidate_topk import _project_candidate_logits

    from sgl_nvidia_mega.muse_spark.components import gemm_lt
    from sgl_nvidia_mega.muse_spark.sm107 import draft_head_lt

    monkeypatch.setitem(draft_head_lt._state, "rules", (object(),))
    monkeypatch.setitem(gemm_lt._state, "engaged", True)
    monkeypatch.setattr(
        gemm_lt, "entry", lambda *_: pytest.fail("the stock projection must run")
    )
    hidden = torch.ones((2, 8), dtype=torch.bfloat16)
    head = SimpleNamespace(weight=torch.ones((vocab_rows, 8), dtype=hidden.dtype))
    logits = draft_head_lt.around_project(
        _project_candidate_logits, hidden, head, num_org=num_org, use_quant_head=False
    )
    assert logits.shape == (2, output_rows)
    torch.testing.assert_close(
        logits[:, :num_org], torch.full_like(logits[:, :num_org], 8)
    )
    assert torch.isneginf(logits[:, num_org:]).all()


def test_verify_logits_gather_masks_vocab_padding(monkeypatch):
    from types import MethodType, SimpleNamespace

    import torch
    from sglang.srt.layers import logits_processor

    from sgl_nvidia_mega.muse_spark.sm107 import verify_logits_gather

    tensors = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])
    processor = SimpleNamespace(
        final_logit_softcapping=2.0, vocab_size=4, valid_vocab_size=3
    )
    processor._mask_invalid_vocab_columns = MethodType(
        logits_processor.LogitsProcessor._mask_invalid_vocab_columns, processor
    )
    group = SimpleNamespace(world_size=2)
    monkeypatch.setattr(
        logits_processor, "get_parallel", lambda: SimpleNamespace(tp_group=group)
    )
    monkeypatch.setattr(verify_logits_gather, "_eligible", lambda *_: None)
    monkeypatch.setattr(
        verify_logits_gather, "gather_stacked", lambda *_: (tensors, "pull")
    )
    monkeypatch.setattr(
        logits_processor,
        "gathered_softcap_logits",
        lambda gathered, softcap, output: output.copy_(
            softcap * torch.tanh(gathered.reshape_as(output) / softcap)
        ),
    )
    logits = verify_logits_gather.finish_deferred_gather(
        lambda *_: pytest.fail("expected the fused gather"), processor, tensors[0]
    )
    expected = 2.0 * torch.tanh(tensors.reshape(1, 4)[:, :3] / 2.0)
    torch.testing.assert_close(logits[:, :3], expected)
    assert torch.isneginf(logits[0, 3])


def test_prefill_hook_leaves_native_fp4_with_sglang(monkeypatch):
    from types import SimpleNamespace

    import torch
    from sglang.srt.layers.attention import trtllm_mha_backend

    from sgl_nvidia_mega.muse_spark.sm107 import prefill_attn

    monkeypatch.setitem(prefill_attn._state, "window", object())
    monkeypatch.setitem(prefill_attn._state, "preloaded", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(trtllm_mha_backend, "is_cp_active", lambda _: False)
    backend = SimpleNamespace(
        data_type=torch.float8_e4m3fn,
        use_fmha_v2=False,
        _forward_extend_uses_native_fp4=lambda _: True,
    )
    batch = SimpleNamespace(forward_mode=SimpleNamespace(name="EXTEND"))
    monkeypatch.setattr(
        prefill_attn,
        "_host_lens",
        lambda _: pytest.fail("native FP4 must bypass the Mega hook"),
    )
    assert (
        prefill_attn._around_extend(
            lambda *args: "stock", backend, None, None, None, None, batch
        )
        == "stock"
    )


def test_fp8_prefill_dispatch_preserves_stock_addend(monkeypatch):
    from types import SimpleNamespace

    import torch

    from sgl_nvidia_mega.muse_spark.sm107 import fp8_prefill

    x = torch.ones((2, 4), dtype=torch.bfloat16)
    weight = torch.ones((3, 4), dtype=torch.bfloat16)
    addend = torch.full((2, 3), 2, dtype=torch.bfloat16)
    ctx = SimpleNamespace(reg={(weight.data_ptr(), tuple(weight.shape)): ("pool", 0)})
    monkeypatch.setitem(fp8_prefill._state, "ctx", ctx)
    monkeypatch.setitem(fp8_prefill._state, "pass", True)
    monkeypatch.setitem(fp8_prefill._state, "groups", ("pool",))
    monkeypatch.setattr(fp8_prefill.bed, "count", lambda *_: None)

    def stock(x, weight, bias, addend):
        assert bias is None
        return torch.addmm(addend, x, weight.t(), out=addend)

    output = fp8_prefill._wrap_dispatch(stock)(x, weight, None, addend)
    assert output is addend
    torch.testing.assert_close(output, torch.full_like(output, 6))


def test_rubin_set_lives_in_sm107():
    assert components.SM107 <= set(components.COMPONENTS)
    for name in components.SM107:
        assert (MUSE_SPARK / "sm107" / f"{name}.py").is_file(), name
        assert not (MUSE_SPARK / "components" / f"{name}.py").exists(), name


def test_gb300_set_stays_in_components():
    for name in set(components.COMPONENTS) - components.SM107 - components.SM103:
        assert (MUSE_SPARK / "components" / f"{name}.py").is_file(), name
        assert not (MUSE_SPARK / "sm107" / f"{name}.py").exists(), name


@pytest.mark.parametrize(
    "capability, admitted",
    [((10, 7), True), ((10, 3), False), (None, False)],
)
def test_rubin_set_registers_only_on_its_architecture(
    monkeypatch, capability, admitted
):
    pytest.importorskip("sglang")
    from sgl_nvidia_mega.muse_spark.spec import COMPONENT_ISAS

    assert COMPONENT_ISAS["sm107"] == frozenset({"sm_107"})
    monkeypatch.setattr(components, "_capability", lambda: capability)
    reason = components._sm107_refusal()
    if admitted:
        assert reason is None
    else:
        assert reason is not None and "sm_107" in reason


@pytest.mark.parametrize(
    "backend_source, reachable",
    [
        ("from fa import flash_attn_with_kvcache\n", True),
        (
            "try:\n    from fa import flash_attn_with_kvcache\nexcept ImportError:\n    flash_attn_with_kvcache = None\n",
            True,
        ),
        (
            "class B:\n    def __init__(self):\n        from fa import flash_attn_with_kvcache\n",
            False,
        ),
    ],
)
def test_draft_attn_refuses_a_backend_without_its_module_level_hook_target(
    monkeypatch, tmp_path, backend_source, reachable
):
    """draft_attn hooks the FlashAttention backend module's flash_attn_with_kvcache; a backend that binds the function
    per instance (SGLang after 306ccf6) never calls the hook, so the component refuses instead of reporting engaged."""
    import importlib.util
    import types

    from sgl_nvidia_mega.muse_spark.sm107 import draft_attn

    backend = (
        tmp_path
        / "sglang"
        / "srt"
        / "layers"
        / "attention"
        / "flashattention_backend.py"
    )
    backend.parent.mkdir(parents=True)
    backend.write_text(backend_source)
    spec = types.SimpleNamespace(submodule_search_locations=[str(tmp_path / "sglang")])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert draft_attn._target_reachable() is reachable

    records = []
    monkeypatch.setenv("MUSE_VR_DRAFT_ATTN", "1")
    monkeypatch.setattr(
        draft_attn.bed, "report", lambda name, ok, **kw: records.append((name, ok, kw))
    )
    if not reachable:
        assert draft_attn.register() is False
        assert records == [
            (
                "draft_attn",
                False,
                {"reason": f"no module-level hook target {draft_attn.TARGET}"},
            )
        ]


def _fake_sglang(monkeypatch, tmp_path, files):
    """An SGLang source tree under tmp_path with ``files`` ({relpath: source}), found by find_spec("sglang")."""
    import importlib.util
    import types

    for rel, source in files.items():
        path = tmp_path / "sglang" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    spec = types.SimpleNamespace(submodule_search_locations=[str(tmp_path / "sglang")])
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)


@pytest.mark.parametrize("shared_workspace", [False, True])
def test_proj_publish_refuses_sglang_with_the_shared_symmetric_workspace(
    monkeypatch, tmp_path, shared_workspace
):
    """The publish kernels step the push plane's per-block counters; SGLang's shared symmetric workspace replaces them,
    so there the component refuses at registration."""
    from sgl_nvidia_mega.muse_spark.sm107 import proj_publish

    files = {"srt/distributed/device_communicators/custom_all_reduce_v2.py": ""}
    if shared_workspace:
        files[proj_publish.SHARED_WORKSPACE] = ""
    _fake_sglang(monkeypatch, tmp_path, files)
    assert proj_publish._push_plane_kept() is not shared_workspace

    if shared_workspace:
        records = []
        monkeypatch.setenv("MUSE_VR_PROJ_PUBLISH", "1")
        monkeypatch.setitem(proj_publish._state, "engaged", None)
        monkeypatch.setattr(
            proj_publish.bed,
            "report",
            lambda name, ok, **kw: records.append((name, ok, kw)),
        )
        assert proj_publish.register() is False
        assert records == [
            (
                "proj_publish",
                False,
                {
                    "reason": "the publish kernels are not ported to SGLang's shared symmetric workspace"
                },
            )
        ]


@pytest.mark.parametrize(
    "boundary_source, defined",
    [
        (
            "class FusedPostNormResidualPreNorm:\n    def forward_with_ag(self, stream, local, comm):\n        pass\n",
            True,
        ),
        (
            "class FusedPostNormResidualPreNorm:\n    def forward_jit(self):\n        pass\n",
            False,
        ),
    ],
)
def test_moe_tail_refuses_without_its_consumer_hook_target(
    monkeypatch, tmp_path, boundary_source, defined
):
    """moe_tail's reduce hook returns the MoE output unprojected for the boundary's forward_with_ag to finish; without
    that method the component refuses instead of registering the reduce hook alone."""
    from sgl_nvidia_mega.muse_spark.sm107 import moe_tail

    _fake_sglang(monkeypatch, tmp_path, {moe_tail.BOUNDARY_SOURCES[0]: boundary_source})
    assert moe_tail._consumer_defined() is defined

    if not defined:
        records = []
        monkeypatch.setenv("MUSE_VR_MOE_TAIL", "1")
        monkeypatch.setattr(
            moe_tail.bed,
            "report",
            lambda name, ok, **kw: records.append((name, ok, kw)),
        )
        assert moe_tail.register() is False
        assert records == [
            (
                "moe_tail",
                False,
                {"reason": f"no hook target {moe_tail.T_FORWARD_WITH_AG}"},
            )
        ]
