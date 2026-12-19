# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GB300 slots read SGLang structs by field name. These tests build the real SGLang classes (no stand-ins) and run
the readers on them, so a renamed or dropped field fails here instead of on the GPU (or, inside an eligibility check
that catches exceptions, silently turns the slot off):

- ``TRTLLMHAVerifyView`` (``TRTLLMHAAttnBackend.verify_view``): verify_attn's ``_scales_reason`` / ``_kv_store_ok``
  on real views, and every ``view.<field>`` read in verify_attn and m11/dswa against the struct's fields.
- ``SamplingBatchInfo`` / ``SamplingFacts``: every attribute vtails' ``VerifyTail._unserved`` reads off the batch's
  sampling info and its facts, on a real instance.
- ``DFlashDraftInputV2``: every attribute ``VerifyTail._unserved`` reads off the draft input SGLang passes to
  ``eligible`` is one of its fields.
"""

from __future__ import annotations

import ast
import pathlib
import types

import pytest

torch = pytest.importorskip("torch")
trtllm = pytest.importorskip("sglang.srt.layers.attention.trtllm_mha_backend")
sbi = pytest.importorskip("sglang.srt.sampling.sampling_batch_info")

PKG = pathlib.Path(__file__).resolve().parents[2] / "sgl_nvidia_mega" / "muse_spark"
VIEW_READERS = (
    PKG / "components" / "verify_attn.py",
    PKG / "sm103" / "msfp" / "m11" / "dswa_plugin" / "__init__.py",
)
TAIL = PKG / "sm103" / "msfp" / "vtails" / "tail.py"


def _view(**kw):
    k = torch.zeros(16, 8, dtype=torch.float8_e4m3fn)
    fields = dict(
        page_table=torch.zeros(1, 1, dtype=torch.int32),
        cache_seqlens=torch.ones(1, dtype=torch.int32),
        max_seq_len_q=8,
        is_ragged_verify=False,
        page_size=128,
        kv_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        is_xqa_impl=False,
        is_nvfp4_kvcache=False,
        uses_native_fp4=False,
        bmm1_scale=1.0,
        bmm2_scale=1.0,
        k_cache=k,
        v_cache=torch.zeros_like(k),
    )
    fields.update(kw)
    return trtllm.TRTLLMHAVerifyView(**fields)


def _attr_reads(path, func_name, names):
    """``x.attr`` loads in ``func_name`` (every function when None) whose receiver is a local named in ``names``."""
    tree = ast.parse(path.read_text())
    out = set()
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if func_name is not None and fn.name != func_name:
            continue
        for n in ast.walk(fn):
            if (
                isinstance(n, ast.Attribute)
                and isinstance(n.ctx, ast.Load)
                and isinstance(n.value, ast.Name)
                and n.value.id in names
            ):
                out.add((n.value.id, n.attr, n.lineno))
    return out


def test_verify_attn_runs_on_the_real_verify_view():
    from sgl_nvidia_mega.muse_spark.components import verify_attn as va

    view = _view()
    assert va._scales_reason(view) is None
    assert va._scales_reason(_view(out_dtype=torch.float16)) == "output dtype"
    assert va._scales_reason(_view(bmm1_scale=torch.ones(1))) == "tensor scales"

    loc = torch.zeros(4, dtype=torch.int64)
    same = types.SimpleNamespace(
        fused_kv_store=lambda fb: (view.k_cache, view.v_cache, loc)
    )
    assert va._kv_store_ok(same, None, view, True) is not None
    other = types.SimpleNamespace(
        fused_kv_store=lambda fb: (view.k_cache.clone(), view.v_cache, loc)
    )
    assert va._kv_store_ok(other, None, view, True) is None
    # physical NVFP4: the view carries no raw buffers
    fp4 = _view(uses_native_fp4=True, k_cache=None, v_cache=None)
    assert va._kv_store_ok(same, None, fp4, True) is None


@pytest.mark.parametrize(
    "path",
    VIEW_READERS,
    ids=lambda p: p.parent.name if p.name == "__init__.py" else p.stem,
)
def test_every_verify_view_field_read_exists(path):
    fields = set(trtllm.TRTLLMHAVerifyView.__struct_fields__)
    reads = _attr_reads(path, None, {"view"})
    assert reads, f"{path.name}: no view.<field> reads found"
    missing = sorted((attr, line) for _, attr, line in reads if attr not in fields)
    assert not missing, (
        f"{path.name}: TRTLLMHAVerifyView has no {missing} (fields: {sorted(fields)})"
    )


def test_vtails_unserved_reads_exist_on_the_real_sampling_info():
    info = sbi.SamplingBatchInfo(
        vocab_size=64, device="cpu", facts=sbi.SamplingFacts(need_top_k=True)
    )
    reads = _attr_reads(TAIL, "_unserved", {"info", "facts"})
    assert {r[0] for r in reads} == {"info", "facts"}
    for name, attr, line in sorted(reads):
        obj = info if name == "info" else info.facts
        assert hasattr(obj, attr), f"tail.py:{line}: {type(obj).__name__} has no {attr}"


def test_vtails_unserved_draft_input_reads_are_draft_input_fields():
    import dataclasses

    info_v2 = pytest.importorskip("sglang.srt.speculative.dflash_info_v2")
    fields = {f.name for f in dataclasses.fields(info_v2.DFlashDraftInputV2)}
    reads = _attr_reads(TAIL, "_unserved", {"draft_input"})
    assert {r[1] for r in reads} == {"max_top_k", "uniform_top_k_value"}
    missing = sorted((attr, line) for _, attr, line in reads if attr not in fields)
    assert not missing, f"tail.py: DFlashDraftInputV2 has no {missing}"
