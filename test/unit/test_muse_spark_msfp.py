# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Muse Spark's GB300 serving plugins (muse_spark/sm103/msfp): every entry has its package and is a slot, and the plugins
register only on the GB300 set's architecture; anywhere else nothing is imported or hooked. The slot plugins read no
switch of their own: only the variables of SGLang, PyTorch and FlashInfer listed below."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from sgl_nvidia_mega.muse_spark import components
from sgl_nvidia_mega.muse_spark.components import bed
from sgl_nvidia_mega.muse_spark.sm103 import msfp

MSFP = Path(msfp.__file__).resolve().parent


def test_every_entry_has_its_package():
    for name, (module, entry) in msfp.ENTRIES.items():
        path = MSFP.joinpath(*module.split("."))
        assert (path / "__init__.py").is_file() or path.with_suffix(".py").is_file(), (
            name
        )
        assert entry == "register", name
    assert set(msfp.ENTRIES) == set(msfp.ORDER) == msfp.SLOT_PLUGINS


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(msfp, "_registered", None)
    reports = []
    monkeypatch.setattr(
        bed,
        "report",
        lambda name, engaged, reason="": reports.append((name, engaged, reason)),
    )
    return reports


@pytest.mark.parametrize("capability", [(10, 0), (9, 0), None])
def test_other_architectures_stay_stock(fresh, monkeypatch, capability):
    monkeypatch.setattr(components, "_capability", lambda: capability)
    before = set(sys.modules)
    assert msfp.register_all() == {}
    assert fresh == []
    assert not msfp.arch_ok()
    assert not {
        m for m in set(sys.modules) - before if m.startswith(msfp.__name__ + ".")
    }
    assert msfp.register_all() is msfp.register_all()  # once per process


# The variables a slot plugin may read: SGLang's, PyTorch's and FlashInfer's (each plugin checks or logs them; none is
# a switch of this package).
_ALLOWED_ENV = {
    "FLASHINFER_TOPK_ALGO",
    "SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG",
    "SGLANG_OPT_DFLASH_SPARSE_VERIFY",
    "SGLANG_SANITIZE_NAN_LOGITS",
    "TORCH_EXTENSIONS_DIR",
}
_ENV_READ = re.compile(
    r"""(?:environ\.get|environ\.setdefault|getenv|environ\[|_env_on)\(?\s*["']([A-Za-z0-9_]+)["']"""
)


def test_the_slot_plugins_read_no_switch_of_their_own():
    read = {}
    for path in sorted(MSFP.rglob("*")):
        rel = path.relative_to(MSFP)
        if path.suffix not in (".py", ".cuh") or rel.as_posix() == "__init__.py":
            continue
        for name in _ENV_READ.findall(path.read_text()):
            if name not in _ALLOWED_ENV:
                read.setdefault(name, []).append(rel.as_posix())
    assert read == {}


# ---- the slots built at load (fxt1, m11, hop3s1) and the fawx overlay ----


def test_every_slot_built_at_load_has_a_build():
    """runtime.build calls ``build(model)`` of every running slot's module in BUILT_AT_LOAD."""
    import importlib

    from sgl_nvidia_mega.muse_spark.runtime import slots

    for slot in slots.BUILT_AT_LOAD:
        assert callable(importlib.import_module(slots.MODULES[slot]).build), slot


def test_every_tabled_lean_tactic_fits_its_operand_width():
    """The build compiles every row of m11's TABLE (BF16) and fxt1's PRE_TAB (BF16) / RT_TAB (TF32: 4-byte operands in
    shared memory); a row whose tactic does not fit would make the build raise at load."""
    pytest.importorskip("cutlass")
    from sgl_nvidia_mega.muse_spark.sm103.msfp.fxt1 import fxt1_plugin as fxt1
    from sgl_nvidia_mega.muse_spark.sm103.msfp.m11 import m11_plugin as m11
    from sgl_nvidia_mega.muse_spark.sm103.msfp.m11.m11_plugin import lean

    for (n, k), rows in m11.TABLE.items():
        for m, t in rows.items():
            lean.validate_tactic(m11._tactic(t)[0], m, n, k)
    for t, tac in fxt1.PRE_TAB.items():
        if fxt1.PRE_T_MIN <= t <= fxt1.T_MAX:
            lean.validate_tactic(fxt1._tac(tac), t, 512, 8192)
    for t, tac in fxt1.RT_TAB.items():
        lean.validate_tactic(
            fxt1._tac(tac), t, 256, 8192, ab_element_bytes=lean._TF32_ELEMENT_BYTES
        )
    # a 4-byte operand doubles the A / B stage buffers
    big = lean.SplitKTactic(128, 64, 4, 4)
    lean.validate_tactic(big, 128, 128, 8192)
    with pytest.raises(ValueError, match="shared memory"):
        lean.validate_tactic(big, 128, 128, 8192, ab_element_bytes=4)


def test_a_published_slice_must_reach_the_next_all_gather(monkeypatch):
    """hop3s1 fail-stop: a published slice that the next all_gather_norm_residual call does not consume raises (its
    push-plane slot would otherwise poison the next collective on that phase)."""
    agn = pytest.importorskip(
        "sglang.kernels.ops.communication.muse_spark_all_gather_norm_residual"
    )
    if "all_gather_norm_residual_published" not in vars(agn):
        pytest.skip("this SGLang has no published all-gather slice (sglang PR <S19b>)")
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.hop3s1 import hop3s1_plugin as hop

    state = hop._State()
    lease = object()
    state.lease, state.boundary = lease, (False, True, False)
    monkeypatch.setattr(hop, "_S", state)
    published = []
    monkeypatch.setattr(
        agn,
        "all_gather_norm_residual_published",
        lambda comm, local, stream, *args, early, **kw: (
            published.append(early) or "published"
        ),
    )
    out = torch.zeros(96, 4)
    kwargs = {"post_weight": object()}

    def orig(comm, local, stream, *args, **kw):
        return "stock"

    state.pending = (out.data_ptr(), 96, True)
    assert hop._agn_around(orig, lease, out, None, **kwargs) == "published"
    assert published == [True]
    assert state.pending is None
    assert hop._agn_around(orig, lease, out, None, **kwargs) == "stock"
    state.pending = (out.data_ptr(), 96, False)
    with pytest.raises(RuntimeError, match="other than the published slice"):
        hop._agn_around(orig, lease, torch.zeros(96, 4), None, **kwargs)
    state.pending = (out.data_ptr(), 96, False)
    with pytest.raises(RuntimeError, match="boundary flags"):
        hop._agn_around(orig, lease, out, None)


def test_the_unpooler_publish_leaves_gemm_ag_calls_stock(monkeypatch):
    """hop3s1 publishes only the unpooler's deferred ``gemm_local`` call: the ``gemm_local`` inside ``gemm_ag`` (the
    non-deferred unpooler and the pooler) gathers through ``all_gather``, which never consumes a published slice."""
    from sgl_nvidia_mega.muse_spark.sm103.msfp.hop3s1 import hop3s1_plugin as hop

    state = hop._State()
    state.ok = True
    monkeypatch.setattr(hop, "_S", state)
    calls = []

    def stock_local(comm, x, w):
        calls.append(state.in_gemm_ag)
        return "stock"

    def stock_ag(comm, x, w, b=None, c=None, out=None):
        return hop._gemm_local_around(stock_local, comm, x, w)

    assert hop._gemm_ag_around(stock_ag, object(), None, None) == "stock"
    assert calls == [1] and state.in_gemm_ag == 0 and state.pending is None
    state.ok = False
    assert hop._gemm_local_around(stock_local, object(), None, None) == "stock"
    assert state.pending is None


def test_the_fawx_overlay_never_builds_inside_a_step(monkeypatch):
    """A target-verify call the fawx variant serves but whose (heads, page) variant the build did not make runs stock."""
    from types import SimpleNamespace

    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp import overlays

    built = []
    fawx = SimpleNamespace(
        supported=lambda *a: True,
        MAX_REQUESTS=256,
        full_attn_wide=lambda *a, **k: built.append("ran") or "fawx",
    )
    monkeypatch.setattr(
        overlays,
        "_ATTN1",
        {**overlays._ATTN1, "mod": fawx, "preloaded": set(), "logged": set()},
    )
    monkeypatch.setattr(overlays, "_fawx_any", lambda: True)
    monkeypatch.setattr(overlays, "_fawx_serves", lambda hkv: True)
    monkeypatch.setattr(overlays, "_fawx_min_reqs", lambda hkv: 2)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    kv = torch.zeros(4 * 128, 2 * 64, dtype=torch.float8_e4m3fn)
    view = SimpleNamespace(
        uses_native_fp4=False,
        is_xqa_impl=False,
        page_size=128,
        kv_dtype=torch.float8_e4m3fn,
        out_dtype=torch.bfloat16,
        max_seq_len_q=8,
        k_cache=kv,
        v_cache=kv,
        cache_seqlens=None,
    )
    backend = SimpleNamespace(verify_view=lambda layer, fb: view)
    layer = SimpleNamespace(sliding_window_size=-1, tp_k_head_num=2)
    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    q = torch.zeros(2 * 8, 16, 64, dtype=torch.float8_e4m3fn)
    kw = dict(
        page_table=None,
        bmm1_scale=1.0,
        bmm2_scale=1.0,
        sinks=None,
        kv_cache_sf=None,
        out=None,
        out_dtype=None,
    )

    def stock(*a, **k):
        return "stock"

    assert (
        overlays._target_verify_decode_around(stock, backend, q, None, layer, fb, **kw)
        == "stock"
    )
    overlays._ATTN1["preloaded"].add((q.device.index, 16, 2, 128))
    assert (
        overlays._target_verify_decode_around(stock, backend, q, None, layer, fb, **kw)
        == "fawx"
    )
    assert built == ["ran"]
