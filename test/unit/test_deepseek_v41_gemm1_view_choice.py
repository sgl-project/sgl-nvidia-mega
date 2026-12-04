# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""(g1view) GEMM1's w13 TMA view on the sm107 persistent pair, on CPU: the view
ends at ``a_rows`` (the zero-row skip) only where that cuts a row GEMM1's m
tiles read (``w13_view_cuts``). At the MoE TP4 shape the 1152 rows end with the ninth
tile, so every GEMM1 build (narrow, wide, localized wide) takes the full view there; at
TP8 (576 of 640 rows read) they keep the cut. The builds are stubbed (and, without the
CUDA Python bindings, the module's cutlass / cuda imports): this checks the choice each
build is compiled with, not the kernels."""

import importlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

PAIR = "sgl_nvidia_mega.deepseek_v41.sm107.moe.persistent_pair"


def _stubs() -> dict:
    """Stand-ins for the imports persistent_pair runs at module level."""
    cute = ModuleType("cutlass.cute")
    cute.jit = cute.kernel = lambda fn: fn
    cutlass = ModuleType("cutlass")
    cutlass.cute = cute
    driver = ModuleType("cuda.bindings.driver")
    driver.CUstream = object
    bindings = ModuleType("cuda.bindings")
    bindings.driver = driver
    cuda = ModuleType("cuda")
    cuda.bindings = bindings
    return {
        "cutlass": cutlass,
        "cutlass.cute": cute,
        "cuda": cuda,
        "cuda.bindings": bindings,
        "cuda.bindings.driver": driver,
    }


@pytest.fixture
def ppm(monkeypatch):
    """persistent_pair, imported afresh (over stubs where the bindings are missing) and
    dropped again afterwards."""
    try:
        import cuda.bindings.driver  # noqa: F401
        import cutlass.cute  # noqa: F401
    except ImportError:
        for name, module in _stubs().items():
            monkeypatch.setitem(sys.modules, name, module)
    saved = sys.modules.pop(PAIR, None)
    try:
        yield importlib.import_module(PAIR)
    finally:
        sys.modules.pop(PAIR, None)
        if saved is not None:
            sys.modules[PAIR] = saved


@pytest.mark.parametrize(
    "a_rows, slice_, cuts",
    [
        (1152, 576, False),  # TP4: 9 x 128 rows, the last ones the ninth tile's
        (1280, 576, False),
        (1151, 576, True),
        (1024, 576, True),
        (576, 320, True),  # TP8: 5 x 128 = 640 rows read, 576 hold weights
        (639, 320, True),
        (640, 320, False),
        (1, 320, True),
    ],
)
def test_the_view_cuts_only_rows_the_m_tiles_read(ppm, a_rows, slice_, cuts):
    assert ppm.w13_view_cuts(a_rows, slice_) is cuts


@pytest.fixture
def builds(ppm, monkeypatch):
    """The CUDA queries and every build stubbed; records each GEMM1 build's args."""
    calls = []
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=212),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 7))
    monkeypatch.setattr(
        ppm, "_gemm1", lambda *args: calls.append(("gemm1", args)) or "gemm1"
    )
    monkeypatch.setattr(
        ppm,
        "_gemm1_localized",
        lambda *args: calls.append(("localized", args)) or "localized",
    )
    monkeypatch.setattr(ppm, "_gemm2", lambda *args: "gemm2")
    monkeypatch.setattr(ppm, "seam_buffer", lambda *args, **kw: None)
    monkeypatch.setattr(ppm, "_seam_join", lambda *args: None)
    monkeypatch.setattr(ppm, "tickets", lambda *args: None)
    return calls


def _pair(ppm, padded: int, real: int):
    """A pair on CPU weights laid out as FlashInfer interleaves w13: the 2 x real rows
    that hold weights first, the padding rows zero (K cut to 16 bytes: rows matter)."""
    w13 = torch.zeros((32, 2 * padded, 16), dtype=torch.uint8)
    w13[:, : 2 * real] = 1
    w2 = torch.zeros((32, 8, padded // 2), dtype=torch.uint8)
    pair = ppm.PersistentPair(w13, w13, w2, w2, torch.ones(32), padded)
    return pair, ppm.SHAPES[padded][0]


@pytest.mark.parametrize("localized", [True, False])
def test_tp4_builds_take_the_full_view(ppm, builds, monkeypatch, localized):
    pair, slice_ = _pair(ppm, 640, 576)
    assert pair.a_rows == 1152 and pair.cut_rows is False
    monkeypatch.setattr(ppm.PersistentPair, "localizes", lambda self, r, k: localized)
    assert pair.enable_seam(list(range(1, ppm.MAX_ROWS + 1)), ppm.SEAM_TOP_K)
    narrow, wide = builds
    assert narrow == ("gemm1", (None, slice_, 640, True, False, False))
    if localized:
        assert wide == ("localized", (None, slice_, 640, False))
    else:
        assert wide == ("gemm1", (None, slice_, 640, True, True, False))


def test_tp8_builds_keep_the_cut(ppm, builds):
    pair, slice_ = _pair(ppm, 384, 288)
    assert pair.a_rows == 576 and pair.cut_rows is True
    assert builds == [("gemm1", (None, slice_, 384, True, False, True))]
