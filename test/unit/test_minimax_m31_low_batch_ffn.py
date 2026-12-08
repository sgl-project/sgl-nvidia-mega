# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of slot moe_lowbatch's launcher (sm103/low_batch_ffn/ffn.py) with CuTe
DSL and the CUDA bindings replaced by recording stand-ins: the kernel modules import
(every name a kernel file uses is defined), the kernels are compiled once per width of
a rank and only in the variants its widest step needs, a layer's buffers hold the
widest step at the worst routing, and a step launches the front, FC1 and FC2 in that
order on its rows' variants into the leading rows of those buffers, allocating
nothing. What the kernels compute is checked on a GPU
(test_minimax_m31_low_batch_ffn_kernels.py).
"""

import importlib
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

PACKAGE = "sgl_nvidia_mega.minimax_m31.sm103.low_batch_ffn"
STUBBED = (
    "cuda",
    "cuda.bindings",
    "cuda.bindings.driver",
    "cutlass",
    "cutlass.cute",
    "cutlass.cute.runtime",
    "cutlass.cute.nvgpu",
    "cutlass.cutlass_dsl",
    "cutlass.pipeline",
    "cutlass.utils",
    "cutlass.utils.blackwell_helpers",
    "cutlass.utils.blockscaled_layout",
    "cutlass._mlir",
    "cutlass._mlir.dialects",
)
HIDDEN, EXPERTS, TOP_K = 6144, 128, 4


class _Compiled:
    """What ``cute.compile`` returns here: a launch that records its arguments."""

    def __init__(self, log, kernel):
        self.log, self.kernel = log, kernel

    def __call__(self, *args):
        self.log.append((self.kernel, args))


@pytest.fixture
def ffn():
    """The launcher imported over stand-ins for CuTe DSL and the CUDA bindings, with
    ``.launches`` (each launch's kernel object and arguments) and ``.pointers`` (the
    tensors whose addresses were taken, in order)."""
    stubs = {name: MagicMock(name=name) for name in STUBBED}
    for name, stub in stubs.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(stubs[parent], child, stub)
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k.startswith(PACKAGE)}
    with patch.dict(sys.modules, stubs):
        module = importlib.import_module(f"{PACKAGE}.ffn")
        launches = []
        cute = stubs["cutlass.cute"]
        cute.compile.side_effect = lambda kernel, *args: _Compiled(launches, kernel)
        module.launches = launches
        module.Int32 = lambda value: value
        module.Float32 = lambda value: value
        # a kernel object that names itself and its construction arguments
        for cls in ("LowBatchFront", "RoutedFc1", "RoutedFc2"):
            setattr(module, cls, lambda *a, _n=cls: (_n, *a))
        module.make_ptr = lambda dtype, address, *a, **k: address
        module.compile_kernels.cache_clear()
        with (
            patch.object(torch.cuda, "device", MagicMock()),
            patch.object(
                torch.cuda,
                "get_device_properties",
                lambda index: MagicMock(multi_processor_count=152),
            ),
            patch.object(
                torch.cuda, "current_stream", lambda: MagicMock(cuda_stream=7)
            ),
        ):
            yield module
    for name in [k for k in sys.modules if k.startswith(PACKAGE)]:
        del sys.modules[name]
    sys.modules.update(saved)


def test_the_kernel_modules_import_and_define_the_kernels(ffn):
    for name in ("front_cute", "gemm_cute", "gemm_base_cute", "route_cute"):
        assert f"{PACKAGE}.{name}" in sys.modules
    assert sys.modules[f"{PACKAGE}.gemm_base_cute"].RoutedExpertGemm
    shapes = sys.modules[f"{PACKAGE}.shapes"]
    assert (shapes.HIDDEN, shapes.EXPERTS, shapes.TOP_K) == (HIDDEN, EXPERTS, TOP_K)
    assert shapes.INTERMEDIATE_WIDTHS == (768, 384)
    assert (shapes.MAX_ROWS, shapes.WIDTHS) == (32, (8, 16, 32))


@pytest.mark.parametrize(
    "columns, max_rows, fronts, variants",
    [
        (768, 32, (8, 16, 32), (False, True)),
        (384, 32, (8, 16, 32), (False, True)),
        (384, 16, (8, 16), (False, True)),
        # one request's server: the 8-row front and no overlap variant
        (384, 8, (8,), (False,)),
    ],
)
def test_the_kernels_of_a_width_are_compiled_once(
    ffn, columns, max_rows, fronts, variants
):
    kernels = ffn.compile_kernels(0, columns, max_rows)
    assert ffn.compile_kernels(0, columns, max_rows) is kernels
    assert (kernels.columns, kernels.ctas) == (columns, 152)
    assert tuple(kernels.front) == fronts
    assert tuple(kernels.fc1) == tuple(kernels.fc2) == variants
    assert {w: k.kernel for w, k in kernels.front.items()} == {
        w: ("LowBatchFront", w) for w in fronts
    }
    # FC1: 256-column K tiles of the hidden size; FC2: three K tiles of the rank's
    # intermediate columns, and with the overlap FC1's row tiles as its ready target
    for overlap in variants:
        assert kernels.fc1[overlap].kernel == (
            "RoutedFc1",
            HIDDEN,
            columns,
            overlap,
            256,
            8,
        )
        assert kernels.fc2[overlap].kernel == (
            "RoutedFc2",
            HIDDEN,
            columns,
            2 * columns // 128 if overlap else 0,
            columns // 3,
            {768: 4, 384: 8}[columns],
        )


@pytest.mark.parametrize("columns, max_rows", [(192, 32), (768, 0), (768, 40)])
def test_an_unbuilt_width_or_row_count_is_refused(ffn, columns, max_rows):
    with pytest.raises(ValueError, match="built for"):
        ffn.compile_kernels(0, columns, max_rows)


@pytest.mark.parametrize(
    "rows, tiles", [(1, 4), (8, 32), (16, 64), (24, 96), (32, 128)]
)
def test_a_steps_sizes_are_its_worst_routings(ffn, rows, tiles):
    """Up to 32 rows every one of the rows' top-4 slots can pick another expert, so
    each slot needs a token tile of its own."""
    size = ffn.Sizes.of(rows)
    assert (size.tiles, size.h_rows) == (tiles, 8 * tiles)
    assert size.words == (tiles + 3) // 4 * 4
    assert size.counts == 4 + 3 * size.words + 8 * tiles


@pytest.mark.parametrize("columns", [768, 384])
def test_a_layers_buffers_hold_its_widest_step(ffn, columns):
    b = ffn.Buffers(32, columns, torch.device("cpu"))
    size = ffn.Sizes.of(32)
    assert tuple(b.output.shape) == (1024, HIDDEN) and b.output.dtype == torch.bfloat16
    assert tuple(b.weights.shape) == tuple(b.permuted.shape) == (32, TOP_K)
    assert (b.weights.dtype, b.permuted.dtype) == (torch.bfloat16, torch.int32)
    assert b.record.numel() == size.counts + size.words
    assert tuple(b.x_quant.shape) == (32, HIDDEN // 2)
    assert tuple(b.x_scale.shape) == (32, HIDDEN // 16)
    assert tuple(b.h.shape) == (1024, columns)
    assert tuple(b.h_quant.shape) == (1024, columns // 2)
    # one 128-row scale atom block over the columns per 8-row token tile
    assert b.h_scale.numel() == 128 * (128 * columns // 16)
    assert b.h_pt.numel() == 1024 and b.x_pt.numel() == 32
    assert b.nbytes() == sum(
        t.numel() * t.element_size() for t in vars(b).values() if torch.is_tensor(t)
    )
    # a narrower step's buffers are a prefix of these
    assert ffn.Buffers(8, columns, torch.device("cpu")).nbytes() < b.nbytes()


def _bound(ffn, columns, max_rows=32):
    kernels = ffn.compile_kernels(0, columns, max_rows)
    buffers = ffn.Buffers(max_rows, columns, torch.device("cpu"))
    return ffn.RoutedMoe(
        kernels,
        buffers,
        w13=torch.zeros(2, 2 * columns, 4, dtype=torch.uint8),
        w13_scale=torch.zeros(2, 2 * columns, 1, dtype=torch.uint8),
        w2=torch.zeros(2, 8, columns // 2, dtype=torch.uint8),
        w2_scale=torch.zeros(2, 8, columns // 16, dtype=torch.uint8),
        alpha1=torch.ones(EXPERTS, dtype=torch.bfloat16),
        alpha2=torch.ones(EXPERTS),
        bias=torch.zeros(EXPERTS, dtype=torch.bfloat16),
        routed_scaling_factor=2,
    )


@pytest.mark.parametrize("columns", [768, 384])
@pytest.mark.parametrize(
    "rows, front, overlap", [(8, 8, False), (16, 16, True), (24, 32, True)]
)
def test_a_step_launches_front_fc1_fc2_into_the_buffers(
    ffn, columns, rows, front, overlap
):
    moe = _bound(ffn, columns)
    b, k = moe.buffers, moe.kernels
    # the scalars a layer keeps in FP32
    assert moe.alpha1.dtype == moe.alpha2.dtype == moe.bias.dtype == torch.float32
    assert moe.scale == 2.0
    x = torch.zeros(rows, HIDDEN, dtype=torch.bfloat16)
    logits = torch.zeros(rows, EXPERTS)
    counts = {"empty": 0}
    real = torch.empty
    with patch.object(
        torch,
        "empty",
        lambda *a, **kw: (
            counts.__setitem__("empty", counts["empty"] + 1) or real(*a, **kw)
        ),
    ):
        out, weights, permuted = moe.run(x, logits)
    assert counts["empty"] == 0
    size = ffn.Sizes.of(rows)
    assert [kernel for kernel, _ in ffn.launches[-3:]] == [
        k.front[front].kernel,
        k.fc1[overlap].kernel,
        k.fc2[overlap].kernel,
    ]
    (_, f), (_, g1), (_, g2) = ffn.launches[-3:]
    # the front: logits, bias, scale, x -> weights, the quantized input, permuted,
    # the record; the row count; the stream
    assert f == (
        logits.data_ptr(),
        moe.bias.data_ptr(),
        2.0,
        x.data_ptr(),
        b.weights.data_ptr(),
        b.x_quant.data_ptr(),
        b.x_scale.data_ptr(),
        b.x_pt.data_ptr(),
        b.permuted.data_ptr(),
        b.record.data_ptr(),
        rows,
        f[-1],
    )
    # FC1 reads the front's outputs and writes h and its quantized rows; its item
    # counts follow the record's own words
    assert g1[:2] == (moe.w13.data_ptr(), moe.w13_scale.data_ptr())
    assert g1[2:6] == (
        b.x_quant.data_ptr(),
        b.x_quant.data_ptr(),
        b.x_scale.data_ptr(),
        b.x_pt.data_ptr(),
    )
    assert g1[6:11] == (
        moe.alpha1.data_ptr(),
        b.h.data_ptr(),
        b.h_quant.data_ptr(),
        b.h_scale.data_ptr(),
        b.h_pt.data_ptr(),
    )
    assert g1[11] == b.record.data_ptr()
    assert g1[12] == b.record.data_ptr() + 4 * size.counts
    assert g1[13:18] == (rows, EXPERTS, size.words, size.h_rows, 152)
    # FC2 reads FC1's quantized rows and writes the permuted output
    assert g2[:7] == (
        moe.w2.data_ptr(),
        moe.w2_scale.data_ptr(),
        b.h_quant.data_ptr(),
        b.h_scale.data_ptr(),
        b.h_pt.data_ptr(),
        moe.alpha2.data_ptr(),
        b.output.data_ptr(),
    )
    assert g2[7:12] == (b.record.data_ptr(), size.h_rows, EXPERTS, size.words, 152)
    # logits of another dtype are cast before the front reads them as FP32
    moe.run(x, logits.to(torch.bfloat16))
    assert ffn.launches[-3][1][0] != logits.data_ptr()
    # the three launches share the step's stream
    assert f[-1] is g1[-1] is g2[-1]
    # the deferred finalize's triple: the leading rows of the layer's buffers
    assert out.data_ptr() == b.output.data_ptr()
    assert tuple(out.shape) == (size.h_rows, HIDDEN)
    assert weights.data_ptr() == b.weights.data_ptr()
    assert permuted.data_ptr() == b.permuted.data_ptr()
    assert tuple(weights.shape) == tuple(permuted.shape) == (rows, TOP_K)
