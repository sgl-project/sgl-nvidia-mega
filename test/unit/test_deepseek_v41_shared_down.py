# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The shared expert's down_proj on CPU (moe/shared_ll.py): the folded GEMM releases
down_proj's GEMM at its loads only on FlashInfer's cute-dsl MXFP8 GEMM from a release read
for the kernel directory, and says once (not per layer) when it does not. On Rubin TP8
down_proj's GEMM runs on the FlashInfer runner and tactic pinned in sm107's table at
1-16 rows, launched without autotune state; a missing or renamed runner list, runner or
tactic keeps FlashInfer's own pick, said once. The GPU race on the installed release is
test/kernels/test_deepseek_v41_shared_down_release.py."""

import logging
from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.moe import shared_ll


def _mlp(cutedsl: bool = True):
    backend = SimpleNamespace(is_flashinfer_cutedsl=lambda: cutedsl)
    quant_method = SimpleNamespace(mxfp8_dense_backend=backend)
    down = SimpleNamespace(quant_method=quant_method)
    return SimpleNamespace(shared_experts=SimpleNamespace(down_proj=down))


@pytest.fixture
def flashinfer(monkeypatch):
    flashinfer = pytest.importorskip("flashinfer")
    monkeypatch.setattr(shared_ll, "_WARNED", set())
    return flashinfer


@pytest.mark.parametrize("directory", sorted(shared_ll.EARLY_RELEASE_FLASHINFER))
def test_a_release_read_for_the_directory_takes_the_early_release(
    flashinfer, monkeypatch, directory
):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: directory)
    for version in shared_ll.EARLY_RELEASE_FLASHINFER[directory]:
        monkeypatch.setattr(flashinfer, "__version__", version)
        assert shared_ll.why_not_early_release(_mlp()) == ""


@pytest.mark.parametrize("directory", sorted(shared_ll.EARLY_RELEASE_FLASHINFER))
@pytest.mark.parametrize("version", ["0.7.1", "0.8.0", "0.0.0", "unknown"])
def test_a_release_not_read_is_unchecked(flashinfer, monkeypatch, directory, version):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: directory)
    monkeypatch.setattr(flashinfer, "__version__", version)
    why = shared_ll.why_not_early_release(_mlp())
    assert "unchecked" in why and version in why


def test_only_the_cute_dsl_gemm_takes_it(flashinfer, monkeypatch):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: "sm107")
    monkeypatch.setattr(flashinfer, "__version__", "0.7.6.post1")
    assert "cute-dsl" in shared_ll.why_not_early_release(_mlp(cutedsl=False))


def test_the_refusal_is_said_once_not_per_layer(flashinfer, monkeypatch, caplog):
    monkeypatch.setattr(shared_ll.arch, "directory", lambda: "sm107")
    monkeypatch.setattr(flashinfer, "__version__", "0.7.1")
    with caplog.at_level(logging.WARNING, logger=shared_ll.logger.name):
        taken = [shared_ll.takes_early_release(_mlp()) for _ in range(43)]
    assert taken == [False] * 43
    said = [r for r in caplog.records if "shared_fold_early_release off" in r.message]
    assert len(said) == 1 and "0.7.1" in said[0].message
    monkeypatch.setattr(flashinfer, "__version__", "0.7.6.post1")
    assert shared_ll.takes_early_release(_mlp())


# --- down_proj on its pinned FlashInfer runner (Rubin TP8) ---------------------------

N, K_TP8, K_TP4 = 5120, 288, 576
LOW_M = "CuteDSLMxfp8GemmRunner"


def _sm107_mxfp8_ll():
    from sgl_nvidia_mega.deepseek_v41.sm107 import mxfp8_ll

    return mxfp8_ll


def test_the_table_pins_tp8_down_proj_at_1_to_16_rows_only():
    ll = _sm107_mxfp8_ll()
    pins = {
        key: pin for key, pin in ll.BUCKET_TACTICS.items() if hasattr(pin, "runner")
    }
    assert sorted(pins) == [(107, N, K_TP8, b) for b in (1, 2, 4, 8, 16)]
    assert {(p.runner, p.tactic) for p in pins.values()} == {
        (LOW_M, ((128, 8), (1, 1), True, False, 1))
    }


def _runner(name, offered):
    calls = []

    def call(self, inputs, tactic):
        calls.append((inputs, tactic))

    cls = type(
        name,
        (),
        {"get_valid_tactics": lambda self, inputs, profile: offered, "__call__": call},
    )
    runner = cls()
    runner.calls = calls
    return runner


@pytest.fixture
def pin(monkeypatch):
    """shared_ll on sm107's table, a clean resolution cache, and a stand-in for
    FlashInfer's gemm_base whose runner list the test sets (None: no runner list)."""
    import sys
    from types import ModuleType

    monkeypatch.setattr(shared_ll, "mxfp8_ll", _sm107_mxfp8_ll())
    monkeypatch.setattr(shared_ll, "_PICKS", {})
    monkeypatch.setattr(shared_ll, "_PIN_SAID", set())
    state = SimpleNamespace(runners=None, asked=0)
    gemm_base = ModuleType("flashinfer.gemm.gemm_base")

    def runners(out_dtype, inputs):
        state.asked += 1
        if state.runners is None:
            raise AttributeError("renamed")
        return state.runners

    setattr(gemm_base, shared_ll.FLASHINFER_RUNNERS, runners)
    gemm = ModuleType("flashinfer.gemm")
    gemm.gemm_base = gemm_base
    flashinfer = ModuleType("flashinfer")
    flashinfer.gemm = gemm
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", gemm)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm.gemm_base", gemm_base)
    return state


def _inputs(rows):
    return [None, None, None, None, "bf16", None, None]


def _pick(rows, k=K_TP8):
    return shared_ll.pinned_runner(107, N, k, rows, _inputs(rows))


C11 = ((128, 8), (1, 1), True, False, 1)
# as a cache or FlashInfer may list it
C11_LISTS = [[128, 8], [1, 1], True, False, 1]


@pytest.mark.parametrize("rows", [1, 2, 3, 6, 8, 12, 16])
def test_the_pin_resolves_on_the_named_runner(pin, rows):
    low_m = _runner(LOW_M, [C11_LISTS, [[128, 16], [1, 1], True, False, 2]])
    pin.runners = [_runner("CuteDSLMxfp8Sm107GemmRunner", [C11]), low_m]
    assert _pick(rows) == (low_m, C11)


@pytest.mark.parametrize("rows, k", [(17, K_TP8), (48, K_TP8), (6, K_TP4)])
def test_rows_and_shapes_without_a_pin_never_ask_flashinfer(pin, rows, k, caplog):
    pin.runners = [_runner(LOW_M, [C11])]
    with caplog.at_level(logging.WARNING, logger=shared_ll.logger.name):
        assert _pick(rows, k) is None
    assert pin.asked == 0 and not caplog.records


@pytest.mark.parametrize(
    "runners",
    [
        None,  # FlashInfer's runner list is missing or renamed
        [_runner(LOW_M + "V2", [C11])],  # the runner class is renamed
        [_runner(LOW_M, [((128, 16), (1, 1), True, False, 1)])],  # no such tactic
    ],
    ids=["no-runner-list", "renamed-runner", "tactic-gone"],
)
def test_a_missing_runner_or_tactic_keeps_flashinfers_pick_said_once(
    pin, runners, caplog
):
    pin.runners = runners
    with caplog.at_level(logging.WARNING, logger=shared_ll.logger.name):
        assert [_pick(rows) for rows in (1, 6, 8, 16)] == [None] * 4
    said = [r for r in caplog.records if "keeps FlashInfer's own pick" in r.message]
    assert len(said) == 1


class _Down:
    """down_proj's stand-in: the TP8 shard, SGLang's linear call returning (out, bias)."""

    def __init__(self, **attrs):
        self.weight = torch.zeros(N, K_TP8, dtype=torch.float8_e4m3fn)
        self.weight_scale_inv_swizzled = torch.zeros(N * 12, dtype=torch.uint8)
        self.input_is_parallel, self.reduce_results = True, False
        self.use_decode_attn_tp, self.bias = False, None
        self.__dict__.update(attrs)
        self.calls = 0

    def __call__(self, x):
        self.calls += 1
        return "flashinfer's pick", None


@pytest.fixture
def rubin(monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 7)
    )


def _folded(rows):
    return SimpleNamespace(
        data=torch.zeros(rows, K_TP8, dtype=torch.float8_e4m3fn),
        scales=torch.zeros(128 * 12, dtype=torch.uint8),
    )


def test_pinned_down_launches_the_pin_and_falls_back_past_it(pin, rubin):
    low_m = _runner(LOW_M, [C11])
    pin.runners = [low_m]
    down = _Down()
    pinned = shared_ll.PinnedDown(down)
    out = pinned(_folded(6))
    assert out.shape == (6, N) and out.dtype == torch.bfloat16 and down.calls == 0
    ((inputs, tactic),) = low_m.calls
    assert tactic == C11 and inputs[0].shape == (6, K_TP8) and inputs[5] is out
    assert inputs[1].shape == (K_TP8, N) and inputs[4] == torch.bfloat16
    assert pinned(_folded(24)) == "flashinfer's pick" and down.calls == 1


def test_pinned_down_keeps_flashinfers_pick_without_the_runner(pin, rubin):
    pin.runners = None
    down = _Down()
    pinned = shared_ll.PinnedDown(down)
    assert [pinned(_folded(6)) for _ in range(3)] == ["flashinfer's pick"] * 3
    assert down.calls == 3 and pin.asked == 1  # resolved once per row count


def _mlp_with(down):
    return SimpleNamespace(shared_experts=SimpleNamespace(down_proj=down))


@pytest.mark.parametrize(
    "attrs",
    [
        {"reduce_results": True},
        {"input_is_parallel": False},
        {"use_decode_attn_tp": True},
        {"bias": torch.zeros(N)},
    ],
)
def test_down_proj_launches_alone_only_when_its_forward_is_the_gemm(pin, rubin, attrs):
    assert shared_ll.why_not_pinned_down(_mlp_with(_Down())) == ""
    assert "more than its GEMM" in shared_ll.why_not_pinned_down(
        _mlp_with(_Down(**attrs))
    )


def test_shapes_and_gpus_without_a_pin_keep_down_proj(pin, monkeypatch):
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 3)
    )
    assert "no pinned runner" in shared_ll.why_not_pinned_down(_mlp_with(_Down()))
