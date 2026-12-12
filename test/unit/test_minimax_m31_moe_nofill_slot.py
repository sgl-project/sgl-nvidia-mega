# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of slot moe_nofill of the MiniMax M3.1 megakernel (moe/moe_nofill.py).

SGLang's own MoE code runs on small fake pieces: MiniMaxM3MoE.forward_normal, the
experts' deferred-finalize path, the compressed-tensors method, MiniMaxM3Nvfp4MoE's
apply_weights, the runner and fused_experts_none_to_flashinfer_trtllm_fp4 are SGLang's;
the shared expert, router, top-k and dispatcher record their calls; FlashInfer is a CPU
fake whose per-token quantize host code mirrors FlashInfer 0.7.4 and whose kernels
compute deterministic bytes from all their inputs. Checked: the slot's step makes
SGLang's launches on SGLang's streams with SGLang's arguments, minus the fill and the
quantize's allocations, and returns the same handoff; its build (with the check that
FlashInfer's own call compiles the kernel the slot launches, and the refusal of hooked
modules) and fallbacks. On GPU the slot is checked by the composition check
(SGLANG_NVIDIA_MEGAKERNEL_PARITY=1) at every width it serves.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

# The quantization package before the MoE runner module (the gate imports it): the
# reverse order is a circular import on CUDA.
pytest.importorskip("sglang.srt.layers.quantization.minimax_m3_nvfp4")

# isort: off

# isort: on
from sglang.srt.models.minimax_m3 import (  # noqa: E402
    MiniMaxM3MoE,
)
from sglang.test.test_utils import CustomTestCase  # noqa: E402

from minimax_m31_moe_fakes import (  # noqa: E402
    Dense,
    Experts,
    fake_model,
    FakeFlashInfer,
    H,
    Moe,
    rows,
    runtime,
    Streams,
    Trace,
)
from sgl_nvidia_mega.minimax_m31 import moe as m31_moe  # noqa: E402
from sgl_nvidia_mega.minimax_m31 import plan as m31_plan  # noqa: E402
from sgl_nvidia_mega.minimax_m31.moe import moe_nofill as mn  # noqa: E402

# the widths of the fake MoE's covered steps (8 rows a request)
WIDTHS = (8, 16, 24)


class Allocations:
    """Counts torch.full / torch.zeros / torch.empty calls (the fills and buffers)."""

    def __init__(self):
        self.counts = {"full": 0, "zeros": 0, "empty": 0}

    @contextlib.contextmanager
    def counting(self):
        with contextlib.ExitStack() as stack:
            for name in self.counts:
                real = getattr(torch, name)

                def counted(*a, _real=real, _name=name, **k):
                    self.counts[_name] += 1
                    return _real(*a, **k)

                stack.enter_context(patch.object(torch, name, counted))
            yield


def _same(a, b):
    """Two arguments of a call: the same object, or tensors of equal dtype, shape and
    bytes, or equal values (recursively for tuples)."""
    if a is b:
        return True
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and a.stride() == b.stride()
            and torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8),
            )
        )
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _moe_call_equal(test, got, want):
    """Two routed MoE calls with the same arguments: the ignored output buffer (an
    uninitialized allocation, flashinfer#6077) by its shape, dtype and strides."""
    test.assertEqual(sorted(got), sorted(want))
    for name in want:
        a, b = got[name], want[name]
        if name == "output":
            test.assertEqual(
                (a.dtype, a.shape, a.stride()), (b.dtype, b.shape, b.stride())
            )
        else:
            test.assertTrue(_same(a, b), name)


def _handoff_equal(test, got, want):
    for name in ("routed_output", "expert_weights", "permuted_indices"):
        test.assertTrue(_same(getattr(got, name), getattr(want, name)), name)
    test.assertTrue(torch.equal(got.gated_shared_output, want.gated_shared_output))
    test.assertEqual(got.m, want.m)


def _quant(max_rows=16):
    return mn.PerTokenQuant(max_rows=max_rows, hidden=H, device="cpu")


def _bound(model, quant):
    m = model.model
    return mn.Bound(
        widths=tuple(range(1, quant.max_rows + 1)),
        quant=quant,
        mlps={layer.layer_id: layer.mlp for layer in m.layers if layer.is_layer_sparse},
    )


class TestMoeStep(CustomTestCase):
    """The slot's MoE step against SGLang's MiniMaxM3MoE.forward on the same pieces."""

    def _run(self, *, capturing, m=8, env=None, alt=True, overlap=False):
        out = {}
        for path in ("stock", "slot"):
            trace = Trace()
            streams = Streams(trace)
            fi = FakeFlashInfer(trace, streams)
            mlp = Moe(trace, streams, alt=alt, overlap=overlap)
            quant = _quant()
            x = rows(m)
            allocations = Allocations()
            with fi.installed(), runtime(streams, capturing=capturing, env=env):
                e4m3 = mn.e4m3_max()
                with allocations.counting():
                    if path == "stock":
                        result = mlp(x, forward_batch=None)
                    else:
                        result = mn.forward(mlp, x, quant)
            out[path] = SimpleNamespace(
                trace=trace.calls,
                result=result,
                fi=fi,
                quant=quant,
                allocations=allocations.counts,
                e4m3=e4m3,
            )
        return out["stock"], out["slot"]

    def _check(self, stock, slot):
        # SGLang's launches in SGLang's order on SGLang's streams, minus FlashInfer's
        # nvfp4_quantize wrapper (whose allocations hold the fills)
        self.assertEqual(
            slot.trace, [c for c in stock.trace if c[0] != "nvfp4_quantize"]
        )
        self.assertIn("nvfp4_quantize", [c[0] for c in stock.trace])
        _handoff_equal(self, slot.result, stock.result)
        # the same kernel under the same key, the same global scale
        (want,), (got,) = stock.fi.launches, slot.fi.launches
        self.assertEqual(got["key"], want["key"])
        self.assertEqual(got["m"], want["m"])
        for name in ("x", "fp4", "sf", "pts", "gsi"):
            self.assertTrue(_same(got[name], want[name]), name)
        # on FlashInfer's grid, every row, no row groups
        for name in ("padded_m", "num_blocks", "rows"):
            self.assertEqual(got[name], want[name], name)
        # into the persistent buffers
        q = slot.quant
        self.assertEqual(got["fp4"].data_ptr(), q.fp4.data_ptr())
        self.assertEqual(got["sf"].data_ptr(), q.block_scale.data_ptr())
        self.assertEqual(got["pts"].data_ptr(), q.per_token_scale.data_ptr())
        self.assertIs(got["gsi"], q.global_scale_inv[slot.e4m3])
        # the routed MoE call with the stock arguments
        (want,), (got,) = stock.fi.moe_calls, slot.fi.moe_calls
        _moe_call_equal(self, got, want)
        self.assertEqual(got["hidden_states"].data_ptr(), q.fp4.data_ptr())
        # no fill and no quantize allocation of the slot's own: only the MoE's ignored
        # output buffer, which the stock call allocates too (flashinfer#6077)
        self.assertEqual(stock.allocations, {"full": 1, "zeros": 0, "empty": 4})
        self.assertEqual(slot.allocations, {"full": 0, "zeros": 0, "empty": 1})

    def test_capture_order_routed_experts_on_the_alt_stream(self):
        stock, slot = self._run(capturing=True)
        self._check(stock, slot)
        calls = [c[:2] for c in slot.trace]
        self.assertEqual(
            calls,
            [
                ("wait_stream", "alt"),
                ("shared", "main"),
                ("enter", "alt"),
                ("router", "alt"),
                ("topk", "alt"),
                ("dispatch", "alt"),
                ("quant_kernel", "alt"),
                ("routed_moe", "alt"),
                ("combine", "alt"),
                ("leave", "alt"),
                ("wait_stream", "main"),
            ],
        )

    def test_capture_order_quantize_beside_the_router(self):
        stock, slot = self._run(capturing=True, overlap=True)
        self._check(stock, slot)
        calls = [c[:2] for c in slot.trace]
        self.assertEqual(
            calls,
            [
                ("wait_stream", "alt"),
                ("quant_kernel", "main"),
                ("record_event", "main"),
                ("shared", "main"),
                ("enter", "alt"),
                ("router", "alt"),
                ("topk", "alt"),
                ("dispatch", "alt"),
                ("wait_event", "alt"),
                ("routed_moe", "alt"),
                ("combine", "alt"),
                ("leave", "alt"),
                ("wait_stream", "main"),
            ],
        )

    def test_eager_order_one_stream(self):
        for capturing, alt in ((False, True), (True, False)):
            stock, slot = self._run(capturing=capturing, alt=alt)
            self._check(stock, slot)
            self.assertEqual(
                {c[1] for c in slot.trace if c[0] != "wait_stream"}, {"main"}
            )
            self.assertNotIn("enter", [c[0] for c in slot.trace])

    def test_environment_choices_follow_the_stock_call(self):
        cases = (
            ({}, False, None, 448.0),
            ({"FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH": "1"}, True, None, 448.0),
            ({"FLASHINFER_NVFP4_4OVER6": "1"}, False, 448, 448.0),
            (
                {
                    "FLASHINFER_NVFP4_4OVER6": "1",
                    "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256": "1",
                },
                False,
                256,
                256.0,
            ),
            # SGLang reads "true" as set, FlashInfer only "1": a 256 global scale with
            # FlashInfer's plain kernel, as the stock chain does
            (
                {
                    "FLASHINFER_NVFP4_4OVER6": "true",
                    "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256": "true",
                },
                False,
                None,
                256.0,
            ),
        )
        for env, exact, four_over_six, e4m3 in cases:
            stock, slot = self._run(capturing=True, env=env)
            self._check(stock, slot)
            key = slot.fi.launches[0]["key"]
            self.assertEqual(key[:5], ("bfloat16", H, 2, True, exact), env)
            self.assertEqual(None if key[5] is None else key[5][1], four_over_six)
            gsi = slot.fi.launches[0]["gsi"]
            self.assertEqual(gsi.item(), torch.tensor(1 / (e4m3 * 6)).item(), env)

    def test_every_width_reuses_one_set_of_buffers(self):
        trace = Trace()
        streams = Streams(trace)
        fi = FakeFlashInfer(trace, streams)
        quant = _quant(max_rows=16)
        with fi.installed(), runtime(streams):
            for m in (1, 5, 16):
                fp4, sf, pts = quant(rows(m, seed=m))
                self.assertEqual(
                    (fp4.shape, sf.shape, sf.dtype, pts.shape),
                    ((m, H // 2), (m, H // 16), torch.float8_e4m3fn, (m,)),
                )
                self.assertEqual(fp4.data_ptr(), quant.fp4.data_ptr())
                self.assertEqual(sf.data_ptr(), quant.block_scale.data_ptr())
                self.assertEqual(pts.data_ptr(), quant.per_token_scale.data_ptr())
            for bad in (rows(17), rows(4)[:, : H - 16].contiguous(), rows(8).t()):
                with self.assertRaises(ValueError):
                    quant(bad)
        self.assertEqual(
            {g.item() for g in quant.global_scale_inv.values()},
            {torch.tensor(1 / (448 * 6)).item(), torch.tensor(1 / (256 * 6)).item()},
        )


class TestStepFallback(CustomTestCase):
    """moe.step: the slot when planned and its preconditions hold, else SGLang's
    module call."""

    def _step(self, *, slot=True, layer_id=1, x=None, defer=True, model=None, **kw):
        trace = Trace()
        streams = Streams(trace)
        fi = FakeFlashInfer(trace, streams)
        model = model or fake_model(trace, streams)
        quant = _quant()
        bound = kw.pop("bound", _bound(model, quant))
        layer = model.model.layers[layer_id]
        for f in kw.pop("mutate", ()):
            f(layer)
        st = SimpleNamespace(
            slots=m31_plan.Slots(moe_nofill=slot),
            bound={"moe": bound},
            fb="fb",
        )
        x = rows(8) if x is None else x
        called = []
        real = MiniMaxM3MoE.forward

        def stock(self, hidden_states, forward_batch):
            called.append(forward_batch)
            return "stock"

        with fi.installed(), runtime(streams, defer=defer):
            why = mn.fallback_reason(bound, layer, x)
            with patch.object(MiniMaxM3MoE, "forward", stock):
                out = m31_moe.step(layer, x, st)
        self.assertIs(MiniMaxM3MoE.forward, real)
        return out, called, why, fi

    def test_the_slot_runs_when_planned(self):
        out, called, why, fi = self._step()
        self.assertEqual((called, why), ([], ""))
        self.assertEqual(type(out).__name__, "MoeDeferredFinalize")
        self.assertEqual(len(fi.launches), 1)

    def test_slot_off_or_dense_layer_run_sglangs_module(self):
        out, called, _, fi = self._step(slot=False)
        self.assertEqual((out, called, fi.launches), ("stock", ["fb"], []))
        out, _, _, _ = self._step(layer_id=0)
        self.assertTrue(torch.equal(out, rows(8) + 1))

    def test_a_missed_precondition_runs_sglangs_module(self):
        cases = {
            "not deferred": dict(defer=False),
            "too many rows": dict(x=rows(17)),
            "not contiguous": dict(x=rows(16)[::2]),
            "fp16": dict(x=rows(8, dtype=torch.float16)),
            "not built": dict(bound=None),
            "built for no width": dict(bound=mn.Bound()),
            "replaced module": dict(
                mutate=[lambda layer: setattr(layer, "mlp", Moe(*_pieces()))]
            ),
            "hooked": dict(
                mutate=[
                    lambda layer: layer.mlp.register_forward_pre_hook(lambda *a: None)
                ]
            ),
        }
        for name, kw in cases.items():
            out, called, why, fi = self._step(**kw)
            self.assertEqual((out, called), ("stock", ["fb"]), name)
            self.assertTrue(why, name)
            self.assertEqual(fi.launches, [], name)


def _pieces():
    trace = Trace()
    return trace, Streams(trace)


class TestBuild(CustomTestCase):
    def _build(self, *, widths=(8, 16, 24), gathered=None, mutate=(), fi_mutate=()):
        trace = Trace()
        streams = Streams(trace)
        fi = FakeFlashInfer(trace, streams)
        for f in fi_mutate:
            f(fi)
        model = fake_model(trace, streams)
        for f in mutate:
            f(model)

        def gather(obj):
            return [obj] + list(gathered or [])

        with (
            fi.installed(),
            runtime(streams),
            patch.object(mn, "_gather", gather),
        ):
            return mn.build(model, widths), model, fi

    def test_every_width_when_every_layer_takes_the_chain(self):
        bound, model, fi = self._build()
        self.assertEqual(bound.reason, "")
        self.assertEqual(bound.widths, (8, 16, 24))
        self.assertTrue(all(m31_moe.serves(bound, w) for w in (8, 16, 24)))
        self.assertFalse(m31_moe.serves(bound, 32))
        moe = [layer for layer in model.model.layers if layer.is_layer_sparse]
        self.assertEqual(bound.mlps, {layer.layer_id: layer.mlp for layer in moe})
        q = bound.quant
        self.assertEqual(
            (q.fp4.shape, q.block_scale.shape, q.per_token_scale.shape),
            ((24, H // 2), (24 * H // 16,), (24,)),
        )
        # verify ran the kernel against FlashInfer's own call at 1 and 24 rows
        self.assertEqual([launch["m"] for launch in fi.launches], [1, 1, 24, 24])
        self.assertIsNone(m31_moe.build(model, (8,), frozenset()))
        self.assertFalse(m31_moe.serves(None, 8))

    def test_none_when_a_layer_misses_the_chain(self):
        def on_layer(f, i=2):
            return [lambda model: f(model.model.layers[i])]

        def experts(name, value):
            return on_layer(lambda layer: setattr(layer.mlp.experts, name, value))

        def scheme(name, value):
            return on_layer(
                lambda layer: setattr(layer.mlp.experts.scheme, name, value)
            )

        def runner(name, value):
            return on_layer(
                lambda layer: setattr(layer.mlp.experts.scheme.runner, name, value)
            )

        trace = Trace()
        cases = {
            "expert parallelism": experts("moe_ep_size", 2),
            "not CompressedTensorsFusedMoEMethod": experts("quant_method", object()),
            "TRT-LLM routed runner alone": scheme("use_flashinfer_trtllm", False),
            "does not run fused_experts": runner("lora_enabled", True),
            "padded past hidden size": on_layer(
                lambda layer: setattr(
                    layer.mlp,
                    "experts",
                    Experts(trace, Streams(trace), weight_hidden=H + 32),
                )
            ),
            "not MiniMaxM3MoE": on_layer(lambda layer: setattr(layer, "mlp", Dense())),
            "hooks, which the slot would skip": on_layer(
                lambda layer: layer.mlp.register_forward_hook(lambda *a: None)
            ),
            "replaces MiniMaxM3MoE.forward_normal": on_layer(
                lambda layer: setattr(layer.mlp, "forward_normal", lambda x: x)
            ),
            "AttributeError": on_layer(lambda layer: delattr(layer.mlp, "experts")),
        }
        for needle, mutate in cases.items():
            bound, _, _ = self._build(mutate=mutate)
            self.assertEqual(bound.widths, (), needle)
            self.assertIn(needle, bound.reason)
            self.assertIn("rank 0: ", bound.reason)
            if needle != "AttributeError":
                self.assertIn("layer 2: ", bound.reason)
            self.assertFalse(m31_moe.serves(bound, 8))

    def test_none_when_flashinfer_lacks_the_kernel_or_disagrees(self):
        def without_cute_dsl_quantize(fi):
            # a FlashInfer without flashinfer.quantization.kernels.nvfp4_quantize
            delattr(fi.modules["flashinfer.quantization.kernels"], "nvfp4_quantize")
            fi.modules[fi.nq.__name__] = None  # importing it raises ImportError

        def without_getter(fi):
            delattr(fi.nq, "_get_compiled_kernel_nvfp4_per_token")

        def other_bytes(fi):
            # FlashInfer's own call compiles another kernel than the slot's key
            real = fi.nq._get_compiled_kernel_nvfp4_per_token
            stock = fi.nq.nvfp4_quantize_per_token_cute_dsl

            def other(*key):
                return real(*key[:4], not key[4], key[5])

            def drifted(*a, **k):
                with patch.object(fi.nq, "_get_compiled_kernel_nvfp4_per_token", other):
                    return stock(*a, **k)

            fi.nq.nvfp4_quantize_per_token_cute_dsl = drifted

        def without_pdl(fi):
            # FlashInfer's own call turns PDL off: the same bytes (PDL only orders
            # launches), another kernel than the slot's key launches
            stock = fi.nq.nvfp4_quantize_per_token_cute_dsl
            fi.nq.nvfp4_quantize_per_token_cute_dsl = lambda *a, **k: stock(
                *a, **{**k, "enable_pdl": False}
            )

        variant = (
            f"under [('bfloat16', {H}, 2, False, False, None, False, 32, False, 0, 0)]"
        )
        for mutate, needle in (
            (without_cute_dsl_quantize, "does not import"),
            (without_getter, "has no _get_compiled_kernel_nvfp4_per_token"),
            (other_bytes, "differ from FlashInfer's nvfp4_quantize"),
            (without_pdl, variant),
        ):
            bound, _, fi = self._build(fi_mutate=[mutate])
            self.assertEqual(bound.widths, (), needle)
            self.assertIn(needle, bound.reason)
        # a variant of the same bytes shows only in the key FlashInfer compiles under;
        # the build leaves FlashInfer's getter as it found it
        self.assertNotIn("differ from FlashInfer's nvfp4_quantize", bound.reason)
        self.assertEqual(fi.nq._get_compiled_kernel_nvfp4_per_token, fi._compile)

    def test_none_on_every_rank_when_one_rank_misses(self):
        bound, _, _ = self._build(gathered=[["layer 7: the experts are odd"]])
        self.assertEqual(bound.widths, ())
        self.assertEqual(bound.reason, "rank 1: layer 7: the experts are odd")


if __name__ == "__main__":
    unittest.main()
