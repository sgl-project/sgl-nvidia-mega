# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of slot moe_lowbatch of the MiniMax M3.1 megakernel (moe/moe_lowbatch.py).

On moe_nofill's fake MoE pieces (test_minimax_m31_moe_nofill_slot.py), with the
low-batch kernels replaced by recording fakes: the slot's step forks the shared expert
onto the layer's alternate stream, runs SGLang's router GEMM and the routed kernels on
the current stream, joins, and hands the kernels' outputs over as SGLang's deferred
finalize; the MoE step takes it where the plan says and runs SGLang's module when a
precondition fails; the build serves every width of at most 32 rows when every layer
takes the slot on every rank, and none otherwise, naming why. The kernels themselves
are checked on GPU by test_minimax_m31_low_batch_ffn_kernels.py (against a reference
and SGLang's own MoE) and in a server by the composition check
(SGLANG_NVIDIA_MEGAKERNEL_PARITY=1) at every width the slot serves.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("sglang.srt.layers.quantization.minimax_m3_nvfp4")

# the MoE fakes of the sibling slot's CPU test
import test_minimax_m31_moe_nofill_slot as nofill_tests  # noqa: E402
from sglang.srt import runtime_context  # noqa: E402
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod  # noqa: E402
from sglang.srt.models import minimax_m3 as m3  # noqa: E402
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

from sgl_nvidia_mega.minimax_m31 import moe as m31_moe  # noqa: E402
from sgl_nvidia_mega.minimax_m31 import plan as m31_plan  # noqa: E402
from sgl_nvidia_mega.minimax_m31.moe import moe_lowbatch as ml  # noqa: E402

Trace, Streams = nofill_tests.Trace, nofill_tests.Streams
H, E, TOP_K = nofill_tests.H, nofill_tests.E, nofill_tests.TOP_K
COLUMNS = nofill_tests.I  # the fake experts' intermediate columns
rows = nofill_tests.rows
WIDTHS = tuple(range(8, 129, 8))


class FakeKernels:
    """The low-batch kernels: record the stream each runs on, return tensors of the
    shapes the real ones do, deterministic in their inputs."""

    def __init__(self, trace, streams, columns=COLUMNS):
        self.trace, self.streams, self.columns = trace, streams, columns
        self.warmed = []

    def routed(self, x, logits, op):
        self.trace.add("lb_routed", self.streams.current.name, tuple(x.shape))
        m = x.shape[0]
        out = (x.float() * 2).repeat(TOP_K, 1).to(torch.bfloat16)
        weights = logits[:, :TOP_K].softmax(-1)
        permuted = torch.arange(m * TOP_K, dtype=torch.int32).view(m, TOP_K)
        return out, weights, permuted

    def shared(self, x, op):
        self.trace.add("lb_shared", self.streams.current.name, tuple(x.shape))
        return x * 0.5

    def warm_up(self, op, widths):
        self.warmed.append(tuple(widths))


def _linear(n, k):
    method = object.__new__(Fp8LinearMethod)
    method.use_mxfp8, method.convert_mxfp8_to_block = True, False
    method.mxfp8_dense_backend = SimpleNamespace(
        is_flashinfer_cutedsl=lambda: True, is_flashinfer_cutlass=lambda: False
    )
    return SimpleNamespace(
        quant_method=method,
        weight=torch.zeros(n, k, dtype=torch.float8_e4m3fn),
        weight_scale_inv_swizzled=torch.zeros(n * k // 32, dtype=torch.uint8),
    )


def _lowbatch_ready(mlp):
    """moe_nofill's fake MoE with what the low-batch kernels also read: renormalized
    sigmoid top-4 with an FP32 correction bias, SwiGLU-OAI experts and an MXFP8
    shared expert on FlashInfer's CuTe DSL GEMM."""
    mlp.routed_scaling_factor = 2.5
    mlp.e_score_correction_bias = torch.zeros(E, dtype=torch.float32)
    mlp.trtllm_decode_with_mega_moe = False
    mlp.layer_id = getattr(mlp, "layer_id", 0)
    mlp.topk.is_draft, mlp.topk.enable_waterfill = False, False
    mlp.topk.topk_config = SimpleNamespace(
        scoring_func="sigmoid",
        top_k=TOP_K,
        renormalize=True,
        use_grouped_topk=False,
        custom_routing_function=None,
        sqrtsoftplus_log1p=False,
        apply_routed_scaling_factor_on_output=True,
        routed_scaling_factor=2.5,
        correction_bias=mlp.e_score_correction_bias,
    )
    mlp.experts._minimax_activation = "swigluoai"
    shared = mlp.shared_experts
    shared.swiglu_alpha, shared.swiglu_limit = 1.702, 7.0
    shared.gate_up_proj, shared.down_proj = _linear(2 * COLUMNS, H), _linear(H, COLUMNS)
    return mlp


def fake_model(trace, streams, **kw):
    model = nofill_tests.fake_model(trace, streams, **kw)
    for layer in model.model.layers:
        if layer.is_layer_sparse:
            layer.mlp.layer_id = layer.layer_id
            _lowbatch_ready(layer.mlp)
    return model


@contextlib.contextmanager
def runtime(streams, *, defer=True, sp=False, env=None, **args):
    """moe_nofill's runtime fakes, the kernels' shapes at the fake's size, and the
    server arguments the slot reads (``args`` sets one)."""
    server = SimpleNamespace(
        enable_eplb=False,
        ep_num_redundant_experts=0,
        expert_distribution_recorder_mode=None,
        enable_return_routed_experts=False,
        enable_deterministic_inference=False,
        enable_torch_compile=False,
    )
    for name, value in args.items():
        setattr(server, name, value)
    with contextlib.ExitStack() as stack:
        stack.enter_context(nofill_tests.runtime(streams, env=env))
        for target, name, value in (
            (
                m3,
                "get_forward",
                lambda: SimpleNamespace(defer_moe_finalize=defer, sp_active=sp),
            ),
            (runtime_context, "get_server_args", lambda: server),
            (ml.shapes, "HIDDEN", H),
            (ml.shapes, "EXPERTS", E),
            (ml.shapes, "COLUMNS", (COLUMNS,)),
        ):
            stack.enter_context(patch.object(target, name, value))
        yield


def _bound(model, kernels):
    sparse = [layer for layer in model.model.layers if layer.is_layer_sparse]
    return ml.Bound(
        widths=(8, 16, 24, 32),
        kernels=kernels,
        ops={layer.layer_id: ml.LayerFfn(layer.mlp) for layer in sparse},
        mlps={layer.layer_id: layer.mlp for layer in sparse},
    )


class TestLowBatchStep(CustomTestCase):
    """moe_lowbatch.forward: the streams and the handoff."""

    def _run(self, *, alt=True, m=16):
        trace = Trace()
        streams = Streams(trace)
        model = fake_model(trace, streams, alt=alt)
        layer = model.model.layers[1]
        kernels = FakeKernels(trace, streams)
        x = rows(m)
        with runtime(streams):
            op = ml.LayerFfn(layer.mlp)
            out = ml.forward(layer.mlp, x, op, kernels)
        return trace.calls, out, x, layer.mlp

    def test_shared_on_the_alt_stream_beside_the_routed_chain(self):
        calls, out, x, mlp = self._run()
        self.assertEqual(
            [c[:2] for c in calls],
            [
                ("wait_stream", "alt"),
                ("enter", "alt"),
                ("lb_shared", "alt"),
                ("leave", "alt"),
                ("router", "main"),
                ("lb_routed", "main"),
                ("wait_stream", "main"),
            ],
        )
        # the joins: alt waits for main before the fork, main for alt after
        self.assertEqual(calls[0], ("wait_stream", "alt", "main"))
        self.assertEqual(calls[-1], ("wait_stream", "main", "alt"))

    def test_one_stream_without_an_alt_stream(self):
        calls, _, _, _ = self._run(alt=False)
        self.assertEqual(
            [c[:2] for c in calls],
            [("lb_shared", "main"), ("router", "main"), ("lb_routed", "main")],
        )

    def test_the_handoff_is_sglangs_deferred_finalize(self):
        _, out, x, mlp = self._run(m=24)
        self.assertEqual(type(out).__name__, "MoeDeferredFinalize")
        self.assertEqual(out.m, 24)
        self.assertEqual(tuple(out.routed_output.shape), (24 * TOP_K, H))
        self.assertTrue(torch.equal(out.gated_shared_output, x * 0.5))
        # the kernels' weights come from SGLang's router logits, FP32
        logits = x.float() @ mlp.router
        self.assertTrue(torch.equal(out.expert_weights, logits[:, :TOP_K].softmax(-1)))
        self.assertTrue(
            torch.equal(
                out.permuted_indices,
                torch.arange(24 * TOP_K, dtype=torch.int32).view(24, TOP_K),
            )
        )


class TestStepFallback(CustomTestCase):
    """moe.step: the slot when planned and its preconditions hold, else SGLang's
    module call."""

    def _step(self, *, slot=True, layer_id=1, x=None, bound="built", mutate=(), **rt):
        trace = Trace()
        streams = Streams(trace)
        model = fake_model(trace, streams)
        kernels = FakeKernels(trace, streams)
        layer = model.model.layers[layer_id]
        with runtime(streams, **rt):
            bound = _bound(model, kernels) if bound == "built" else bound
            for f in mutate:
                f(layer)
            st = SimpleNamespace(
                slots=m31_plan.Slots(moe_lowbatch=slot), bound={"moe_lowbatch": bound}
            )
            st.fb = "fb"
            x = rows(16) if x is None else x
            called = []

            def stock(self, hidden_states, forward_batch):
                called.append(forward_batch)
                return "stock"

            why = ml.fallback_reason(bound, layer, x) if layer.is_layer_sparse else ""
            with patch.object(MiniMaxM3MoE, "forward", stock):
                out = m31_moe.step(layer, x, st)
        launched = [c[0] for c in trace.calls if c[0].startswith("lb_")]
        return out, called, why, launched

    def test_the_slot_runs_when_planned(self):
        out, called, why, launched = self._step()
        self.assertEqual((called, why), ([], ""))
        self.assertEqual(type(out).__name__, "MoeDeferredFinalize")
        self.assertEqual(launched, ["lb_shared", "lb_routed"])

    def test_slot_off_or_dense_layer_run_sglangs_module(self):
        out, called, _, launched = self._step(slot=False)
        self.assertEqual((out, called, launched), ("stock", ["fb"], []))
        out, _, _, launched = self._step(layer_id=0)
        self.assertTrue(torch.equal(out, rows(16) + 1))
        self.assertEqual(launched, [])

    def test_a_missed_precondition_runs_sglangs_module(self):
        def moved(layer):
            layer.mlp.experts.w13_weight = torch.nn.Parameter(
                layer.mlp.experts.w13_weight.clone(), requires_grad=False
            )

        cases = {
            "not built": dict(bound=None),
            "built for no width": dict(bound=ml.Bound()),
            "not deferred": dict(defer=False),
            "sequence parallel": dict(sp=True),
            "too many rows": dict(x=rows(40)),
            "not contiguous": dict(x=rows(32)[::2]),
            "fp16": dict(x=rows(16, dtype=torch.float16)),
            "weights moved": dict(mutate=[moved]),
            "replaced module": dict(
                mutate=[
                    lambda layer: setattr(
                        layer, "mlp", _lowbatch_ready(nofill_tests.Moe(*_pieces()))
                    )
                ]
            ),
            "hooked": dict(
                mutate=[
                    lambda layer: layer.mlp.register_forward_pre_hook(lambda *a: None)
                ]
            ),
        }
        for name, kw in cases.items():
            out, called, why, launched = self._step(**kw)
            self.assertEqual((out, called), ("stock", ["fb"]), name)
            self.assertTrue(why, name)
            self.assertEqual(launched, [], name)


def _pieces():
    trace = Trace()
    return trace, Streams(trace)


class TestBuild(CustomTestCase):
    def _build(self, *, widths=WIDTHS, gathered=None, mutate=(), env=None, **args):
        trace = Trace()
        streams = Streams(trace)
        model = fake_model(trace, streams)
        for f in mutate:
            f(model)
        made = []

        def kernels(device, columns):
            k = FakeKernels(trace, streams, columns)
            made.append((device, columns, k))
            return k

        def gather(obj):
            return [obj] + list(gathered or [])

        with (
            runtime(streams, env=env, **args),
            patch.object(ml, "Kernels", kernels),
            patch.object(ml, "_gather", gather),
        ):
            return ml.build(model, widths), model, made

    def test_every_width_up_to_32_rows_when_every_layer_takes_it(self):
        bound, model, made = self._build()
        self.assertEqual(bound.reason, "")
        self.assertEqual(bound.widths, (8, 16, 24, 32))
        self.assertTrue(all(m31_moe.serves(bound, w) for w in (8, 16, 24, 32)))
        self.assertFalse(m31_moe.serves(bound, 40))
        moe = [layer for layer in model.model.layers if layer.is_layer_sparse]
        self.assertEqual(bound.mlps, {layer.layer_id: layer.mlp for layer in moe})
        self.assertEqual(sorted(bound.ops), [layer.layer_id for layer in moe])
        # one set of kernels, compiled for the layers' columns and launched once at
        # the served widths before any capture
        ((device, columns, kernels),) = made
        self.assertEqual((columns, kernels.warmed), (COLUMNS, [(8, 16, 24, 32)]))
        self.assertIs(bound.kernels, kernels)
        # not requested: no build
        self.assertIsNone(m31_moe.build_lowbatch(model, WIDTHS, frozenset()))

    def test_none_without_a_width_it_is_built_for(self):
        bound, _, made = self._build(widths=(40, 48))
        self.assertEqual((bound.widths, made), ((), []))
        self.assertIn("no width of [40, 48] is at most 32 rows", bound.reason)

    def test_none_when_a_layer_or_the_server_misses_it(self):
        def on_mlp(f, i=2):
            return dict(mutate=[lambda model: f(model.model.layers[i].mlp)])

        def topk(name, value):
            return on_mlp(lambda mlp: setattr(mlp.topk.topk_config, name, value))

        cases = {
            # moe_nofill's chain: SGLang's TRT-LLM routed experts at EP 1
            "expert parallelism": on_mlp(
                lambda mlp: setattr(mlp.experts, "moe_ep_size", 2)
            ),
            "MegaMoE": on_mlp(
                lambda mlp: setattr(mlp, "trtllm_decode_with_mega_moe", True)
            ),
            "no separate shared expert": on_mlp(
                lambda mlp: setattr(mlp, "num_fused_shared_experts", 1)
            ),
            "not renormalized sigmoid top-4": topk("scoring_func", "softmax"),
            "a draft's": on_mlp(lambda mlp: setattr(mlp.topk, "is_draft", True)),
            "score correction bias": on_mlp(
                lambda mlp: setattr(mlp, "e_score_correction_bias", None)
            ),
            "not swigluoai": on_mlp(
                lambda mlp: setattr(mlp.experts, "_minimax_activation", "silu")
            ),
            "intermediate columns per rank": on_mlp(
                lambda mlp: setattr(mlp.experts, "intermediate_size_per_partition", 64)
            ),
            "SwiGLU-OAI constants": on_mlp(
                lambda mlp: setattr(mlp.shared_experts, "swiglu_limit", 6.0)
            ),
            "not MXFP8 on FlashInfer's CuTe DSL or CUTLASS": on_mlp(
                lambda mlp: setattr(
                    mlp.shared_experts.down_proj.quant_method,
                    "mxfp8_dense_backend",
                    None,
                )
            ),
            "MXFP8 layout": on_mlp(
                lambda mlp: setattr(
                    mlp.shared_experts.gate_up_proj,
                    "weight",
                    torch.zeros(COLUMNS, H, dtype=torch.float8_e4m3fn),
                )
            ),
        }
        for needle, kw in cases.items():
            bound, _, made = self._build(**kw)
            self.assertEqual((bound.widths, made), ((), []), needle)
            self.assertIn(needle, bound.reason)
            self.assertIn("rank 0: layer 2: ", bound.reason)
            self.assertFalse(m31_moe.serves(bound, 16))
        # what the server turns on: SGLang's top-k records the routing for these
        for needle, kw in {
            "EPLB is enabled": dict(enable_eplb=True),
            "the expert distribution recorder": dict(
                expert_distribution_recorder_mode="stat"
            ),
            "routed-expert capture": dict(enable_return_routed_experts=True),
            "deterministic inference": dict(enable_deterministic_inference=True),
            "FLASHINFER_NVFP4_4OVER6": dict(env={"FLASHINFER_NVFP4_4OVER6": "1"}),
        }.items():
            bound, _, made = self._build(**kw)
            self.assertEqual((bound.widths, made), ((), []), needle)
            self.assertIn(needle, bound.reason)

    def test_none_on_every_rank_when_one_rank_misses(self):
        bound, _, _ = self._build(gathered=[["layer 7: the experts are odd"]])
        self.assertEqual(bound.widths, ())
        self.assertEqual(bound.reason, "rank 1: layer 7: the experts are odd")


if __name__ == "__main__":
    unittest.main()
