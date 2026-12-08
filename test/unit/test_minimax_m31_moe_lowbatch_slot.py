# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU checks of slot moe_lowbatch of the MiniMax M3.1 megakernel
(moe/moe_lowbatch.py), on the fake MoE pieces of moe_nofill's CPU test.

The slot's MoE step against SGLang's MiniMaxM3MoE.forward: SGLang's shared expert and
router GEMM on SGLang's streams, the kernels in place of the rest of the routed chain
(no top-k, dispatch, quantize or routed MoE launch, and no quantize beside the
router), and SGLang's deferred-finalize handoff over the kernels' buffers; the MoE
step taking the slot where the plan says and SGLang's module where a step misses a
precondition, each reason logged once; the layer checks at both intermediate widths
and each refusal; the build and its rank agreement; the compare line of the parity
switch. The launcher is checked in test_minimax_m31_low_batch_ffn.py and the kernels
on a GPU in test_minimax_m31_low_batch_ffn_kernels.py.
"""

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

pytest.importorskip("sglang.srt.layers.quantization.minimax_m3_nvfp4")

# the MoE fakes of the sibling slot's CPU test
import test_minimax_m31_moe_nofill_slot as nofill_tests  # noqa: E402
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import (  # noqa: E402
    MoeDeferredFinalize,
)
from sglang.srt.models.minimax_m3 import MiniMaxM3MoE  # noqa: E402
from sglang.test.test_utils import CustomTestCase  # noqa: E402

from sgl_nvidia_mega.minimax_m31 import moe as m31_moe  # noqa: E402
from sgl_nvidia_mega.minimax_m31 import plan as m31_plan  # noqa: E402
from sgl_nvidia_mega.minimax_m31 import spec as m31_spec  # noqa: E402
from sgl_nvidia_mega.minimax_m31.moe import moe_lowbatch as ml  # noqa: E402
from sgl_nvidia_mega.minimax_m31.moe import moe_nofill as mn  # noqa: E402

Trace, Streams = nofill_tests.Trace, nofill_tests.Streams
rows = nofill_tests.rows
H, TOP_K = nofill_tests.H, nofill_tests.TOP_K
LOWBATCH = m31_plan.Slots(moe_lowbatch=True)


class Routed:
    """A layer's ``RoutedMoe`` on CPU: its buffers, and a ``run`` that records the
    launch and writes a triple that depends on its inputs."""

    def __init__(self, trace, streams, max_rows=32):
        self.trace, self.streams = trace, streams
        self.buffers = SimpleNamespace(
            max_rows=max_rows,
            output=torch.zeros(max_rows * TOP_K, H, dtype=torch.bfloat16),
            weights=torch.zeros(max_rows, TOP_K, dtype=torch.bfloat16),
            permuted=torch.zeros(max_rows, TOP_K, dtype=torch.int32),
        )
        self.runs = []

    def run(self, x, logits):
        m = x.shape[0]
        self.trace.add("lowbatch", self.streams.current.name, m)
        self.runs.append((x, logits))
        b = self.buffers
        b.output[: m * TOP_K] = x.repeat_interleave(TOP_K, 0) * 2
        b.weights[:m] = logits.topk(TOP_K, dim=-1).values.softmax(-1)
        b.permuted[:m] = torch.arange(m * TOP_K, dtype=torch.int32).view(m, TOP_K)
        return b.output[: m * TOP_K], b.weights[:m], b.permuted[:m]


def _calls(trace):
    """(what, stream) of each recorded call."""
    return [c[:2] for c in trace]


class TestLowBatchMoe(CustomTestCase):
    """moe_lowbatch.forward against SGLang's MiniMaxM3MoE.forward on the same pieces."""

    def _run(self, *, capturing, m=8, alt=True, overlap=False):
        out = {}
        for path in ("stock", "slot"):
            trace = Trace()
            streams = Streams(trace)
            fi = nofill_tests.FakeFlashInfer(trace, streams)
            mlp = nofill_tests.Moe(trace, streams, alt=alt, overlap=overlap)
            routed = Routed(trace, streams)
            x = rows(m)
            with fi.installed(), nofill_tests.runtime(streams, capturing=capturing):
                if path == "stock":
                    result = mlp(x, forward_batch=None)
                else:
                    result = ml.forward(mlp, x, routed)
            out[path] = SimpleNamespace(
                trace=trace.calls, result=result, routed=routed, mlp=mlp, x=x
            )
        return out["stock"], out["slot"]

    def _check_handoff(self, stock, slot, m):
        result = slot.result
        self.assertIsInstance(result, MoeDeferredFinalize)
        b = slot.routed.buffers
        # the kernels' buffers, unfinalized, and SGLang's shared expert's output
        self.assertEqual(result.routed_output.data_ptr(), b.output.data_ptr())
        self.assertEqual(tuple(result.routed_output.shape), (m * TOP_K, H))
        self.assertEqual(result.expert_weights.data_ptr(), b.weights.data_ptr())
        self.assertEqual(result.permuted_indices.data_ptr(), b.permuted.data_ptr())
        self.assertEqual(tuple(result.expert_weights.shape), (m, TOP_K))
        self.assertEqual(tuple(result.permuted_indices.shape), (m, TOP_K))
        self.assertEqual(result.m, stock.result.m)
        self.assertTrue(
            torch.equal(result.gated_shared_output, stock.result.gated_shared_output)
        )
        # the kernels got the step's rows and SGLang's router logits
        ((x, logits),) = slot.routed.runs
        self.assertIs(x, slot.x)
        self.assertTrue(torch.equal(logits, slot.mlp._compute_router_logits(slot.x)))

    def test_capture_order_keeps_sglangs_streams(self):
        for overlap in (False, True):
            with self.subTest(router_quant_overlap=overlap):
                stock, slot = self._run(capturing=True, m=16, overlap=overlap)
                # SGLang: the shared expert on the current stream, the routed chain
                # forked; the slot: the same, with one launch sequence after the router
                self.assertEqual(
                    _calls(slot.trace),
                    [
                        ("wait_stream", "alt"),
                        ("shared", "main"),
                        ("enter", "alt"),
                        ("router", "alt"),
                        ("lowbatch", "alt"),
                        ("leave", "alt"),
                        ("wait_stream", "main"),
                    ],
                )
                self.assertEqual(
                    [c for c in _calls(stock.trace) if c[0] in ("shared", "router")],
                    [("shared", "main"), ("router", "alt")],
                )
                # nothing of the chain the kernels replace is launched, the quantize
                # SGLang overlaps with the router included
                replaced = {"topk", "dispatch", "quant_kernel", "routed_moe", "combine"}
                replaced |= {"nvfp4_quantize", "record_event", "wait_event"}
                self.assertFalse(replaced & {c[0] for c in slot.trace})
                if overlap:
                    self.assertIn("record_event", {c[0] for c in stock.trace})
                self._check_handoff(stock, slot, 16)

    def test_one_stream_outside_capture_or_without_an_alternate_stream(self):
        for capturing, alt in ((False, True), (True, False)):
            with self.subTest(capturing=capturing, alt=alt):
                stock, slot = self._run(capturing=capturing, alt=alt)
                self.assertEqual(
                    _calls(slot.trace)[:3],
                    [("shared", "main"), ("router", "main"), ("lowbatch", "main")],
                )
                self._check_handoff(stock, slot, 8)

    def test_the_handoff_finishes_as_sglangs_unfused_tail(self):
        """``finish`` (any reader other than the fused boundary) is SGLang's own
        finalize of the triple plus the shared expert's output."""
        trace = Trace()
        streams = Streams(trace)
        mlp = nofill_tests.Moe(trace, streams)
        routed = Routed(trace, streams)
        x = rows(8)
        seen = {}

        def finalize(deferred, shared):
            seen["deferred"], seen["shared"] = deferred, shared
            return "finalized"

        with (
            nofill_tests.runtime(streams, capturing=False),
            patch.object(
                nofill_tests.fit,
                "finalize_flashinfer_trtllm_deferred_output",
                finalize,
            ),
            patch.object(ml, "log_compare") as compare,
            patch("sglang.srt.layers.moe.utils.sum_post_experts_output", lambda t: t),
        ):
            result = ml.forward(mlp, x, routed)
            compare.assert_not_called()
            ml.forward(mlp, x, routed, compare=True)
            compare.assert_called_once()
            self.assertEqual(result.complete(), "finalized")
        self.assertEqual(seen["deferred"].top_k, TOP_K)
        self.assertEqual(
            seen["deferred"].gemm2_out.data_ptr(), routed.buffers.output.data_ptr()
        )
        self.assertIs(seen["shared"], result.gated_shared_output)


class TestMoeStep(CustomTestCase):
    """moe.step: the slot where planned and served, SGLang's module otherwise."""

    def setUp(self):
        ml._LOGGED.clear()

    def _step(self, *, slots=LOWBATCH, x=None, defer=True, server="", bound="built"):
        trace = Trace()
        streams = Streams(trace)
        model = nofill_tests.fake_model(trace, streams)
        layer = model.model.layers[1]
        moe = [layer for layer in model.model.layers if layer.is_layer_sparse]
        built = ml.Bound(
            widths=(8, 16, 24, 32),
            mlps={layer.layer_id: layer.mlp for layer in moe},
            routed={layer.layer_id: Routed(trace, streams) for layer in moe},
            columns=384,
        )
        bounds = {"built": built, "unbuilt": ml.Bound(reason="rank 1: no"), None: None}
        st = SimpleNamespace(
            slots=slots,
            bound={"moe_lowbatch": bounds[bound], "moe": None},
            fb="fb",
            compare=False,
        )
        x = rows(8) if x is None else x
        forward = Mock(return_value="lowbatch")
        logged = Mock(wraps=ml.log_fallback)
        with (
            nofill_tests.runtime(streams, defer=defer),
            patch.object(ml, "forward", forward),
            patch.object(ml, "log_fallback", logged),
            patch.object(ml, "server_reason", return_value=server),
            patch.object(
                MiniMaxM3MoE, "forward", lambda self, h, forward_batch: "stock"
            ),
        ):
            out = m31_moe.step(layer, x, st)
        return out, forward, layer, built, logged

    def test_the_slot_runs_where_planned(self):
        x = rows(16)
        out, forward, layer, built, logged = self._step(x=x)
        self.assertEqual(out, "lowbatch")
        logged.assert_not_called()
        forward.assert_called_once_with(
            layer.mlp, x, built.routed[layer.layer_id], compare=False
        )

    def test_another_plan_does_not_reach_it(self):
        for slots in (m31_plan.Slots(), m31_plan.Slots(mega=True)):
            out, forward, *_ = self._step(slots=slots)
            self.assertEqual(out, "stock")
            forward.assert_not_called()

    def test_a_step_that_misses_a_precondition_runs_sglangs_module(self):
        cases = (
            (dict(defer=False), "does not defer the MoE finalize"),
            (dict(server="EPLB reads the routed expert ids"), "EPLB"),
            (dict(bound="unbuilt"), "the slot is not built"),
            (dict(bound=None), "the slot is not built"),
            (dict(x=rows(40)), "contiguous bf16 rows the buffers take"),
            (dict(x=rows(8, dtype=torch.float32)), "contiguous bf16 rows"),
            (dict(x=rows(8)[:, ::2]), "contiguous bf16 rows"),
        )
        for kw, want in cases:
            with self.subTest(**{k: str(v)[:20] for k, v in kw.items()}):
                ml._LOGGED.clear()
                with self.assertLogs(ml.logger, level=logging.WARNING) as logs:
                    out, forward, _, _, logged = self._step(**kw)
                self.assertEqual(out, "stock")
                forward.assert_not_called()
                logged.assert_called_once()
                (line,) = logs.output
                self.assertIn("slot moe_lowbatch runs SGLang's MoE at layer 1", line)
                self.assertIn(want, line)

    def test_a_fallback_is_logged_once_per_reason(self):
        with self.assertLogs(ml.logger, level=logging.WARNING) as logs:
            for layer_id in (3, 4, 5):
                ml.log_fallback(layer_id, "why")
            ml.log_fallback(6, "another reason")
        self.assertEqual(len(logs.output), 2)

    def test_a_replaced_or_hooked_module_is_not_the_one_built_for(self):
        trace = Trace()
        streams = Streams(trace)
        model = nofill_tests.fake_model(trace, streams)
        layer = model.model.layers[1]
        bound = ml.Bound(
            widths=(8,),
            mlps={1: layer.mlp},
            routed={1: Routed(trace, streams)},
        )
        with (
            nofill_tests.runtime(streams),
            patch.object(ml, "server_reason", return_value=""),
        ):
            self.assertEqual(ml.fallback_reason(bound, layer, rows(8)), "")
            other = SimpleNamespace(layer_id=1, mlp=nofill_tests.Moe(trace, streams))
            self.assertIn(
                "not the module checked at build",
                ml.fallback_reason(bound, other, rows(8)),
            )
            layer.mlp.register_forward_hook(lambda *a: None)
            self.assertIn("hooks", ml.fallback_reason(bound, layer, rows(8)))
            self.assertEqual(
                ml.fallback_reason(
                    ml.Bound(widths=(8,), mlps={1: other.mlp}), other, 0
                ),
                "the layer has no kernels bound",
            )


# ------------------------------------------------------------------ the layer checks


def _weight(*shape, address=64):
    return SimpleNamespace(shape=shape, data_ptr=lambda: address)


def _layer(columns=768, **changes):
    """A layer as the checks read it, at the kernels' shapes."""
    topk_config = SimpleNamespace(
        scoring_func="sigmoid",
        renormalize=True,
        use_grouped_topk=False,
        num_shared_topk_slots=0,
        custom_routing_function=None,
        apply_routed_scaling_factor_on_output=True,
        allow_routed_experts_capture=True,
    )
    experts = SimpleNamespace(
        w13_weight=_weight(128, 2 * columns, 3072),
        w2_weight=_weight(128, 6144, columns // 2),
        g1_alphas=torch.ones(128),
        moe_runner_config=SimpleNamespace(
            gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=7.0, swiglu_limit=None
        ),
        _minimax_activation="swigluoai",
    )
    mlp = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=6144, num_local_experts=128, num_experts_per_tok=4
        ),
        experts=experts,
        e_score_correction_bias=torch.zeros(128),
        num_fused_shared_experts=0,
        topk=SimpleNamespace(topk_config=topk_config, is_draft=False),
        layer_id=3,
    )
    for path, value in changes.items():
        target, names = mlp, path.split("__")
        for name in names[:-1]:
            target = getattr(target, name)
        setattr(target, names[-1], value)
    return SimpleNamespace(layer_id=3, mlp=mlp)


@pytest.mark.parametrize("columns", [768, 384])
def test_a_tp4_or_tp8_ranks_layer_is_taken(columns):
    assert ml.layer_reasons(_layer(columns)) == []
    # the limit may come as the runner's clamp or as the config's
    swiglu = SimpleNamespace(
        gemm1_alpha=1.702, gemm1_beta=1.0, gemm1_clamp_limit=None, swiglu_limit=7.0
    )
    assert ml.layer_reasons(_layer(columns, experts__moe_runner_config=swiglu)) == []
    same = dict(experts__g1_alphas_up=torch.ones(128))
    assert ml.layer_reasons(_layer(columns, **same)) == []


@pytest.mark.parametrize(
    "changes, want",
    [
        (dict(config__hidden_size=4096), "config.hidden_size 4096 is not 6144"),
        (dict(config__num_local_experts=256), "config.num_local_experts 256"),
        (dict(config__num_experts_per_tok=6), "config.num_experts_per_tok 6"),
        (dict(e_score_correction_bias=None), "no routing bias"),
        (dict(num_fused_shared_experts=1), "fused into the routed experts"),
        (dict(topk__topk_config__scoring_func="softmax"), "renormalized sigmoid"),
        (dict(topk__topk_config__renormalize=False), "renormalized sigmoid"),
        (dict(topk__topk_config__use_grouped_topk=True), "renormalized sigmoid"),
        (dict(topk__topk_config__num_shared_topk_slots=1), "renormalized sigmoid"),
        (
            dict(topk__topk_config__custom_routing_function=len),
            "renormalized sigmoid",
        ),
        (
            dict(topk__topk_config__apply_routed_scaling_factor_on_output=False),
            "scaling factor in its weights",
        ),
        (dict(topk__enable_waterfill=True), "renormalized sigmoid"),
        (dict(experts___minimax_activation="silu"), "not SwiGLU-OAI"),
        (
            dict(
                experts__moe_runner_config=SimpleNamespace(
                    gemm1_alpha=1.0,
                    gemm1_beta=1.0,
                    gemm1_clamp_limit=7.0,
                    swiglu_limit=None,
                )
            ),
            "alpha 1.702 and limit 7",
        ),
        (
            dict(
                experts__moe_runner_config=SimpleNamespace(
                    gemm1_alpha=1.702,
                    gemm1_beta=1.0,
                    gemm1_clamp_limit=None,
                    swiglu_limit=10.0,
                )
            ),
            "alpha 1.702 and limit 7",
        ),
        (
            dict(experts__w2_weight=_weight(128, 6144, 96)),
            "192 intermediate columns a rank: the kernels are built for 768 or 384",
        ),
        (dict(experts__w13_weight=_weight(128, 1536, 3200)), "are not (128, 1536"),
        (dict(experts__w13_weight=_weight(128, 1536, 3072, address=16)), "aligned"),
        (dict(experts__g1_alphas_up=torch.zeros(128)), "different global scales"),
    ],
)
def test_each_layer_refusal_names_its_reason(changes, want):
    (why,) = ml.layer_reasons(_layer(**changes))
    assert want in why


def test_the_4over6_quantization_is_refused():
    from sglang.srt.environ import envs

    with envs.FLASHINFER_NVFP4_4OVER6.override(True):
        (why,) = ml.layer_reasons(_layer())
    assert "FLASHINFER_NVFP4_4OVER6" in why


@pytest.mark.parametrize(
    "state, want",
    [
        ({}, ""),
        (dict(eplb=True), "EPLB"),
        (dict(recorder=object()), "expert distribution recorder"),
        (dict(placement=object()), "placement map"),
        (dict(simulation=True), "routing simulation"),
        (dict(capturer=object()), "routed-expert capture"),
        (dict(deterministic=True), "deterministic inference"),
        (dict(lora=True), "LoRA"),
    ],
)
def test_a_server_that_needs_the_expert_ids_keeps_sglangs_routing(state, want):
    """The kernels return no expert ids and apply no placement map or adapter: with a
    reader of them on, the step is SGLang's (the same on every rank: host state)."""
    from sglang.srt import runtime_context
    from sglang.srt.eplb import expert_distribution, expert_location_dispatch
    from sglang.srt.layers.moe import topk
    from sglang.srt.state_capturer import routed_experts

    noop = expert_distribution._ExpertDistributionRecorderNoop.__new__(
        expert_distribution._ExpertDistributionRecorderNoop
    )
    exec_bag = SimpleNamespace(
        moe=SimpleNamespace(enable_eplb=state.get("eplb", False)),
        deterministic=SimpleNamespace(
            enable_deterministic_inference=state.get("deterministic", False)
        ),
    )
    with (
        patch.object(runtime_context, "get_exec", lambda: exec_bag),
        patch.object(
            runtime_context,
            "get_lora",
            lambda: SimpleNamespace(enable_lora=state.get("lora", False)),
        ),
        patch.object(
            expert_distribution,
            "get_global_expert_distribution_recorder",
            lambda: state.get("recorder", noop),
        ),
        patch.object(
            expert_location_dispatch.ExpertLocationDispatchInfo,
            "init_new",
            lambda layer_id, is_draft=False: state.get("placement"),
        ),
        patch.object(
            topk, "routing_simulation_enabled", lambda: state.get("simulation", False)
        ),
        patch.object(
            routed_experts, "get_global_experts_capturer", lambda: state.get("capturer")
        ),
    ):
        why = ml.server_reason(_layer().mlp)
        assert (want in why) if want else why == ""
        if "capturer" in state:
            # a layer that does not allow the capture has nothing to hand it
            off = _layer(topk__topk_config__allow_routed_experts_capture=False)
            assert ml.server_reason(off.mlp) == ""


# --------------------------------------------------------------------------- the build


class TestBuild(CustomTestCase):
    def _build(self, widths=(8, 16, 24, 32, 40, 48), *, ranks=None, shape=(), **kw):
        trace = Trace()
        streams = Streams(trace)
        model = nofill_tests.fake_model(trace, streams, **kw)
        ffn = SimpleNamespace(
            compile_kernels=Mock(return_value=SimpleNamespace(columns=32)),
            Buffers=Mock(
                side_effect=lambda rows, columns, device: SimpleNamespace(
                    max_rows=rows, columns=columns, nbytes=lambda: 3 << 20
                )
            ),
            RoutedMoe=Mock(
                side_effect=lambda kernels, buffers, **w: SimpleNamespace(
                    kernels=kernels, buffers=buffers, weights=w
                )
            ),
        )
        for layer in model.model.layers:
            if layer.is_layer_sparse:
                layer.mlp.e_score_correction_bias = torch.nn.Parameter(torch.zeros(8))
                layer.mlp.routed_scaling_factor = 2.5
        with (
            nofill_tests.runtime(streams),
            patch.object(ml, "_ffn", lambda: ffn),
            patch.object(ml, "layer_reasons", lambda layer: list(shape)),
            patch.object(
                mn, "_gather", lambda mine: [mine] if ranks is None else ranks(mine)
            ),
        ):
            return ml.build(model, widths), model, ffn

    def test_it_serves_the_built_widths_of_at_most_32_rows(self):
        with self.assertLogs(ml.logger, level=logging.INFO) as logs:
            built, model, ffn = self._build()
        self.assertEqual((built.widths, built.reason), ((8, 16, 24, 32), ""))
        self.assertTrue(built.serves(32) and not built.serves(40))
        moe = [layer for layer in model.model.layers if layer.is_layer_sparse]
        self.assertEqual(sorted(built.routed), [layer.layer_id for layer in moe])
        self.assertEqual(built.columns, 32)
        # the kernels of the rank's width, once, for its widest served step; every
        # layer its own buffers and its own weights, read in place
        ffn.compile_kernels.assert_called_once_with(None, 32, 32)
        self.assertEqual(ffn.Buffers.call_count, len(moe))
        buffers = {id(r.buffers) for r in built.routed.values()}
        self.assertEqual(len(buffers), len(moe))
        for layer in moe:
            routed, experts = built.routed[layer.layer_id], layer.mlp.experts
            self.assertIs(built.mlps[layer.layer_id], layer.mlp)
            self.assertEqual(routed.buffers.max_rows, 32)
            for name, tensor in (
                ("w13", experts.w13_weight),
                ("w13_scale", experts.w13_weight_scale),
                ("w2", experts.w2_weight),
                ("w2_scale", experts.w2_weight_scale),
                ("alpha1", experts.g1_alphas),
                ("alpha2", experts.g2_alphas),
                ("bias", layer.mlp.e_score_correction_bias),
            ):
                self.assertEqual(routed.weights[name].data_ptr(), tensor.data_ptr())
            self.assertEqual(routed.weights["routed_scaling_factor"], 2.5)
        (line,) = logs.output
        self.assertIn("slot moe_lowbatch on 3 MoE layers at 8-32 rows", line)
        self.assertIn("32 intermediate columns a rank, 3.0 MiB", line)

    def test_a_narrower_server_builds_narrower_buffers(self):
        built, _, ffn = self._build(widths=(8, 16))
        self.assertEqual(built.widths, (8, 16))
        ffn.compile_kernels.assert_called_once_with(None, 32, 16)

    def test_no_width_of_at_most_32_rows_serves_none(self):
        with self.assertLogs(ml.logger, level=logging.WARNING):
            built, _, ffn = self._build(widths=(40, 48))
        self.assertEqual(built.widths, ())
        self.assertIn("no built width of [40, 48] has at most 32 rows", built.reason)
        ffn.compile_kernels.assert_not_called()

    def test_a_layer_off_the_chain_or_the_shapes_serves_none(self):
        with self.assertLogs(ml.logger, level=logging.WARNING) as logs:
            built, _, ffn = self._build(shape=("the router has no routing bias",))
        self.assertEqual(built.widths, ())
        self.assertIn("rank 0: layer 1: the router has no routing bias", built.reason)
        self.assertIn("slot moe_lowbatch serves no width", logs.output[0])
        ffn.compile_kernels.assert_not_called()
        # the chain the kernels replace is moe_nofill's check: a padded weight
        with self.assertLogs(ml.logger, level=logging.WARNING):
            built, _, _ = self._build(weight_hidden=2 * H)
        self.assertIn("padded past hidden size", built.reason)

    def test_one_ranks_failure_turns_the_slot_off_on_every_rank(self):
        with self.assertLogs(ml.logger, level=logging.WARNING):
            built, _, _ = self._build(ranks=lambda mine: [mine, ["no CuTe DSL"]])
        self.assertEqual((built.widths, built.routed), ((), {}))
        self.assertEqual(built.reason, "rank 1: no CuTe DSL")

    def test_a_compile_error_is_a_reason_not_a_crash(self):
        trace = Trace()
        streams = Streams(trace)
        model = nofill_tests.fake_model(trace, streams)
        ffn = SimpleNamespace(compile_kernels=Mock(side_effect=RuntimeError("ptxas")))
        with (
            nofill_tests.runtime(streams),
            patch.object(ml, "_ffn", lambda: ffn),
            patch.object(ml, "layer_reasons", lambda layer: []),
            patch.object(mn, "_gather", lambda mine: [mine]),
            self.assertLogs(ml.logger, level=logging.WARNING),
        ):
            built = ml.build(model, (8, 16))
        self.assertEqual(built.reason, "rank 0: RuntimeError: ptxas")


# ------------------------------------------------------------------- the parity line


def _deferred(gemm2, weights, index):
    return SimpleNamespace(
        gemm2_out=gemm2,
        expert_weights=weights,
        expanded_idx_to_permuted_idx=index,
        top_k=weights.shape[1],
    )


class TestCompare(CustomTestCase):
    def test_finalized_is_the_weighted_sum_of_each_rows_permuted_rows(self):
        gemm2 = torch.arange(24, dtype=torch.float32).view(8, 3).to(torch.bfloat16)
        weights = torch.tensor([[1.0, 0.5], [2.0, 0.0], [9.0, 9.0]]).to(torch.bfloat16)
        index = torch.tensor([[7, 0], [3, 3], [1, 1]], dtype=torch.int32)
        got = ml.finalized(_deferred(gemm2, weights, index), rows=2)
        want = torch.stack(
            [gemm2[7].float() + 0.5 * gemm2[0].float(), 2.0 * gemm2[3].float()]
        )
        self.assertTrue(torch.equal(got, want))

    def test_the_line_names_the_layer_and_a_low_cosine_is_always_logged(self):
        tolerance = m31_spec.LOWBATCH_TOLERANCES["lowbatch.moe.cosine.min"]
        self.assertEqual(tolerance, 0.9999)
        x = rows(2)
        gemm2 = torch.randn(8, H).to(torch.bfloat16)
        weights = torch.rand(2, TOP_K).to(torch.bfloat16)
        index = torch.arange(8, dtype=torch.int32).view(2, TOP_K)
        same = _deferred(gemm2, weights, index)
        other = _deferred(-gemm2, weights, index)
        mlp = SimpleNamespace(
            layer_id=9,
            _compute_router_logits=lambda x: "logits",
            topk=lambda x, logits: "topk",
            experts=SimpleNamespace(forward_deferred_finalize=lambda x, topk: same),
        )
        with (
            patch.object(ml, "_COMPARED", 0),
            self.assertLogs(ml.logger, level=logging.INFO) as logs,
        ):
            ml.log_compare(mlp, x, same)
        (line,) = logs.output
        self.assertIn("NVIDIA megakernel parity lowbatch moe layer=9 rows=2", line)
        self.assertIn("cosine=1.000000", line)
        # past the first lines only a step under the declared cosine is logged
        with patch.object(ml, "_COMPARED", ml.COMPARE_LINES):
            with self.assertNoLogs(ml.logger, level=logging.INFO):
                ml.log_compare(mlp, x, same)
            with self.assertLogs(ml.logger, level=logging.INFO) as logs:
                ml.log_compare(mlp, x, other)
        self.assertIn("cosine=-1.000000", logs.output[0])


if __name__ == "__main__":
    unittest.main()
