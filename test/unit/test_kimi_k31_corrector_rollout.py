# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The megakernel rollout of a transformer-corrector draft on CPU: where it runs (its
refusals), what its sampler wraps of SGLang's, and how the K3.1 DFlash runtime picks it.
The rollout's numerics against SGLang's are a CUDA case (skipped on CPU)."""

import importlib.util
import os
import types
import unittest
from unittest.mock import patch

import torch
from test_kimi_k31_split_merge import K31DFlashRuntimeCorrectorDraft
from torch import nn

# SGLang's Domino transformer corrector (sgl-project/sglang#52165); without it a
# corrector draft never reaches the megakernel, so these cases skip.
HAS_CORRECTOR = (
    importlib.util.find_spec("sglang.srt.speculative.domino_corrector") is not None
)


def _tiny_stock(
    *,
    width=256,
    heads=4,
    window=256,
    vocab=4096,
    pool=2048,
    block=5,
    unary=0,
    sampled=True,
    max_bs=8,
):
    """SGLang's CorrectorDraftSampler's members, on a small real corrector (CPU)."""
    from sglang.srt.speculative.domino_corrector import TransformerCorrector

    hidden = 64
    corrector = TransformerCorrector(
        hidden,
        {"d_model": width, "heads": heads, "layers": 2, "context_window": window},
        1e-5,
    ).to(torch.bfloat16)
    embed_proj = nn.Sequential(
        nn.Linear(hidden + width, 256, bias=False),
        nn.SiLU(),
        nn.Linear(256, vocab, bias=False),
    ).to(torch.bfloat16)
    slots = block - 1
    return types.SimpleNamespace(
        corrector=corrector,
        embed_proj=embed_proj,
        token_inputs=torch.zeros((vocab, width), dtype=torch.bfloat16),
        # CorrectorContext.kv: [1 + slots x window, corrector layers, 2 x d_model]
        context=types.SimpleNamespace(
            kv=torch.zeros((1 + max_bs * window, 2, 2 * width), dtype=torch.bfloat16)
        ),
        lm_head="lm_head",
        tp_group="tp_group",
        vocab_size=vocab,
        block_size=block,
        num_unary_slots=unary,
        candidate_pool_size=pool,
        sampling_enabled=sampled,
        max_bs=max_bs,
        out=torch.zeros(max_bs * slots, dtype=torch.int64),
        candidate_out=torch.zeros((max_bs, slots, pool), dtype=torch.int64),
        q_out=torch.zeros((max_bs, slots, pool)),
        temperatures=torch.ones(max_bs),
        greedy_mask=torch.ones(max_bs, dtype=torch.bool),
        stage_sampling_params=lambda **kw: None,
    )


class CorrectorRolloutRefusals(unittest.TestCase):
    def setUp(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.draft.corrector_cluster import (
                ClusterRollout,
            )
        except ImportError as e:  # no CuTe DSL on this runner
            self.skipTest(f"no rollout module: {e}")
        self.refusals = ClusterRollout.refusals
        self.served = dict(
            width=256,
            heads=4,
            head_dim=64,
            slots=4,
            pool=2048,
            window=256,
            emb=256,
            max_bs=8,
            sms=148,
        )

    def test_the_v2_draft_is_served(self):
        """Kimi-K3.1-Dflash2-Preview-v2: d_model 256, 4 heads, window 256, emb 256,
        pool 2048, decode graphs 1..8, K4 and K7."""
        for slots in (4, 7):
            self.assertEqual(self.refusals(**{**self.served, "slots": slots}), [])

    def test_each_limit_is_named(self):
        cases = {
            "width": dict(width=192, heads=3),
            "4 x 64": dict(heads=8, head_dim=32),
            "candidate pool": dict(pool=1000),
            "context window": dict(window=200),
            "emb dim": dict(emb=128),
            "batch 32": dict(max_bs=32),
            "corrected slots": dict(slots=0),
            "SMs": dict(max_bs=8, sms=32),
        }
        for what, change in cases.items():
            with self.subTest(what=what):
                reasons = self.refusals(**{**self.served, **change})
                self.assertTrue(any(what in r for r in reasons), reasons)

    def test_every_reason_is_listed(self):
        reasons = self.refusals(
            **{**self.served, "pool": 1000, "window": 200, "emb": 128}
        )
        self.assertEqual(len(reasons), 3, reasons)


class _FakeRollout:
    """The CuTe rollout's constructor arguments (its compile needs the CUDA toolchain)."""

    built = []

    def __init__(self, **kw):
        _FakeRollout.built.append(kw)
        self.kw = kw


def _patch_cuda_parts(test, head_why=("one rank (no exchange)",)):
    from sgl_nvidia_mega.kimi_k31.dflash import corrector

    # the real refusals; only the constructor (the CuTe compile) is faked
    _FakeRollout.refusals = staticmethod(corrector.ClusterRollout.refusals)
    rollout = patch.object(corrector, "ClusterRollout", _FakeRollout)
    rollout.start()
    test.addCleanup(rollout.stop)
    build = patch.object(
        corrector.CorrectorPoolHead, "build", lambda **kw: (None, list(head_why))
    )
    build.start()
    test.addCleanup(build.stop)
    _FakeRollout.built.clear()


@unittest.skipUnless(HAS_CORRECTOR, "SGLang without the Domino corrector")
class MegakernelCorrectorSampler(unittest.TestCase):
    def setUp(self):
        try:
            from sgl_nvidia_mega.kimi_k31.dflash import corrector
        except ImportError as e:
            self.skipTest(f"no corrector module: {e}")
        self.mod = corrector
        _patch_cuda_parts(self)

    def test_it_wraps_sglangs_sampler_and_its_buffers(self):
        stock = _tiny_stock()
        sampler, why, head_why = self.mod.build_corrector_sampler(
            lambda max_bs: stock if max_bs == 8 else None, graph_bs=range(1, 9)
        )
        self.assertEqual(why, [])
        self.assertEqual(head_why, ["one rank (no exchange)"])
        self.assertIsNone(sampler._head)  # SGLang's head where the one-hop head refuses
        self.assertIs(sampler.out, stock.out)
        self.assertIs(sampler.candidate_out, stock.candidate_out)
        self.assertIs(sampler.q_out, stock.q_out)
        self.assertTrue(sampler.sampling_enabled)
        self.assertEqual(sampler.max_bs, 8)
        (kw,) = _FakeRollout.built
        self.assertEqual((kw["slots"], kw["pool"], kw["sampled"]), (4, 2048, True))
        self.assertIs(kw["token_inputs"], stock.token_inputs)
        self.assertIs(kw["corrector"], stock.corrector)
        # the projector's hidden columns, FP32 (SGLang's output head runs in FP32)
        self.assertTrue(
            torch.equal(
                sampler._hidden_head, stock.embed_proj[0].weight[:, :64].float()
            )
        )
        self.assertEqual(sampler._noise.numel(), 4 * 8 * 2048)

    def test_the_draft_graph_hook_hands_the_rollout_each_requests_anchor(self):
        """The anchors are the first ids of each request's block (a strided view of the
        draft batch's ids), handed over contiguous; the head is SGLang's here."""
        stock = _tiny_stock(sampled=False)
        bs, block = 3, 5
        stock.context = types.SimpleNamespace(
            kv=stock.context.kv,
            gather=lambda idx, pos: (
                torch.zeros((bs, 256, 2, 512), dtype=torch.bfloat16),
                torch.ones((bs, 256), dtype=torch.bool),
            ),
        )
        sampler, _, _ = self.mod.build_corrector_sampler(
            lambda max_bs: stock, graph_bs=[1, 2, 3]
        )
        runs = []
        sampler._rollout = types.SimpleNamespace(run=lambda **kw: runs.append(kw))
        pool = torch.arange(bs * 2048).view(bs, 2048) % 4096
        with patch.object(
            self.mod,
            "corrector_unary_scores",
            lambda *a, **k: (
                None,
                torch.zeros((bs, 4, 2048), dtype=torch.bfloat16),
                pool,
            ),
        ):
            ids = torch.arange(bs * block) + 100
            sampler.capture_hook(
                None,
                types.SimpleNamespace(
                    hidden_states=torch.zeros((bs * block, 64), dtype=torch.bfloat16)
                ),
                types.SimpleNamespace(
                    input_ids=ids,
                    req_pool_indices=torch.arange(bs),
                    positions=torch.arange(bs * block),
                ),
                bs * block,
            )
        (kw,) = runs
        self.assertEqual(kw["anchors"].stride(), (1,))
        self.assertEqual(kw["anchors"].tolist(), [100, 105, 110])
        self.assertTrue(kw["candidate_ids"].is_contiguous())
        self.assertEqual(tuple(kw["base"].shape), (bs, 4, 2048))

    def test_one_requests_anchor_is_handed_at_unit_stride(self):
        """A [1] view of the block ids keeps the block's stride through .contiguous();
        the hook hands the kernel a unit-stride copy."""
        stock = _tiny_stock(sampled=False)
        stock.context = types.SimpleNamespace(
            kv=stock.context.kv,
            gather=lambda idx, pos: (
                torch.zeros((1, 256, 2, 512), dtype=torch.bfloat16),
                torch.ones((1, 256), dtype=torch.bool),
            ),
        )
        sampler, _, _ = self.mod.build_corrector_sampler(
            lambda max_bs: stock, graph_bs=[1]
        )
        runs = []
        sampler._rollout = types.SimpleNamespace(run=lambda **kw: runs.append(kw))
        with patch.object(
            self.mod,
            "corrector_unary_scores",
            lambda *a, **k: (
                None,
                torch.zeros((1, 4, 2048), dtype=torch.bfloat16),
                torch.zeros((1, 2048), dtype=torch.int64),
            ),
        ):
            sampler.capture_hook(
                None,
                types.SimpleNamespace(
                    hidden_states=torch.zeros((5, 64), dtype=torch.bfloat16)
                ),
                types.SimpleNamespace(
                    input_ids=torch.arange(5) + 7,
                    req_pool_indices=torch.arange(1),
                    positions=torch.arange(5),
                ),
                5,
            )
        (kw,) = runs
        self.assertEqual(kw["anchors"].stride(), (1,))
        self.assertEqual(kw["anchors"].tolist(), [7])

    def test_a_greedy_only_sampler_stages_no_noise(self):
        sampler, why, _ = self.mod.build_corrector_sampler(
            lambda max_bs: _tiny_stock(sampled=False), graph_bs=[1, 2, 4]
        )
        self.assertEqual(why, [])
        self.assertFalse(sampler.sampling_enabled)
        self.assertEqual(sampler._noise.numel(), 1)

    def _staging_stock(self, bs, block, sampled):
        stock = _tiny_stock(sampled=sampled, block=block)
        calls = []

        def gather(idx, pos):
            calls.append(("gather", idx.tolist(), pos.tolist()))
            ctx = torch.arange(bs * 256 * 2 * 512, dtype=torch.float32)
            valid = torch.arange(bs * 256).view(bs, 256) % 3 != 0
            return ctx.view(bs, 256, 2, 512).to(torch.bfloat16), valid

        stock.context = types.SimpleNamespace(kv=stock.context.kv, gather=gather)
        return stock, calls

    def _hook(self, sampler, bs, block, scores):
        runs = []
        sampler._rollout = types.SimpleNamespace(run=lambda **kw: runs.append(kw))
        hidden = torch.randn((bs * block, 64)).to(torch.bfloat16)
        batch = types.SimpleNamespace(
            input_ids=torch.arange(bs * block) + 100,
            req_pool_indices=torch.arange(bs) + 2,
            positions=torch.arange(bs * block) + 40,
        )
        with patch.object(self.mod, "corrector_unary_scores", scores):
            sampler.capture_hook(
                None, types.SimpleNamespace(hidden_states=hidden), batch, bs * block
            )
        return runs, hidden, batch

    def test_the_rollouts_layer_independent_inputs_match_the_in_line_ones(self):
        """Staged by the head hook (a capture: forked stream) or in line (no capture),
        the rollout gets SGLang's anchors, context window, its validity and the two
        input projections, bitwise, from the sampler's static buffers."""
        bs, block = 3, 5
        pool = torch.arange(bs * 2048).view(bs, 2048) % 4096
        scores = lambda *a, **k: (
            None,
            torch.zeros((bs, 4, 2048), dtype=torch.bfloat16),
            pool,
        )  # noqa: E731
        stock, calls = self._staging_stock(bs, block, sampled=False)
        sampler, _, _ = self.mod.build_corrector_sampler(
            lambda max_bs: stock, graph_bs=[1, 2, 3]
        )
        # no capture: the head hook stages nothing, the tail hook stages in line
        sampler.capture_head_hook(
            None, types.SimpleNamespace(input_ids=torch.zeros(bs * block))
        )
        self.assertIsNone(sampler._staged_bs)
        (kw,), hidden, batch = self._hook(sampler, bs, block, scores)
        self.assertEqual(calls, [("gather", [2, 3, 4], [40, 45, 50])])
        self.assertEqual(kw["anchors"].tolist(), [100, 105, 110])
        self.assertEqual(kw["anchors"].dtype, torch.int64)
        ctx, valid = stock.context.gather(batch.req_pool_indices, torch.zeros(bs))
        self.assertTrue(torch.equal(kw["context"], ctx))
        self.assertTrue(torch.equal(kw["valid"], valid.to(torch.uint8)))
        self.assertEqual(kw["valid"].dtype, torch.uint8)
        rows = hidden.view(bs, block, -1)[:, 1:]
        self.assertTrue(
            torch.equal(kw["hidden_query"], stock.corrector.input_hidden(rows))
        )
        self.assertTrue(
            torch.equal(
                kw["hidden_part"],
                torch.nn.functional.linear(rows.float(), sampler._hidden_head),
            )
        )
        for name in ("anchors", "hidden_query", "hidden_part", "context", "valid"):
            self.assertTrue(kw[name].is_contiguous(), name)
            self.assertEqual(kw[name].shape[0], bs, name)

    def test_a_head_hook_staging_is_consumed_by_its_own_capture_only(self):
        """The tail hook reads the head hook's staging only for the batch size it
        staged, once; any other size stages in line."""
        bs, block = 2, 5
        scores = lambda *a, **k: (
            None,
            torch.zeros((bs, 4, 2048), dtype=torch.bfloat16),
            torch.zeros((bs, 2048), dtype=torch.int64),
        )  # noqa: E731
        stock, calls = self._staging_stock(bs, block, sampled=True)
        sampler, _, _ = self.mod.build_corrector_sampler(
            lambda max_bs: stock, graph_bs=[1, 2]
        )
        sampler._staged_bs = 1  # a staging of another size: not used
        sampler._prep_stream = None  # CPU: the in-line path
        self._hook(sampler, bs, block, scores)
        self.assertEqual(len(calls), 1)
        self.assertIsNone(sampler._staged_bs)

    def test_it_refuses_what_its_rollout_does_not_run(self):
        cases = {
            "1 uncorrected draft slots": dict(unary=1),
            "no candidate pool": dict(pool=4096),
        }
        for what, change in cases.items():
            with self.subTest(what=what):
                graph_bs = range(1, change.get("max_bs", 8) + 1)
                sampler, why, _ = self.mod.build_corrector_sampler(
                    lambda max_bs: _tiny_stock(**change), graph_bs=graph_bs
                )
                self.assertIsNone(sampler)
                self.assertTrue(any(what in r for r in why), why)
        self.assertEqual(_FakeRollout.built, [])  # nothing is built for a refused setup

    def test_larger_draft_graphs_keep_sglangs_rollout(self):
        """Graphs up to 32 requests: the rollout serves the sizes whose clusters fit one
        wave (160 SMs on CPU: 20 x 8 CTAs) and hands larger captured sizes to SGLang's
        capture hook, instead of refusing every size."""
        stock = _tiny_stock(max_bs=32)
        hooked = []
        stock.capture_hook = lambda *a: hooked.append(a)
        sampler, why, _ = self.mod.build_corrector_sampler(
            lambda max_bs: stock, graph_bs=range(1, 33)
        )
        self.assertEqual(why, [])
        self.assertEqual(sampler.rollout_max_bs, 20)
        self.assertEqual(
            self.mod.rollout_batch_sizes(stock, [1, 19, 20, 21, 32]), [1, 19, 20]
        )
        (kw,) = _FakeRollout.built
        out = types.SimpleNamespace(
            hidden_states=torch.zeros((21 * 5, 64), dtype=torch.bfloat16)
        )
        sampler.capture_hook("runner", out, "fb", 21 * 5)
        self.assertEqual(hooked, [("runner", out, "fb", 21 * 5)])

    def test_no_served_size_refuses(self):
        stock = _tiny_stock(max_bs=32)
        sampler, why, _ = self.mod.build_corrector_sampler(
            lambda max_bs: stock, graph_bs=[24, 32]
        )
        self.assertIsNone(sampler)
        self.assertTrue(any("batch 32" in r for r in why), why)


@unittest.skipUnless(HAS_CORRECTOR, "SGLang without the Domino corrector")
class K31DFlashRuntimeCorrectorRollout(K31DFlashRuntimeCorrectorDraft):
    """The v2 draft with SGLang's corrector sampler bound: the runtime returns the
    megakernel corrector sampler for the draft graph, logged in the phase line."""

    EXTRA = K31DFlashRuntimeCorrectorDraft.EXTRA | {"corrector_sampler"}
    vars().update(
        {
            name: None
            for name in dir(K31DFlashRuntimeCorrectorDraft)
            if name.startswith("test_")
        }
    )

    def setUp(self):
        super().setUp()
        self.stock = None

        def build(*, max_bs):
            self.calls.append(("corrector_sampler", max_bs))
            self.stock = _tiny_stock(block=self.bindings["block_size"], **self.change)
            return self.stock

        self.change = {}
        self.bindings["corrector_sampler"] = build
        _patch_cuda_parts(self)

    def test_the_draft_graph_runs_the_megakernel_rollout(self):
        from sgl_nvidia_mega.kimi_k31.dflash.corrector import (
            MegakernelCorrectorDraftSampler,
        )

        runtime, line = self._phases()
        self.assertEqual(
            line,
            "draft=sglang (transformer corrector, rollout=mk, pool head=sglang) verify=mk aux=sglang "
            "accept=sglang broadcast=mk kda_commit=mk "
            "(batch sizes [1, 2, 3, 4, 5, 6, 7, 8])",
        )
        self.assertIn(("corrector_sampler", 8), self.calls)
        self.assertIsInstance(runtime._sampler, MegakernelCorrectorDraftSampler)
        # the rollout's layer-independent inputs are staged from the draft graph's head
        self.assertEqual(
            self.bindings["draft_model_runner"].capture_head_hooks,
            [runtime._sampler.capture_head_hook],
        )
        self.assertIs(runtime._sampler.q_out, self.stock.q_out)
        # it proposes the q a sampled accept reads
        self.assertTrue(runtime._proposes_q())

    def test_a_rollout_it_does_not_serve_keeps_sglangs_sampler(self):
        self.change = dict(unary=1)
        with self.assertLogs(self.rt.logger, "INFO") as logs:
            runtime = self._runtime()
        self.assertTrue(
            any("does not serve 1 uncorrected draft slots" in m for m in logs.output),
            logs.output,
        )
        self.assertTrue(
            any(
                "draft=sglang (transformer corrector) verify=mk" in m
                for m in logs.output
            )
        )
        self.assertIsNone(runtime._sampler)  # SGLang's, pulled at the round


@unittest.skipUnless(torch.cuda.is_available(), "the rollout's numerics need CUDA")
class CorrectorRolloutNumerics(unittest.TestCase):
    """GPU: the rollout against SGLang's TransformerCorrector.propose on the same
    inputs (dev/test_rollout.py runs the full comparison with the v2 weights)."""

    def test_greedy_picks_match_sglangs(self):
        from sglang.srt.speculative.domino_corrector import TransformerCorrector

        from sgl_nvidia_mega.kimi_k31.sm103.draft.corrector_cluster import (
            ClusterRollout,
        )

        torch.manual_seed(0)
        dev = torch.device("cuda")
        hidden, width, vocab, pool, slots, bs = 512, 256, 4096, 2048, 4, 2
        corr = TransformerCorrector(
            hidden,
            {"d_model": width, "heads": 4, "layers": 2, "context_window": 256},
            1e-5,
        ).to(dev, torch.bfloat16)
        proj = nn.Sequential(
            nn.Linear(hidden + width, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, vocab, bias=False),
        ).to(dev, torch.bfloat16)
        tokens = torch.randn((vocab, width), device=dev).to(torch.bfloat16)
        h = torch.randn((bs, slots, hidden), device=dev).to(torch.bfloat16)
        ctx = corr.project_context(
            torch.randn((bs, 256, hidden), device=dev).to(torch.bfloat16)
        ).contiguous()
        valid = torch.ones((bs, 256), dtype=torch.bool, device=dev)
        base = (torch.randn((bs, slots, pool), device=dev) * 2).to(torch.bfloat16)
        cand = torch.stack(
            [torch.randperm(vocab, device=dev)[:pool] for _ in range(bs)]
        )
        anchors = torch.randint(0, vocab, (bs,), device=dev)
        ref, _ = corr.propose(
            hidden=h,
            anchors=anchors,
            context_kv=ctx,
            context_mask=valid,
            token_inputs=tokens,
            embed_proj=proj,
            unary_picks=torch.zeros((bs, 0), dtype=torch.int64, device=dev),
            unary_scores=base,
            candidate_ids=cand,
        )
        ro = ClusterRollout(
            plan=corr._rollout_plan(slots),
            corrector=corr,
            embed_proj=proj,
            token_inputs=tokens,
            slots=slots,
            pool=pool,
            sampled=False,
        )
        out = torch.zeros(bs * slots, dtype=torch.int64, device=dev)
        ro.run(
            anchors=anchors,
            hidden_query=corr.input_hidden(h),
            hidden_part=nn.functional.linear(
                h.float(), proj[0].weight.float()[:, :hidden]
            ),
            context=ctx,
            valid=valid.to(torch.uint8),
            base=base,
            candidate_ids=cand,
            noise=None,
            temperatures=None,
            greedy=None,
            out=out,
            q_out=None,
        )
        torch.cuda.synchronize()
        # Declared tolerance: a pick may differ only where two corrected scores are
        # within a BF16 rounding (rare on random inputs); slot 0 has no rollout history.
        self.assertTrue(torch.equal(out.view(bs, slots)[:, 0], ref[:, 0]))


class CorrectorRolloutKernelChoice(unittest.TestCase):
    """SGLANG_NVIDIA_MEGAKERNEL_R4F (an A/B switch while R4-F is measured) picks the
    latency-hidden rollout kernel by default and the previous one at "0"; the build's
    compile is mocked (it needs the CUDA toolchain)."""

    def setUp(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.draft import corrector_cluster
        except ImportError as e:  # no CuTe DSL on this runner
            self.skipTest(f"no rollout module: {e}")
        self.cc = corrector_cluster

    def _kernel(self, value):
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_NVIDIA_MEGAKERNEL_R4F", None)
            if value is not None:
                os.environ["SGLANG_NVIDIA_MEGAKERNEL_R4F"] = value
            hidden = self.cc.r4f_enabled()
        with patch.object(
            self.cc.cute, "compile", side_effect=lambda kernel, *args: kernel
        ):
            return self.cc.compile_rollout.__wrapped__(
                256, 4, 2, 7, 256, 256, 2048, True, 4096, hidden=hidden
            )

    def test_the_latency_hidden_kernel_is_the_default(self):
        self.assertIs(type(self._kernel(None)), self.cc.ClusterRolloutKernelR4F)
        self.assertIs(type(self._kernel("1")), self.cc.ClusterRolloutKernelR4F)

    def test_zero_builds_the_previous_kernel(self):
        self.assertIs(type(self._kernel("0")), self.cc.ClusterRolloutKernel)

    def test_both_kernels_run_the_same_shapes(self):
        new, old = self._kernel(None), self._kernel("0")
        for name in ("W", "H", "HD", "L", "S", "E", "WIN", "POOL", "sampled"):
            self.assertEqual(getattr(new, name), getattr(old, name), name)

    def test_the_local_cross_query_is_the_default(self):
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT_LOCAL_QUERY", None)
            self.assertTrue(self.cc.local_query_enabled())
            os.environ["SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT_LOCAL_QUERY"] = "0"
            self.assertFalse(self.cc.local_query_enabled())
        self.assertTrue(self._kernel(None).local_query)
        with patch.object(
            self.cc.cute, "compile", side_effect=lambda kernel, *args: kernel
        ):
            off = self.cc.compile_rollout.__wrapped__(
                256, 4, 2, 7, 256, 256, 2048, True, 4096, hidden=True, local_query=False
            )
        self.assertFalse(off.local_query)


class CorrectorRollout16Dispatch(unittest.TestCase):
    """The 16-CTA rollout's selective dispatch: a static (slots, batch) table, clipped to
    MAX_BS16; SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT16 ("0", "all" or a table) overrides it."""

    def setUp(self):
        try:
            from sgl_nvidia_mega.kimi_k31.sm103.draft import corrector_cluster
        except ImportError as e:  # no CuTe DSL on this runner
            self.skipTest(f"no rollout module: {e}")
        self.cc = corrector_cluster

    def test_the_static_table(self):
        b = lambda k: self.cc.rollout16_batches(k, env={})
        self.assertEqual(b(4), frozenset({1, 2}))
        self.assertEqual(b(7), frozenset(range(1, 8)))
        self.assertEqual(b(5), frozenset(range(1, 8)))  # every one-wave batch
        self.assertEqual(b(5), frozenset(self.cc.ROLLOUT16_BATCHES[5]))
        self.assertEqual(b(3), frozenset())  # slot counts without an entry keep R4-F
        for k, batches in self.cc.ROLLOUT16_BATCHES.items():
            self.assertTrue(all(1 <= x <= self.cc.MAX_BS16 for x in batches), k)

    def test_the_switch(self):
        env = self.cc.ROLLOUT16_ENV
        b = lambda k, v: self.cc.rollout16_batches(k, env={env: v})
        self.assertEqual(b(7, "0"), frozenset())
        self.assertEqual(b(4, "all"), frozenset(range(1, self.cc.MAX_BS16 + 1)))
        self.assertEqual(b(5, "5:1-3,6;7:2"), frozenset({1, 2, 3, 6}))
        self.assertEqual(b(7, "5:1-3,6;7:2"), frozenset({2}))
        self.assertEqual(b(4, "5:1-3,6;7:2"), frozenset())
        self.assertEqual(
            b(4, "4:1-9"), frozenset(range(1, self.cc.MAX_BS16 + 1))
        )  # clipped


@unittest.skipUnless(torch.cuda.is_available(), "the rollout kernels need CUDA")
class CorrectorRolloutKernelParity(unittest.TestCase):
    """GPU: the latency-hidden rollout (R4-F, with and without the local cross query)
    proposes the same tokens and writes the same q, bit for bit, as the previous kernel,
    greedy and sampled (a partially filled window, a greedy request inside a sampled
    batch), K4 and K7 block sizes."""

    def test_tokens_and_q_are_bitwise_equal(self):
        from sglang.srt.speculative.domino_corrector import TransformerCorrector

        from sgl_nvidia_mega.kimi_k31.sm103.draft.corrector_cluster import (
            ClusterRollout,
        )

        torch.manual_seed(0)
        dev = torch.device("cuda")
        hidden, width, vocab, pool = 512, 256, 4096, 2048
        corr = TransformerCorrector(
            hidden,
            {"d_model": width, "heads": 4, "layers": 2, "context_window": 256},
            1e-5,
        ).to(dev, torch.bfloat16)
        proj = nn.Sequential(
            nn.Linear(hidden + width, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, vocab, bias=False),
        ).to(dev, torch.bfloat16)
        tokens = torch.randn((vocab, width), device=dev).to(torch.bfloat16)
        for slots in (4, 7):
            for sampled in (False, True):
                kernels = {}
                for value, local in (("0", "1"), ("1", "0"), ("1", "1")):
                    env = {
                        "SGLANG_NVIDIA_MEGAKERNEL_R4F": value,
                        "SGLANG_NVIDIA_MEGAKERNEL_ROLLOUT_LOCAL_QUERY": local,
                    }
                    with patch.dict(os.environ, env):
                        ro = ClusterRollout(
                            plan=corr._rollout_plan(slots),
                            corrector=corr,
                            embed_proj=proj,
                            token_inputs=tokens,
                            slots=slots,
                            pool=pool,
                            sampled=sampled,
                        )
                    kernels[ro.variant] = ro
                self.assertEqual(sorted(kernels), ["r4f", "r4f+lq", "v5mk"])
                for bs in (1, 3):
                    with self.subTest(slots=slots, sampled=sampled, bs=bs):
                        h = torch.randn((bs, slots, hidden), device=dev).to(
                            torch.bfloat16
                        )
                        ctx = corr.project_context(
                            torch.randn((bs, 256, hidden), device=dev).to(
                                torch.bfloat16
                            )
                        ).contiguous()
                        valid = torch.ones((bs, 256), dtype=torch.uint8, device=dev)
                        valid[:, :37] = 0
                        greedy = torch.zeros((bs,), dtype=torch.uint8, device=dev)
                        greedy[-1] = 1
                        inputs = dict(
                            anchors=torch.randint(0, vocab, (bs,), device=dev),
                            hidden_query=corr.input_hidden(h),
                            hidden_part=nn.functional.linear(
                                h.float(), proj[0].weight.float()[:, :hidden]
                            ),
                            context=ctx,
                            valid=valid,
                            base=(torch.randn((bs, slots, pool), device=dev) * 2).to(
                                torch.bfloat16
                            ),
                            candidate_ids=torch.stack(
                                [
                                    torch.randperm(vocab, device=dev)[:pool]
                                    for _ in range(bs)
                                ]
                            ),
                            noise=torch.empty(
                                (slots, bs, pool), device=dev
                            ).exponential_()
                            if sampled
                            else None,
                            temperatures=torch.full((bs,), 0.7, device=dev)
                            if sampled
                            else None,
                            greedy=greedy if sampled else None,
                        )
                        outs = {}
                        for value, ro in kernels.items():
                            out = torch.zeros(bs * slots, dtype=torch.int64, device=dev)
                            q = torch.zeros((bs, slots, pool), device=dev)
                            shipped, ro.batches16 = (
                                ro.batches16,
                                frozenset(),
                            )  # R4-F's own kernel
                            ro.run(**inputs, out=out, q_out=q if sampled else None)
                            ro.batches16 = shipped
                            outs[value] = (out, q)
                        torch.cuda.synchronize()
                        for variant in ("r4f", "r4f+lq"):
                            self.assertTrue(
                                torch.equal(outs["v5mk"][0], outs[variant][0]), variant
                            )
                            self.assertTrue(
                                torch.equal(outs["v5mk"][1], outs[variant][1]), variant
                            )


@unittest.skipUnless(torch.cuda.is_available(), "the rollout kernels need CUDA")
class CorrectorRollout16Parity(unittest.TestCase):
    """GPU: the 16-CTA rollout (batches of up to MAX_BS16 requests) proposes R4-F's tokens,
    greedy and sampled (a partially filled window, a greedy request inside a sampled
    batch), K4 and K7 block sizes; its q differs from R4-F's only by the pool softmax's
    16-partial normalizer (declared: <= 1e-6 relative). A larger batch runs R4-F's kernel."""

    def test_tokens_equal_and_q_within_the_normalizer_order(self):
        from sglang.srt.speculative.domino_corrector import TransformerCorrector

        from sgl_nvidia_mega.kimi_k31.sm103.draft.corrector_cluster import (
            MAX_BS16,
            ROLLOUT16_ENV,
            ClusterRollout,
        )

        torch.manual_seed(0)
        dev = torch.device("cuda")
        hidden, width, vocab, pool = 512, 256, 4096, 2048
        corr = TransformerCorrector(
            hidden,
            {"d_model": width, "heads": 4, "layers": 2, "context_window": 256},
            1e-5,
        ).to(dev, torch.bfloat16)
        proj = nn.Sequential(
            nn.Linear(hidden + width, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, vocab, bias=False),
        ).to(dev, torch.bfloat16)
        tokens = torch.randn((vocab, width), device=dev).to(torch.bfloat16)
        for slots in (4, 7):
            for sampled in (False, True):
                with patch.dict(
                    os.environ, {ROLLOUT16_ENV: "all"}
                ):  # every batch <= MAX_BS16
                    ro = ClusterRollout(
                        plan=corr._rollout_plan(slots),
                        corrector=corr,
                        embed_proj=proj,
                        token_inputs=tokens,
                        slots=slots,
                        pool=pool,
                        sampled=sampled,
                    )
                self.assertEqual(ro.why16, [])
                self.assertEqual(ro.max_bs16, MAX_BS16)
                full = ro.batches16
                self.assertEqual(full, frozenset(range(1, MAX_BS16 + 1)))
                for bs in (1, 3, MAX_BS16, MAX_BS16 + 1):
                    with self.subTest(slots=slots, sampled=sampled, bs=bs):
                        h = torch.randn((bs, slots, hidden), device=dev).to(
                            torch.bfloat16
                        )
                        ctx = corr.project_context(
                            torch.randn((bs, 256, hidden), device=dev).to(
                                torch.bfloat16
                            )
                        ).contiguous()
                        valid = torch.ones((bs, 256), dtype=torch.uint8, device=dev)
                        valid[:, :37] = 0
                        greedy = torch.zeros((bs,), dtype=torch.uint8, device=dev)
                        greedy[-1] = 1
                        inputs = dict(
                            anchors=torch.randint(0, vocab, (bs,), device=dev),
                            hidden_query=corr.input_hidden(h),
                            hidden_part=nn.functional.linear(
                                h.float(), proj[0].weight.float()[:, :hidden]
                            ),
                            context=ctx,
                            valid=valid,
                            base=(torch.randn((bs, slots, pool), device=dev) * 2).to(
                                torch.bfloat16
                            ),
                            candidate_ids=torch.stack(
                                [
                                    torch.randperm(vocab, device=dev)[:pool]
                                    for _ in range(bs)
                                ]
                            ),
                            noise=torch.empty(
                                (slots, bs, pool), device=dev
                            ).exponential_()
                            if sampled
                            else None,
                            temperatures=torch.full((bs,), 0.7, device=dev)
                            if sampled
                            else None,
                            greedy=greedy if sampled else None,
                        )
                        outs = []
                        for limit in (frozenset(), full):
                            ro.batches16 = limit
                            out = torch.zeros(bs * slots, dtype=torch.int64, device=dev)
                            q = torch.zeros((bs, slots, pool), device=dev)
                            ro.run(**inputs, out=out, q_out=q if sampled else None)
                            outs.append((out, q))
                        torch.cuda.synchronize()
                        (o8, q8), (o16, q16) = outs
                        self.assertTrue(torch.equal(o8, o16))
                        if bs > MAX_BS16:
                            self.assertTrue(torch.equal(q8, q16))
                        elif sampled:
                            rel = (
                                ((q16 - q8).abs() / q8.abs().clamp_min(1e-30))
                                .max()
                                .item()
                            )
                            self.assertLessEqual(rel, 1e-6)


@unittest.skipUnless(torch.cuda.is_available(), "the rollout kernels need CUDA")
class CorrectorRollout16ContextLayout(unittest.TestCase):
    """GPU: the 16-CTA rollout's restaged context (R13) is an exact permutation of SGLang's
    [bs, WIN, L, 2 W] window into [bs, L, key / value, H, WIN, HD] with each key row's 16 B
    chunks XOR-swizzled by row % 8 (values unswizzled); its cos / sin tables carry the same
    chunk swizzle; the sampler stages it on its forked stream only for the batches it serves."""

    def test_restaged_context_and_tables_are_the_swizzled_permutation(self):
        from sglang.srt.speculative.domino_corrector import TransformerCorrector

        from sgl_nvidia_mega.kimi_k31.sm103.draft.corrector_cluster import (
            ROLLOUT16_ENV,
            ClusterRollout,
        )

        torch.manual_seed(0)
        dev = torch.device("cuda")
        hidden, width, vocab, pool, slots, bs = 512, 256, 4096, 2048, 4, 3
        corr = TransformerCorrector(
            hidden,
            {"d_model": width, "heads": 4, "layers": 2, "context_window": 256},
            1e-5,
        ).to(dev, torch.bfloat16)
        proj = nn.Sequential(
            nn.Linear(hidden + width, 256, bias=False),
            nn.SiLU(),
            nn.Linear(256, vocab, bias=False),
        ).to(dev, torch.bfloat16)
        tokens = torch.randn((vocab, width), device=dev).to(torch.bfloat16)
        with patch.dict(os.environ, {ROLLOUT16_ENV: "all"}):
            ro = ClusterRollout(
                plan=corr._rollout_plan(slots),
                corrector=corr,
                embed_proj=proj,
                token_inputs=tokens,
                slots=slots,
                pool=pool,
                sampled=False,
            )
        ctx = torch.randn((bs, 256, 2, 2 * width), device=dev).to(torch.bfloat16)
        got = ro.restage_context(ctx)
        out = torch.empty_like(got)
        ro.restage_context(ctx, out=out)
        self.assertTrue(torch.equal(got, out))
        v = ctx.view(bs, 256, 2, 2, 4, 8, 8).permute(
            0, 2, 3, 4, 1, 5, 6
        )  # [bs, L, kv, H, WIN, chunk, 8]
        rows = torch.arange(256, device=dev)
        swz = (
            torch.arange(8, device=dev)[None, :] ^ (rows % 8)[:, None]
        )  # stored chunk p holds chunk p ^ (row % 8)
        keys = v[:, :, 0][:, :, :, rows[:, None], swz]
        self.assertTrue(torch.equal(got[:, :, 0].reshape(keys.shape), keys))
        self.assertTrue(torch.equal(got[:, :, 1].reshape(v[:, :, 1].shape), v[:, :, 1]))
        for table, mine in ((ro.cos, ro.cos16), (ro.sin, ro.sin16)):
            t = table.view(256, 8, 4)
            self.assertTrue(torch.equal(mine.view(256, 8, 4), t[rows[:, None], swz]))


@unittest.skipUnless(torch.cuda.is_available(), "the pool head's selects need CUDA")
class PoolSelectNumerics(unittest.TestCase):
    """GPU: a rank's select takes a top K of the max over the slots (ties: the lowest
    indices) and writes only its rows (dev/test_select_stress.py repeats this under load)."""

    def test_a_rank_select_takes_a_top_k_inside_its_rows(self):
        from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_select import select_rank

        torch.manual_seed(0)
        dev = torch.device("cuda")
        bs, slots, k, shard, start = 3, 4, 2048, 20480, 5 * 20480
        width = (slots + 2) * k
        for logits in (
            torch.randn((bs, slots, shard), device=dev).to(torch.bfloat16),
            torch.zeros(
                (bs, slots, shard), device=dev, dtype=torch.bfloat16
            ),  # every key ties
        ):
            rows = torch.full((bs + 1, width), 7.0, device=dev, dtype=torch.bfloat16)
            select_rank(logits, rows[:bs], num_org=shard, vocab_start=start, k=k)
            again = rows.clone()
            select_rank(logits, again[:bs], num_org=shard, vocab_start=start, k=k)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(rows.view(torch.int16), again.view(torch.int16))
            )
            self.assertTrue(torch.equal(rows[bs], torch.full_like(rows[bs], 7.0)))
            ids = rows[:bs].view(torch.int32)[:, slots * k // 2 :].long() - start
            mx = logits.float().amax(1)
            taken = torch.zeros_like(mx, dtype=torch.bool).scatter_(1, ids, True)
            self.assertEqual(int(taken.sum()), bs * k)
            self.assertTrue(
                (
                    mx.masked_fill(~taken, float("inf")).amin(1)
                    >= mx.masked_fill(taken, float("-inf")).amax(1)
                ).all()
            )
            if not logits.any():
                self.assertTrue(
                    torch.equal(
                        ids.sort(1).values, torch.arange(k, device=dev).expand(bs, k)
                    )
                )


if __name__ == "__main__":
    unittest.main()
