# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""CPU tests of the K3.1 DFlash draft phase levers:

- the routed experts' plan copy at TP8 5-7 rows (sm103/k3/moe/experts.py ``plan_b8``);
- the candidate-pool head's split-K lm_head GEMM tactic (dflash/head.py ``vocab_tactic``)
  and its place in the draft graph's tail hook (dflash/corrector.py: the GEMM first, the
  corrector's input projections forked after it, then the selections);
- the draft layer chain's window core (draft/domino.py ``_core``): the backend's in-place
  ``forward_window_latent`` when it serves the call, else the attention module and a copy.
The GPU numerics are test/unit/test_kimi_k31_pool_head_gemm.py."""

import contextlib
import importlib.util
import types
import unittest
from unittest.mock import patch

import pytest
import torch

experts = pytest.importorskip("sgl_nvidia_mega.kimi_k31.sm103.k3.moe.experts")
head = pytest.importorskip("sgl_nvidia_mega.kimi_k31.dflash.head")

# SGLang's Domino transformer corrector (sgl-project/sglang#52165); without it a
# corrector draft never reaches the megakernel, so these cases skip.
HAS_CORRECTOR = (
    importlib.util.find_spec("sglang.srt.speculative.domino_corrector") is not None
)


# ---- the plan copy


@pytest.mark.parametrize("batch", [5, 6, 7, 8])
def test_tp8_five_to_eight_rows_copy_the_plan(batch):
    assert experts.plan_b8(8, batch)


@pytest.mark.parametrize("tp, batch", [(8, 1), (8, 4), (8, 9), (16, 8), (16, 5)])
def test_other_batches_quantize_per_cta(tp, batch):
    assert not experts.plan_b8(tp, batch)


def test_the_plan_copy_rows_switch(monkeypatch):
    assert experts.PLAN_COPY_ROWS == {8: (5, 6, 7)}
    monkeypatch.setattr(experts, "PLAN_COPY_ROWS", {8: ()})
    assert experts.plan_b8(8, 8) and not experts.plan_b8(8, 5)


def test_the_plan_copy_rows_env_parses_rows_below_eight():
    import subprocess
    import sys

    code = (
        "from sgl_nvidia_mega.kimi_k31.sm103.k3.moe import experts as e; "
        "print(e.PLAN_COPY_ROWS[8])"
    )
    for value, rows in (("", "()"), ("5", "(5,)"), ("5,7,8,0", "(5, 7)")):
        env = dict(
            __import__("os").environ, SGLANG_NVIDIA_MEGAKERNEL_PLAN_COPY_ROWS=value
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip().splitlines()[-1] == rows


# ---- the head's GEMM tactic


@pytest.mark.parametrize("rows", [5, 8, 10, 15, 16, 20, 24, 25, 32, 40, 48, 56, 64])
def test_the_vocab_tactic_reads_the_weight_once(rows):
    m, n, split, stages = head.vocab_tactic(rows)
    assert (m, split) == (64, 2)
    assert n % 8 == 0 and rows <= n < rows + 8  # one N tile: the weight read once
    assert 2 <= stages <= 12
    # SplitKGemm: a stage holds (64 + N) x 128 BF16, the mailbox (split - 1) x 64 x N FP32
    assert stages * (64 + n) * 128 * 2 + (split - 1) * 64 * n * 4 <= 218 * 1024


def test_split_k_serves_up_to_the_measured_rows():
    assert head.VOCAB_SPLITK_MAX_ROWS == 40


def test_the_swept_tactic_at_one_request():
    assert head.vocab_tactic(5) == head.vocab_tactic(8) == (64, 8, 2, 12)


# ---- the head inside the draft graph


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait", self.name, other.name))


class _Head:
    """A CorrectorPoolHead stand-in that records its calls."""

    def __init__(self, log, serves=True, bs=2, slots=4, pool=False):
        self.log, self._serves, self._pool = log, serves, pool
        self.weight = torch.zeros(16, 64, dtype=torch.bfloat16)
        self.shape = (bs, slots)

    def serves(self, rows):
        return self._serves

    def serves_pool(self, rows):
        return self._serves and self._pool

    def run_pool(self, block_hidden):
        self.log.append(("run_pool", tuple(block_hidden.shape)))
        bs, slots = self.shape
        return torch.zeros(bs, slots, 8, dtype=torch.bfloat16), torch.zeros(
            bs, 8, dtype=torch.int64
        )

    def logits(self, block_hidden):
        self.log.append(("logits", tuple(block_hidden.shape)))
        bs, slots = self.shape
        return torch.zeros(bs, slots + 1, 16)[:, 1:]

    def select(self, local):
        self.log.append(("select", tuple(local.shape)))
        bs, slots = self.shape
        return torch.zeros(bs, slots, 8, dtype=torch.bfloat16), torch.zeros(
            bs, 8, dtype=torch.int64
        )

    def __call__(self, hidden):
        self.log.append(("call", tuple(hidden.shape)))
        return self.select(hidden)


@unittest.skipUnless(HAS_CORRECTOR, "SGLang without the Domino corrector")
class HeadOrderInTheDraftGraph(unittest.TestCase):
    def setUp(self):
        from test_kimi_k31_corrector_rollout import _patch_cuda_parts, _tiny_stock

        from sgl_nvidia_mega.kimi_k31.dflash import corrector

        self.mod = corrector
        _patch_cuda_parts(self)
        self.stock = _tiny_stock(sampled=False)
        bs = 2
        self.stock.context = types.SimpleNamespace(
            kv=self.stock.context.kv,
            gather=lambda idx, pos: (
                torch.zeros((bs, 256, 2, 512), dtype=torch.bfloat16),
                torch.ones((bs, 256), dtype=torch.bool),
            ),
        )

    def _run(self, mode, serves=True, pool=False):
        log = []
        sampler, _, _ = self.mod.build_corrector_sampler(
            lambda max_bs: self.stock, graph_bs=[1, 2]
        )
        sampler._head = _Head(log, serves=serves, pool=pool)
        sampler._rollout = types.SimpleNamespace(
            run=lambda **kw: log.append(("rollout",))
        )
        main = _Stream("main", log)
        sampler._proj_stream = _Stream("proj", log)
        sampler._prep_stream = _Stream("prep", log)
        project = sampler._project
        sampler._project = lambda hidden, bs: (
            log.append(("project", bs)),
            project(hidden, bs),
        )
        bs, block = 2, 5
        batch = types.SimpleNamespace(
            input_ids=torch.arange(bs * block),
            req_pool_indices=torch.arange(bs),
            positions=torch.arange(bs * block),
        )
        out = types.SimpleNamespace(
            hidden_states=torch.randn(bs * block, 64).to(torch.bfloat16)
        )
        with (
            patch.object(self.mod, "HEAD_MODE", mode),
            patch.object(torch.cuda, "current_stream", lambda *a: main),
            patch.object(torch.cuda, "stream", lambda s: contextlib.nullcontext()),
        ):
            sampler.capture_hook(None, out, batch, bs * block)
        return [e for e in log if e[0] != "wait" or e[1] == "proj"]

    def test_splitk_runs_the_gemm_before_the_projections_fork(self):
        log = self._run("splitk")
        self.assertEqual(
            log,
            [
                ("logits", (10, 64)),
                ("wait", "proj", "main"),
                ("project", 2),
                ("select", (2, 4, 16)),
                ("rollout",),
            ],
        )

    def test_the_one_launch_pool_forks_the_projections_beside_the_gemm(self):
        log = self._run("splitk", pool=True)
        self.assertEqual(
            log,
            [
                ("wait", "proj", "main"),
                ("project", 2),
                ("run_pool", (10, 64)),
                ("rollout",),
            ],
        )

    def test_the_one_launch_pool_needs_the_split_k_mode(self):
        log = self._run("fork", pool=True)
        self.assertNotIn(("run_pool", (10, 64)), log)
        self.assertEqual(log[-2:], [("select", (2, 4, 16)), ("rollout",)])

    def test_fork_keeps_cublas_and_forks_after_it(self):
        log = self._run("fork")
        self.assertEqual(
            log,
            [
                ("wait", "proj", "main"),
                ("project", 2),
                ("select", (2, 4, 16)),
                ("rollout",),
            ],
        )

    def test_a_batch_the_gemm_does_not_serve_falls_back_to_cublas(self):
        log = self._run("splitk", serves=False)
        self.assertNotIn(("logits", (10, 64)), log)
        self.assertEqual(log[-2:], [("select", (2, 4, 16)), ("rollout",)])

    def test_zero_forks_the_projections_beside_the_whole_head(self):
        log = self._run("0")
        self.assertEqual(
            log,
            [
                ("wait", "proj", "main"),
                ("project", 2),
                ("call", (2, 4, 64)),
                ("select", (2, 4, 64)),
                ("rollout",),
            ],
        )


# ---- the window core


class WindowCore(unittest.TestCase):
    def setUp(self):
        self.domino = pytest.importorskip("sgl_nvidia_mega.kimi_k31.draft.domino")

    def _layers(self, log):
        def module(q, k, v, forward_batch, save_kv_cache=True):
            log.append(("module", save_kv_cache))
            return torch.full((q.shape[0], q.shape[1] * 4), 3.0, dtype=torch.bfloat16)

        attn = types.SimpleNamespace(self_attn=types.SimpleNamespace(attn_mqa=module))
        return types.SimpleNamespace(layers=[attn, attn])

    def _core(self, window, enabled=True):
        log = []
        draft = self.domino.DominoDraftLayers.__new__(self.domino.DominoDraftLayers)
        draft.model = self._layers(log)
        draft._core_logged, draft._tp_rank = set(), 1
        backend = types.SimpleNamespace()
        if window is not None:

            def forward_window_latent(q, layer, forward_batch, out):
                log.append(("window", tuple(q.shape)))
                if window:
                    out.fill_(7.0)
                return window

            backend.forward_window_latent = forward_window_latent
        forward_context = types.SimpleNamespace(get_attn_backend=lambda: backend)
        with (
            patch.dict(
                "sys.modules",
                {"sglang.srt.model_executor.forward_context": forward_context},
            ),
            patch.object(self.domino, "WINDOW_LATENT", enabled),
        ):
            core = draft._core("batch")
        query = torch.zeros(5, 2, 8, dtype=torch.uint8)
        latent = torch.zeros(5, 2, 4, dtype=torch.bfloat16)
        core(0, query, latent)
        return log, latent

    def test_the_backend_writes_the_latent_in_place(self):
        log, latent = self._core(True)
        self.assertEqual(log, [("window", (5, 2, 8))])
        self.assertTrue(bool((latent == 7.0).all()))

    def test_a_declined_call_runs_the_attention_module(self):
        log, latent = self._core(False)
        self.assertEqual(log, [("window", (5, 2, 8)), ("module", False)])
        self.assertTrue(bool((latent == 3.0).all()))

    def test_a_backend_without_it_runs_the_attention_module(self):
        log, latent = self._core(None)
        self.assertEqual(log, [("module", False)])
        self.assertTrue(bool((latent == 3.0).all()))

    def test_the_switch_keeps_the_attention_module(self):
        log, _ = self._core(True, enabled=False)
        self.assertEqual(log, [("module", False)])


# ---- the one-launch candidate pool (sm103/draft/pool_head.py)


def test_the_pool_kernel_serves_the_k31_tp8_and_tp16_heads():
    from sgl_nvidia_mega.kimi_k31.sm103.draft import pool_head

    for slots in (3, 4, 5, 7):
        assert (
            pool_head.refusals(
                world=8, slots=slots, k=2048, pool=2048, shard=20480, num_org=20480
            )
            == []
        )
        assert (
            pool_head.refusals(
                world=16, slots=slots, k=2048, pool=2048, shard=10240, num_org=10240
            )
            == []
        )


@pytest.mark.parametrize(
    "kw, reason",
    [
        (dict(slots=16), "draft slots"),
        (dict(k=2000), "candidates per rank"),
        (dict(shard=20488), "a shard of 20488 columns"),
        (dict(num_org=1024), "valid columns"),
        (dict(pool=0), "a pool of 0"),
        (dict(world=32, shard=5120, num_org=5120), "threads per CTA"),
    ],
)
def test_the_pool_kernel_refusals(kw, reason):
    from sgl_nvidia_mega.kimi_k31.sm103.draft import pool_head

    args = dict(world=8, slots=5, k=2048, pool=2048, shard=20480, num_org=20480)
    args.update(kw)
    assert any(reason in r for r in pool_head.refusals(**args)), pool_head.refusals(
        **args
    )
