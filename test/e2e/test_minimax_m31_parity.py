# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The composition check of MiniMax-M3.1-Flash with --enable-nvidia-megakernel on
GB300, TP4, DSpark: each covered step against SGLang's forward on the same step.

With SGLANG_NVIDIA_MEGAKERNEL_PARITY=1 (test only) and eager decode steps, the server
runs SGLang's forward and then the megakernel's on every covered step and logs their
difference: the 8-row steps (slot mega) and the draft blocks within the tolerances the
specs declare, the 16-128-row steps (slots moe_nofill and moe_swap) bitwise.

With SGLANG_NVIDIA_MEGAKERNEL_MARKOV_PARITY=1 (test only) and CUDA graphs, a second
launch runs SGLang's own base logits and Markov block beside the Markov chain (slot
markov) inside each captured draft proposal, on the same inputs and noise, and every
rank logs the kept step logits' largest difference against the bound the spec declares
(runtime.DRAFT_TOLERANCES): the chain against SGLang's current proposal, from the hook's
call through the draft noise.

It supplements the task accuracy test, test_minimax_m31_acc.py, and does not replace
it: this file compares single steps on launches with the parity switches, where that
one compares the answers of the product launch with native SGLang's. It has its own
file because it needs those different launches, and so that a workflow can select the
accuracy / performance pair without it."""

import contextlib
import re
import statistics
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from minimax_m31_server import TP, ask, chat, questions, serve
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.minimax_m31 import draft, sampler, spec
from sgl_nvidia_mega.minimax_m31.runtime import DRAFT_TOLERANCES

PARITY_LINE = re.compile(
    r"NVIDIA megakernel parity (target logits|draft hidden) rows=\d+ max_abs=\S+ "
    r"rel=(\S+) min_cosine=(\S+) top1=(\S+) max_kl=(\S+)"
)
# the bitwise widths (16-128 rows): logits and hidden states against SGLang's forward
BITWISE_LINE = re.compile(
    r"NVIDIA megakernel parity target_verify rows=(\d+) logits_max_abs=(\S+)"
    r".*? hidden_max_abs=(\S+)"
)

# The Markov parity probe's line (sampler.parity_message), every 30 s on each rank while
# its counts change: blocks, token mismatches, the largest kept |logit| and the bound's
# measure (sampler.bound_ulps) on the rank's vocab shard, with the bound it declares
MARKOV_LINE = re.compile(
    r"NVIDIA megakernel: Markov parity rank (\d+): blocks (\d+), token mismatches "
    r"(\d+),.*? max \|logit\| (\S+); on this rank's shard max (\S+) BF16 ulps .*?"
    r"\(declared (\S+);"
)
MARKOV_BOUND = DRAFT_TOLERANCES["markov"]["draft_markov.step_logits.bf16_ulps"]
# The probe's reporting period (sampler._Parity._report), and a margin for the last line
REPORT_SECONDS = 30 + 15


def _quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


class TestParity(CustomTestCase):
    """Eager covered steps, each after SGLang's forward on the same step."""

    @classmethod
    def setUpClass(cls):
        cls.stack = contextlib.ExitStack()
        cls.server = cls.stack.enter_context(
            serve(
                megakernel=True,
                extra_env={spec.PARITY_ENV: "1"},
                extra_args=[
                    "--disable-decode-cuda-graph",
                    "--disable-prefill-cuda-graph",
                ],
            )
        )
        cls.process, cls.url = cls.server.process, cls.server.url

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def test_the_covered_steps_stay_within_the_declared_tolerances(self):
        # the workload the tolerances were measured on, one request at a time; its
        # lines are read before the 16-128-row workload below adds 8-row steps of its own
        for row in questions(20):
            ask(self.url, row)
        sequential = self.server.log()
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda row: ask(self.url, row), questions(32)))
        lines = {"target logits": [], "draft hidden": []}
        for what, *values in PARITY_LINE.findall(sequential):
            lines[what].append([float(v) for v in values])
        target, block = lines["target logits"], lines["draft hidden"]
        self.assertGreater(len(target), 100)
        self.assertGreater(len(block), 100)
        rel, _, top1, kl = zip(*target)
        draft_rel, draft_cosine, _, _ = zip(*block)
        measured = {
            "verify.logits.rel.p50": _quantile(rel, 0.5),
            "verify.logits.rel.p99": _quantile(rel, 0.99),
            "verify.logits.top1": statistics.mean(top1),
            "verify.logits.kl.p50": _quantile(kl, 0.5),
            "verify.logits.kl.p99": _quantile(kl, 0.99),
            "draft.hidden.rel.p50": _quantile(draft_rel, 0.5),
            "draft.hidden.rel.p99": _quantile(draft_rel, 0.99),
            "draft.hidden.cosine.p1": _quantile(draft_cosine, 0.01),
        }
        bound = {**spec.NUMERICS.tolerances, **draft.NUMERICS.tolerances}
        # top1 and cosine are lower bounds, the others upper bounds
        lower = ("verify.logits.top1", "draft.hidden.cosine.p1")
        failed = {
            k: (v, bound[k])
            for k, v in measured.items()
            if (v < bound[k] if k in lower else v > bound[k])
        }
        self.assertEqual(failed, {}, f"measured {measured}")
        # SGLang's own output holds no logits on an occasional step (n/a): not compared
        wide = [
            (int(rows), logits, hidden)
            for rows, logits, hidden in BITWISE_LINE.findall(self.server.log())
            if int(rows) > 8 and logits != "n/a"
        ]
        self.assertGreater(len({rows for rows, _, _ in wide}), 1)
        self.assertEqual(
            [line for line in wide if line[1:] != ("0", "0")], [], "not bitwise"
        )


class TestMarkovParity(CustomTestCase):
    """The served draft proposals (CUDA graphs), each beside SGLang's on the same inputs."""

    @classmethod
    def setUpClass(cls):
        cls.stack = contextlib.ExitStack()
        cls.server = cls.stack.enter_context(
            serve(megakernel=True, extra_env={sampler.PARITY_ENV: "1"})
        )
        cls.url = cls.server.url

    @classmethod
    def tearDownClass(cls):
        cls.stack.close()

    def test_the_kept_logits_stay_within_the_declared_bound(self):
        # the chain keeps step logits for sampled requests only; greedy ones beside them
        # run in the same batches, one request at a time and up to 16 together
        def run(pair):
            i, row = pair
            chat(self.url, row["question"], 1024, temperature=1.0 if i % 2 else 0)

        for pair in enumerate(questions(6)):
            run(pair)
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(run, enumerate(questions(32))))
        time.sleep(REPORT_SECONDS)
        last, text = {}, {}
        for line in self.server.log().splitlines():
            for rank, *values in MARKOV_LINE.findall(line):
                last[int(rank)] = [float(v) for v in values]
                text[int(rank)] = line[line.index("NVIDIA megakernel") :]
        print("\n".join(text[rank] for rank in sorted(text)))
        self.assertEqual(sorted(last), list(range(TP)), "a rank logged no parity line")
        self.assertEqual(self.server.reasons(), [])
        for rank, (blocks, tokens, logit, ulps, declared) in sorted(last.items()):
            line = f"rank {rank}: {blocks:g} blocks, {tokens:g} token mismatches"
            self.assertGreater(blocks, 0, line)
            # a sampled row's kept logits were compared
            self.assertGreater(logit, 0, line)
            self.assertEqual(declared, MARKOV_BOUND, line)
            self.assertLessEqual(ulps, MARKOV_BOUND, f"{line}, {ulps:g} BF16 ulps")


if __name__ == "__main__":
    unittest.main()
