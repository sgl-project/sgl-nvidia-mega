# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot mega16 (two requests' verify step on the sixteen-row MegaAttention and the
expert-grouped MoE) end to end on 4 x Rubin (SM107), TP4, DSpark, at most two running
requests. Where the server reports mega16 off (SM103 has no sixteen-row builds) the
tests skip.

- parity: with SGLANG_NVIDIA_MEGAKERNEL_PARITY=1 and eager steps, every covered step
  against SGLang's forward; each request of a sixteen-row step stays within the
  tolerances the spec declares for slot mega's steps (its rows run the same arithmetic;
  the eight-row steps are test_minimax_m31_parity.py's);
- accuracy: chat GSM8K, greedy, two requests at a time, the shipped slots against the
  same launch without mega16 (slot mega at eight rows, moe_nofill and moe_swap at
  sixteen), passing by the matched pair's rule (minimax_m31_verdict.accuracy_verdict).

Run with ``python test/e2e/test_minimax_m31_mega16.py`` (env as minimax_m31_server.py);
SGLANG_NVIDIA_MEGAKERNEL_E2E_MEGA16_QUESTIONS sets the GSM8K questions (default 250)."""

import os
import re
import statistics
import unittest
from concurrent.futures import ThreadPoolExecutor

import minimax_m31_verdict as verdict
from minimax_m31_server import ask, gsm8k, questions, serve
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.minimax_m31 import runtime, spec

# the shipped slots without mega16
WITHOUT_MEGA16 = "mega,moe_nofill,moe_swap,markov"
TWO = ["--max-running-requests", "2", "--cuda-graph-max-bs-decode", "2"]
ON, OFF = "16: mega16", "mega16 off:"
# one line a request: "rows=8" (one-request steps) or "rows=8 of 16" (a 16-row step's request)
LINE = re.compile(
    r"NVIDIA megakernel parity target logits rows=\d+(?: of (\d+))? max_abs=\S+ "
    r"rel=(\S+) min_cosine=(\S+) top1=(\S+) max_kl=(\S+)"
)
QUESTIONS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_MEGA16_QUESTIONS", "250"))


def _quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def _stats(lines):
    rel, _, top1, kl = zip(*lines)
    return {
        "verify.logits.rel.p50": _quantile(rel, 0.5),
        "verify.logits.rel.p99": _quantile(rel, 0.99),
        "verify.logits.top1": statistics.mean(top1),
        "verify.logits.kl.p50": _quantile(kl, 0.5),
        "verify.logits.kl.p99": _quantile(kl, 0.99),
    }


def _require_mega16(test, log):
    if OFF in log:
        line = log[log.index(OFF) :].splitlines()[0]
        test.skipTest(f"slot mega16 is off on this GPU ({line})")
    test.assertIn(ON, log)


class TestMega16Parity(CustomTestCase):
    def test_sixteen_row_steps_stay_within_the_declared_tolerances(self):
        env = {spec.PARITY_ENV: "1"}
        args = ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph", *TWO]
        with serve(megakernel=True, extra_env=env, extra_args=args) as server:
            _require_mega16(self, server.log())
            for row in questions(6):
                ask(server.url, row)
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(lambda row: ask(server.url, row), questions(24)))
            log = server.log()
        by_rows = {}  # step rows -> one line a request
        for rows, *values in LINE.findall(log):
            by_rows.setdefault(int(rows or 8), []).append([float(v) for v in values])
        self.assertGreater(len(by_rows.get(8, [])), 50, sorted(by_rows))
        self.assertGreater(len(by_rows.get(16, [])), 50, sorted(by_rows))
        bound = spec.NUMERICS.tolerances
        lower = ("verify.logits.top1",)
        report = {r: _stats(lines) for r, lines in by_rows.items() if r in (8, 16)}
        print("parity by rows:", report, {r: len(v) for r, v in by_rows.items()})
        # the sixteen-row steps' requests against the bounds; the eight-row steps (a few
        # hundred here, too few for a p99) are test_minimax_m31_parity.py's
        measured = report[16]
        failed = {
            k: (v, bound[k])
            for k, v in measured.items()
            if k in bound and (v < bound[k] if k in lower else v > bound[k])
        }
        self.assertEqual(failed, {}, f"rows=16 measured {measured}")


class TestMega16Accuracy(CustomTestCase):
    def test_gsm8k_two_requests_at_a_time(self):
        answers = {}
        for name, env in (
            ("without mega16", {runtime.SLOTS_ENV: WITHOUT_MEGA16}),
            ("shipped", {}),
        ):
            with serve(megakernel=True, extra_env=env, extra_args=TWO) as server:
                if name == "shipped":
                    _require_mega16(self, server.log())
                answers[name] = gsm8k(server.url, QUESTIONS, 2)
        v = verdict.accuracy_verdict(answers["without mega16"], answers["shipped"])
        row = verdict.accuracy_row("two at a time, mega16", v)
        header = ("GSM8K", "without mega16", "shipped", *verdict.ACCURACY_HEADER[3:])
        print(verdict.table(header, [row]))
        self.assertEqual(v.verdict, verdict.PASS, row)


if __name__ == "__main__":
    unittest.main()
