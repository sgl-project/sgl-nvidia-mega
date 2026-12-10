# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Accuracy of DeepSeek-V4.1-Flash with --enable-nvidia-megakernel against native
SGLang on Rubin (VR200): by default 4 x VR200, TP4 EP1, DSpark block 5 (6-row verify
steps a request), up to 8 running requests, the layout of the measured PD decode. The
performance half of the pair is test_deepseek_v41_vr200_perf.py; the layouts, the arms
and the hand runs of TP8 and PD are deepseek_v41_vr200_server.py's.

The arms: the baseline is native SGLang, the launch without the flag; the candidate is
the same launch with it, real speculative acceptance on both (no simulated acceptance,
no other measurement override). The baseline launches, runs the workload and is torn
down; then the candidate launches on the same GPUs and runs the same workload.

The workload, greedy, through /v1/completions:
- few-shot GSM8K (8 shots, 512 new tokens), N questions one at a time: every decode
  step is a one-request step (6 verify rows);
- the same at the layout's largest batch, N questions 8 at a time (up to 48 verify
  rows: the widest step the default slots serve at this layout);
- three pass keys, each about 40K tokens before the question in about 50K tokens,
  past the indexer's candidate span.

The rules, chosen before the numbers (minimax_m31_verdict.py states why):
- GSM8K, per width, paired on the same questions: with b the questions only the
  baseline answers correctly and c those only the candidate does, the candidate passes
  when b - c <= max(2, ceil(2 * sqrt(b + c))). No absolute score is a bound. A
  baseline with no correct answer is unavailable coverage and fails the case.
- Pass keys: the candidate retrieves every key the baseline retrieves; a baseline that
  retrieves none is unavailable coverage and fails the case.
- Engagement: the candidate's log holds the ``active`` line of the target and the
  DSpark draft spec on every rank and their decode-graph coverage lines up to the
  layout's largest batch; the baseline's log holds no megakernel line.
A launch or a request that fails fails the file. The stock step's bitwise check
supplements this test: test_deepseek_v41_vr200_switch.py.

SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS sets N (default 200). Two launches and
the default workload take about 40 minutes."""

import os
import unittest

import minimax_m31_verdict as verdict
from deepseek_v41_vr200_server import (
    BASELINE,
    CANDIDATE,
    CASE,
    LAYOUT,
    compare,
    engagement_failures,
    gsm8k,
    passkeys,
)
from sglang.test.test_utils import CustomTestCase

QUESTIONS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS", "200"))
# case -> how many questions at a time: one request, and the layout's largest batch
GSM8K = {f"{t} at a time": t for t in sorted({1, LAYOUT.requests})}


def _measure(url: str) -> dict:
    return {
        "gsm8k": {case: gsm8k(url, QUESTIONS, t) for case, t in GSM8K.items()},
        "passkeys": passkeys(url),
    }


class TestAccuracyAgainstNativeSGLang(CustomTestCase):
    """Both arms on the same questions; each test reads one comparison's verdict."""

    @classmethod
    def setUpClass(cls):
        cls.arms = compare("acc", _measure)
        cls.verdicts = {}
        if len(cls.arms) < 2:
            return
        answers = {arm: result["gsm8k"] for arm, (result, _) in cls.arms.items()}
        cls.verdicts = {
            case: verdict.accuracy_verdict(
                answers[BASELINE][case], answers[CANDIDATE][case]
            )
            for case in GSM8K
        }
        rows = [verdict.accuracy_row(case, v) for case, v in cls.verdicts.items()]
        print(
            f"\n{CASE}; few-shot GSM8K, greedy, real speculative acceptance\n"
            + verdict.table(verdict.ACCURACY_HEADER, rows),
            flush=True,
        )

    def setUp(self):
        if len(self.arms) < 2:
            self.skipTest(
                f"recorded {list(self.arms)}; run the other arm with the same "
                "SGLANG_NVIDIA_MEGAKERNEL_E2E_RECORD"
            )

    def _gsm8k(self, threads):
        case = f"{threads} at a time"
        v = self.verdicts[case]
        self.assertEqual(v.verdict, verdict.PASS, verdict.accuracy_row(case, v))

    def test_gsm8k_one_request_at_a_time(self):
        self._gsm8k(1)

    @unittest.skipIf(LAYOUT.requests == 1, "the layout serves one request")
    def test_gsm8k_at_the_largest_batch(self):
        self._gsm8k(LAYOUT.requests)

    def test_passkeys_past_the_indexers_candidate_span(self):
        baseline = self.arms[BASELINE][0]["passkeys"]
        candidate = self.arms[CANDIDATE][0]["passkeys"]
        print(f"pass keys (prompt tokens, retrieved): {baseline=} {candidate=}")
        for tokens, _ in baseline + candidate:
            self.assertGreater(tokens, 40000)
        self.assertTrue(
            any(found for _, found in baseline),
            "unavailable: the baseline retrieves no pass key",
        )
        lost = [
            i
            for i, ((_, b), (_, c)) in enumerate(zip(baseline, candidate))
            if b and not c
        ]
        self.assertEqual(lost, [], "keys only the baseline retrieves")

    def test_only_the_candidate_runs_the_megakernel(self):
        self.assertEqual(engagement_failures(self.arms), {})


if __name__ == "__main__":
    unittest.main()
