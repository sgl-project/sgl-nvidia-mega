# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Accuracy of Muse Spark with --enable-nvidia-megakernel against native SGLang:
4 x GB300, TP4 = EP4, NVFP4 checkpoint, DFlash with 8 draft tokens, one server for
1-34 running requests. The performance half of the pair is test_muse_spark_perf.py.

The arms (muse_spark_server.py): the baseline is native SGLang, the launch without the
flag; the candidate is the same launch with it and its shipped slots. Same SGLang, same
checkpoint, arguments and environment, real speculative acceptance. The baseline
launches, runs the workload and is torn down; then the candidate launches on the same
GPUs and runs the same workload.

The workload, greedy, through the chat API:
- GSM8K, the first N test questions one at a time: one-request verify steps;
- GSM8K, the first N34 questions 34 at a time: verify steps up to the largest decode
  graph.

The rules, chosen before the numbers (minimax_m31_verdict.py states why):
- GSM8K, per width, paired on the same questions: with b the questions only the
  baseline answers correctly and c those only the candidate does, the candidate passes
  when b - c <= max(2, ceil(2 * sqrt(b + c))). No absolute score is a bound. A baseline
  with no correct answer is unavailable coverage and fails the case.
- Engagement: the candidate's log holds the Muse Spark spec's ``active`` line on every
  rank and its decode-graph coverage line; the baseline's log holds no megakernel line.
A launch or a request that fails fails the file.

SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS sets N (default 200) and
SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS_34 sets N34 (default N); the other
variables are muse_spark_server.py's."""

import os
import unittest

import minimax_m31_verdict as verdict
from muse_spark_server import (
    ARMS,
    BASELINE,
    CANDIDATE,
    CASE,
    MAX_REQUESTS,
    engagement_failures,
    gsm8k,
    serve,
)
from sglang.test.test_utils import CustomTestCase

QUESTIONS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS", "200"))
QUESTIONS_WIDE = int(
    os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K_QUESTIONS_34", QUESTIONS)
)
# case -> (questions, how many at a time)
GSM8K = {
    "1 at a time": (QUESTIONS, 1),
    f"{MAX_REQUESTS} at a time": (QUESTIONS_WIDE, MAX_REQUESTS),
}


class TestAccuracyAgainstNativeSGLang(CustomTestCase):
    """Both arms on the same questions; each test reads one comparison's verdict."""

    @classmethod
    def setUpClass(cls):
        cls.servers, cls.answers = {}, {}
        for arm, megakernel in ARMS.items():
            with serve(megakernel) as server:
                cls.servers[arm] = server
                cls.answers[arm] = {
                    case: gsm8k(server.url, n, threads)
                    for case, (n, threads) in GSM8K.items()
                }
        cls.verdicts = {
            case: verdict.accuracy_verdict(
                cls.answers[BASELINE][case], cls.answers[CANDIDATE][case]
            )
            for case in GSM8K
        }
        rows = [verdict.accuracy_row(case, v) for case, v in cls.verdicts.items()]
        print(
            f"\n{CASE}; chat GSM8K, greedy, real speculative acceptance\n"
            + verdict.table(verdict.ACCURACY_HEADER, rows),
            flush=True,
        )

    def _gsm8k(self, case):
        v = self.verdicts[case]
        self.assertEqual(v.verdict, verdict.PASS, verdict.accuracy_row(case, v))

    def test_gsm8k_one_request_at_a_time(self):
        self._gsm8k("1 at a time")

    def test_gsm8k_at_the_largest_decode_graph(self):
        self._gsm8k(f"{MAX_REQUESTS} at a time")

    def test_only_the_candidate_runs_the_megakernel(self):
        self.assertEqual(engagement_failures(self.servers), {})


if __name__ == "__main__":
    unittest.main()
