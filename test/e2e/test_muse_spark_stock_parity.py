# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The flag with every slot off against native SGLang, on Muse Spark: 4 x GB300,
TP4 = EP4, NVFP4 checkpoint, DFlash with 8 draft tokens (muse_spark_server.py).

With ``SGLANG_NVIDIA_MEGAKERNEL_SLOTS=""`` the spec admits the setup and builds, but no
slot runs: every hook it registered passes through to SGLang's own code, so the server
must answer exactly as native SGLang does. The test launches native SGLang, then the
same launch with the flag and no slot, asks both the same first N GSM8K questions one
at a time, greedy (every verify step a one-request step, the same batch on both arms),
and requires the same text for every question. The flag-on arm's log must also hold
the spec's ``active`` line on every rank, so the comparison is with the spec loaded.

SGLANG_NVIDIA_MEGAKERNEL_E2E_PARITY_QUESTIONS sets N (default 50); the other variables
are muse_spark_server.py's."""

import os
import unittest

import minimax_m31_verdict as verdict
from muse_spark_server import ARMS, BASELINE, CANDIDATE, TP, ask, questions, serve
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.muse_spark import spec

QUESTIONS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PARITY_QUESTIONS", "50"))
MAX_TOKENS = 1024


class TestNoSlotIsNativeSGLang(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.replies, cls.servers = {}, {}
        rows = questions(QUESTIONS)
        for arm, megakernel in ARMS.items():
            with serve(megakernel, slots="" if megakernel else None) as server:
                cls.replies[arm] = [ask(server.url, row, MAX_TOKENS) for row in rows]
                cls.servers[arm] = server
        same = sum(
            a == b for a, b in zip(cls.replies[BASELINE], cls.replies[CANDIDATE])
        )
        print(f"\nno slot vs native SGLang: {same} of {QUESTIONS} replies identical")

    def test_every_reply_is_native_sglangs(self):
        differ = [
            i
            for i, (a, b) in enumerate(
                zip(self.replies[BASELINE], self.replies[CANDIDATE])
            )
            if a != b
        ]
        self.assertEqual(differ, [], "questions whose replies differ")

    def test_the_spec_is_loaded_with_no_slot(self):
        active = verdict.active_ranks(self.servers[CANDIDATE].log())
        self.assertEqual(active.get(spec.SPEC.name), set(range(TP)))
        self.assertEqual(verdict.baseline_reasons(self.servers[BASELINE].log(), TP), [])


if __name__ == "__main__":
    unittest.main()
