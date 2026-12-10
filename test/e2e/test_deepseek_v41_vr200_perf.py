# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Decode speed of DeepSeek-V4.1-Flash with --enable-nvidia-megakernel against native
SGLang on Rubin (VR200): by default 4 x VR200, TP4 EP1, DSpark block 5, up to 8 running
requests, the layout of the measured PD decode. The accuracy half of the pair is
test_deepseek_v41_vr200_acc.py; correctness is judged there, not here. The layouts,
the arms and the hand runs of TP8 and PD are deepseek_v41_vr200_server.py's.

The arms: the baseline is native SGLang, the launch without the flag; the candidate is
the same launch with it. One measurement-only override, on both arms:
SGLANG_SIMULATE_ACC_LEN=3.51 fixes the accepted length (the length the Rubin defaults
were measured at), so both arms run the same number of verify steps per token (its
text is meaningless: never an accuracy setting). The baseline launches, is measured
and torn down; then the candidate, on the same GPUs.

The workload is the static decode table, benchmark/static_table.py run as a subprocess:
unique 8K-token prompts, 1K new tokens, streamed, greedy, closed loop; per point 2 x C
warm-up requests, then 5 x C timed ones, and the point's number is the median tokens
per second per user. The points: 1, 4 and 8 requests (TP8: 1), each a width the
megakernel covers at this layout. Each arm, once it is up, runs one untimed pass over
the points and then R timed passes, each on fresh prompt seeds (--salt, the same seeds
on both arms), alternate passes in reverse point order.

The rules, chosen before the numbers (minimax_m31_verdict.py states why), per point on
the passes' numbers:
- every point is covered: the candidate's slowest pass must beat the baseline's
  fastest pass, a speed claim outside the observed noise; each point is judged on its
  own, so no point's regression hides in an aggregate;
- engagement: the candidate's log holds the ``active`` line of the target and the
  DSpark draft spec on every rank and their decode-graph coverage lines; the
  baseline's log holds no megakernel line.
The log gets, per point, both arms' mean tokens per second per user, the relative change
and each arm's spread. A launch or a pass that fails fails the file.

SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_CONCURRENCY sets the points (default 1,4,8, at most
the layout's requests), SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES sets R (default 3, the
least the rules take) and SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_ACC_LEN the accepted
length. On a hand run, launch both arms with SGLANG_SIMULATE_ACC_LEN set to it. Two
launches and four passes an arm take about 40 minutes."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import minimax_m31_verdict as verdict
from deepseek_v41_vr200_server import (
    BASELINE,
    CANDIDATE,
    CASE,
    LAYOUT,
    compare,
    engagement_failures,
)
from sglang.test.test_utils import CustomTestCase

STATIC_TABLE = Path(__file__).resolve().parents[2] / "benchmark" / "static_table.py"
ISL, OSL = 8192, 1024
_DEFAULT_POINTS = ",".join(str(c) for c in (1, 4, 8) if c <= LAYOUT.requests)
CONCURRENCY = [
    int(c)
    for c in os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_CONCURRENCY", _DEFAULT_POINTS
    ).split(",")
]
PASSES = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES", "3"))
# Measurement only: both arms accept the same length, so they run the same steps
MEASUREMENT_ENV = {
    "SGLANG_SIMULATE_ACC_LEN": os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_ACC_LEN", "3.51"
    )
}
PASS_TIMEOUT = 1800


def static_table(url: str, out: Path, salt: str, reverse: bool = False) -> dict:
    """One pass of benchmark/static_table.py over the points: concurrency -> the
    median tokens per second per user."""
    command = [
        sys.executable, str(STATIC_TABLE), "--base-url", url,
        "--isl", str(ISL), "--osl", str(OSL),
        "--conc", ",".join(map(str, CONCURRENCY)),
        "--salt", salt, "--label", f"{out.parent.name}-{out.name}", "--out", str(out),
    ]  # fmt: skip
    if reverse:
        command.append("--reverse")
    subprocess.run(command, check=True, timeout=PASS_TIMEOUT)
    rows = map(json.loads, (out / "summary.jsonl").read_text().splitlines())
    points = {row["conc"]: row["tps_user_p50"] for row in rows}
    if sorted(points) != sorted(CONCURRENCY):
        raise RuntimeError(f"{out.name} measured {sorted(points)}, not {CONCURRENCY}")
    return points


def measure(url: str) -> list:
    """[concurrency, the timed passes' tokens per second per user] per point."""
    with tempfile.TemporaryDirectory() as out:
        static_table(url, Path(out) / "warm-up", salt="warm-up")
        passes = [
            static_table(url, Path(out) / f"r{i}", salt=f"r{i}", reverse=i % 2 == 0)
            for i in range(1, PASSES + 1)
        ]
    return [[c, [points[c] for points in passes]] for c in CONCURRENCY]


class TestPerformanceAgainstNativeSGLang(CustomTestCase):
    """Both arms over the same points; each test reads one rule's verdicts."""

    @classmethod
    def setUpClass(cls):
        if len(set(CONCURRENCY)) != len(CONCURRENCY) or not all(
            1 <= c <= LAYOUT.requests for c in CONCURRENCY
        ):
            raise ValueError(f"points {CONCURRENCY}: distinct, 1 to {LAYOUT.requests}")
        if PASSES < verdict.MIN_PASSES:
            raise ValueError(f"{PASSES} passes: the rules take {verdict.MIN_PASSES}")
        cls.arms = compare("perf", measure, extra_env=MEASUREMENT_ENV)
        cls.verdicts = {}
        if len(cls.arms) < 2:
            return
        passes = {arm: dict(map(tuple, r)) for arm, (r, _) in cls.arms.items()}
        cls.verdicts = {
            c: verdict.speed_verdict(passes[BASELINE][c], passes[CANDIDATE][c], True)
            for c in CONCURRENCY
        }
        rows = [verdict.speed_row(c, v) for c, v in sorted(cls.verdicts.items())]
        print(
            f"\n{CASE}; static decode table, {ISL} in / {OSL} out, streamed; "
            f"{MEASUREMENT_ENV} on both arms; {PASSES} passes an arm, +- is half "
            "their range over their mean\n"
            + verdict.table(verdict.SPEED_HEADER, rows)
            + f"\ntokens per second per user of each pass: {passes}",
            flush=True,
        )

    def setUp(self):
        if len(self.arms) < 2:
            self.skipTest(
                f"recorded {list(self.arms)}; run the other arm with the same "
                "SGLANG_NVIDIA_MEGAKERNEL_E2E_RECORD"
            )

    def test_every_point_is_faster_than_native(self):
        failed = [
            verdict.speed_row(c, v)
            for c, v in sorted(self.verdicts.items())
            if v.verdict != verdict.PASS
        ]
        self.assertEqual(failed, [])

    def test_only_the_candidate_runs_the_megakernel(self):
        self.assertEqual(engagement_failures(self.arms), {})


if __name__ == "__main__":
    unittest.main()
