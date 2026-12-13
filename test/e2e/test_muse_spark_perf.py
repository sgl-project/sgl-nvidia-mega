# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Decode speed of Muse Spark with --enable-nvidia-megakernel against native SGLang:
4 x GB300, TP4 = EP4, NVFP4 checkpoint, DFlash with 8 draft tokens, one server for
1-34 running requests. The accuracy half of the pair is test_muse_spark_acc.py;
correctness is judged there, not here.

The arms (muse_spark_server.py): the baseline is native SGLang, the launch without the
flag; the candidate is the same launch with it and its shipped slots. Same SGLang, same
checkpoint, arguments and environment, real speculative acceptance on both arms (no
measurement-only override). The baseline launches, is measured and torn down; then the
candidate, on the same GPUs.

The workload is the static decode table, benchmark/static_table.py run as a subprocess:
unique 8K-token prompts, 1K new tokens, streamed, greedy, closed loop; per point 2 x C
warm-up requests, then 5 x C timed ones, and the point's number is the median tokens
per second per user. The points: concurrency 1 (one-request verify steps), 16 and 34
(the largest decode graph). Each arm, once it is up, runs one untimed pass over the
points and then R timed passes, each on fresh prompt seeds (the same seeds on both
arms), alternate passes in reverse point order.

The rules, chosen before the numbers (minimax_m31_verdict.py states why), per point on
the passes' numbers; an arm's spread is half its range over its mean:
- every point: the candidate's mean must not be below the baseline's mean by more than
  the larger of 3% and the sum of the two arms' spreads; each point is judged on its
  own, so no regression hides in an aggregate;
- engagement: the candidate's log holds the Muse Spark spec's ``active`` line on every
  rank and its decode-graph coverage line; the baseline's log holds no megakernel line.
The log gets, per point, both arms' mean tokens per second per user, the relative change
and each arm's spread. A launch or a pass that fails fails the file.

SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_CONCURRENCY sets the points (default 1,16,34; 1 to 34)
and SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES sets R (default 3, the least the rules
take); the other variables are muse_spark_server.py's."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import minimax_m31_verdict as verdict
from muse_spark_server import (
    ARMS,
    BASELINE,
    CANDIDATE,
    CASE,
    MAX_REQUESTS,
    engagement_failures,
    serve,
)
from sglang.test.test_utils import CustomTestCase

STATIC_TABLE = Path(__file__).resolve().parents[2] / "benchmark" / "static_table.py"
ISL, OSL = 8192, 1024
CONCURRENCY = [
    int(c)
    for c in os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_CONCURRENCY", f"1,16,{MAX_REQUESTS}"
    ).split(",")
]
PASSES = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_PERF_PASSES", "3"))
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


def measure(url: str, out: Path) -> dict:
    """Concurrency -> the timed passes' tokens per second per user."""
    static_table(url, out / "warm-up", salt="warm-up")
    passes = [
        static_table(url, out / f"r{i}", salt=f"r{i}", reverse=i % 2 == 0)
        for i in range(1, PASSES + 1)
    ]
    return {c: [points[c] for points in passes] for c in CONCURRENCY}


class TestPerformanceAgainstNativeSGLang(CustomTestCase):
    """Both arms over the same points; each test reads the rule's verdicts."""

    @classmethod
    def setUpClass(cls):
        if len(set(CONCURRENCY)) != len(CONCURRENCY) or not all(
            1 <= c <= MAX_REQUESTS for c in CONCURRENCY
        ):
            raise ValueError(f"points {CONCURRENCY}: distinct, 1 to {MAX_REQUESTS}")
        if PASSES < verdict.MIN_PASSES:
            raise ValueError(f"{PASSES} passes: the rules take {verdict.MIN_PASSES}")
        cls.servers, cls.passes = {}, {}
        with tempfile.TemporaryDirectory() as out:
            for arm, megakernel in ARMS.items():
                with serve(megakernel) as server:
                    cls.servers[arm] = server
                    cls.passes[arm] = measure(
                        server.url, Path(out) / arm.replace(" ", "-")
                    )
        cls.verdicts = {
            c: verdict.speed_verdict(
                cls.passes[BASELINE][c], cls.passes[CANDIDATE][c], fused=False
            )
            for c in CONCURRENCY
        }
        rows = [verdict.speed_row(c, v) for c, v in sorted(cls.verdicts.items())]
        print(
            f"\n{CASE}; static decode table, {ISL} in / {OSL} out, streamed; real "
            f"speculative acceptance; {PASSES} passes an arm, +- is half their range "
            "over their mean\n"
            + verdict.table(verdict.SPEED_HEADER, rows)
            + f"\ntokens per second per user of each pass: {cls.passes}",
            flush=True,
        )

    def test_no_point_regresses(self):
        failed = [
            verdict.speed_row(c, v)
            for c, v in sorted(self.verdicts.items())
            if v.verdict != verdict.PASS
        ]
        self.assertEqual(failed, [])

    def test_only_the_candidate_runs_the_megakernel(self):
        self.assertEqual(engagement_failures(self.servers), {})


if __name__ == "__main__":
    unittest.main()
