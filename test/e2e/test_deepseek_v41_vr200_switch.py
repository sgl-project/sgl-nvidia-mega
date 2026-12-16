# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The switch on Rubin (4 x VR200, TP4 EP1, DSpark block 5, up to 8 requests): its
stock step against SGLang's, as test_deepseek_v41_switch.py checks it on GB300. With
every slot off, the covered step runs each package's stock code, which must reproduce
SGLang's decode step exactly on every eager verify step of 1 to 8 requests (6 to 48
rows).

The running batch ramps one request at a time: request k + 1 is sent once request k has
had a verify step (a second token), and every request asks for more tokens than the
ramp takes, so the batch runs each size from 1 to 8 (GB300's test sends batches of 1,
2, 4 and 8 at once, and how the scheduler admits them decides which widths run). The
launch turns off SGLang's min-free-slots delay, which DSpark turns on: at 8 slots it
holds a queued request until 2 are free, so the 8th would wait for 2 others to end.

Every sequence stays below 512 tokens (a 20-token prompt and RAMP_TOKENS). Past that,
SGLang's own forward, run twice on the same verify step (SGLANG_NVIDIA_MEGAKERNEL_PARITY
"control"), differs from itself on VR200, so no comparison can be bitwise there."""

import concurrent.futures
import json
import threading
import time
import unittest
from pathlib import Path

import requests
import test_deepseek_v41_switch as gb300
from deepseek_v41_server import VR200_REQUESTS, VR200_TP4_ARGS
from sglang.test.test_utils import DEFAULT_URL_FOR_TEST

# More tokens than the ramp takes, so no request finishes before the batch is full,
# and few enough that every sequence stays below 512 tokens
RAMP_TOKENS = 448
# Seconds a request may take to reach its first verify step
RAMP_WAIT = 600
# Verify rows of each running-batch size the ramp covers (6 a request)
RAMP_ROWS = {6 * n for n in range(1, VR200_REQUESTS + 1)}


class TestStockStepIsSGLangsOnVR200(gb300.TestStockStepIsSGLangs):
    args = VR200_TP4_ARGS + ["--min-free-slots-delay", "1"]  # 1 turns the delay off

    def _stream(self, i: int, decoding: threading.Event, finished: threading.Event):
        """Stream request ``i`` to the end; ``decoding`` is set at its second token
        (the first comes from its prefill, every later one from a verify step)."""
        try:
            with requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={
                    "text": f"Question {i}: explain step by step whether {i} * 17 + 3 is odd.",
                    "stream": True,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": RAMP_TOKENS,
                        "ignore_eos": True,
                    },
                },
                stream=True,
                timeout=1800,
            ) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                        continue
                    if json.loads(line[5:])["meta_info"]["completion_tokens"] >= 2:
                        decoding.set()
        finally:
            finished.set()

    def test_every_covered_width_is_bitwise(self):
        decoding = [threading.Event() for _ in range(VR200_REQUESTS)]
        finished = [threading.Event() for _ in range(VR200_REQUESTS)]
        with concurrent.futures.ThreadPoolExecutor(VR200_REQUESTS) as pool:
            futures = []
            for i in range(VR200_REQUESTS):
                futures.append(pool.submit(self._stream, i, decoding[i], finished[i]))
                deadline = time.monotonic() + RAMP_WAIT
                while not decoding[i].wait(1):
                    if finished[i].is_set() or time.monotonic() > deadline:
                        break
                early = [k + 1 for k in range(i + 1) if finished[k].is_set()]
                for k in range(i + 1):  # a request that failed raises here
                    if finished[k].is_set():
                        futures[k].result()
                self.assertTrue(
                    decoding[i].is_set(), f"request {i + 1} had no verify step"
                )
                self.assertEqual(
                    early,
                    [],
                    f"requests {early} ended before the batch reached {i + 1}",
                )
            for future in futures:
                future.result()
        text = "".join(Path(f.name).read_text() for f in self.logs)
        found = gb300.LINE.findall(text)
        self.assertTrue(found, "no parity line: the covered steps did not run")
        diffs = [
            line
            for line in found
            if line[1] not in gb300.EQUAL or line[2] not in gb300.EQUAL
        ]
        self.assertEqual(diffs, [], f"{len(diffs)} of {len(found)} steps differ")
        self.assertLessEqual(RAMP_ROWS, {int(rows) for rows, *_ in found})


if __name__ == "__main__":
    unittest.main()
