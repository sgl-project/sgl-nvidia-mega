# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The DeepSeek-V4.1-Flash comparison on Rubin (VR200, SM107) against native SGLang,
and what its tests share (test_deepseek_v41_vr200_acc.py, _perf.py): the arms, the
layouts, the workload and the reading of an arm's log.

The arms: the baseline is native SGLang, the launch without --enable-nvidia-megakernel;
the candidate is the same launch with it. Same SGLang, checkpoint, arguments and
environment, SGLang's runtime optimizations included: both launches set
SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1 (ARM_ENV), as the docs' launches do, so
the comparison isolates the megakernel. An arm is torn down, and its GPU memory released,
before the next one launches. The rules are
minimax_m31_verdict.py's (model independent; test/unit checks them).

The layouts (SGLANG_NVIDIA_MEGAKERNEL_E2E_LAYOUT), the ones the Rubin defaults were
measured at:
- ``tp4`` (default, CI): 4 x VR200 on one host, TP4 EP1, DSpark block 5 (6 verify rows
  a request), up to 8 running requests: the PD decode's layout, served aggregated here
  (deepseek_v41_server.VR200_TP4_ARGS). The tests launch both arms themselves.
- ``tp8``: 8 x VR200 on two trays, TP8 EP1, one request; ``pd``: PD decode at TP4 EP1
  behind a TP2 EP2 prefill, up to 8 requests a decode server. Neither fits one host, so
  each arm is launched by hand (docs/models/deepseek_v41.md, "Rubin (VR200)"; both
  with SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1, as ARM_ENV) and measured
  by a run of the test against it: SGLANG_NVIDIA_MEGAKERNEL_E2E_URL (the
  server, or PD's frontend), SGLANG_NVIDIA_MEGAKERNEL_E2E_ARM (``baseline`` or
  ``candidate``), SGLANG_NVIDIA_MEGAKERNEL_E2E_LOGS (the arm's server logs, every TP
  rank's lines; for PD one decode server's, separated by ``os.pathsep``) and
  SGLANG_NVIDIA_MEGAKERNEL_E2E_RECORD (a directory both runs share). Each run records
  its arm there; the verdicts are read by the run that finds both arms recorded, and
  skipped until then.

What the caller sets as well: SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH and
SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS (deepseek_v41_server.py), and
SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K: a local GSM8K test.jsonl (default: downloaded). A
launching run refuses an inherited slot list, simulated acceptance, fixed routing and
SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION: each arm sets its own (ARM_ENV),
and the performance test names its own measurement-only override."""

import contextlib
import json
import os
import random
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import minimax_m31_verdict as verdict
import requests
from deepseek_v41_server import ENV, MODEL, URL, VR200_REQUESTS, VR200_TP4_ARGS
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import download_and_cache_file, read_jsonl

from sgl_nvidia_mega.deepseek_v41 import draft, spec
from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS_ENV
from sgl_nvidia_mega.deepseek_v41.runtime.bench import FIXED_ENV
from sgl_nvidia_mega.plugin import FLAG_CLI

LAUNCH_TIMEOUT = 3600
BASELINE, CANDIDATE = "native SGLang", "megakernel"
# The arms in launch order: name -> whether the launch has the flag
ARMS = {BASELINE: False, CANDIDATE: True}
# Each arm's own launch environment: SGLang's runtime optimizations on both arms
ARM_ENV = {
    arm: {"SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION": "1"}
    for arm in (BASELINE, CANDIDATE)
}
_ARM_KEYS = {"baseline": BASELINE, "candidate": CANDIDATE}


@dataclass(frozen=True)
class Layout:
    case: str  # as the tests print it
    tp: int  # the TP ranks whose lines the arm's log must hold
    requests: int  # running requests at most: the largest decode graph
    args: tuple  # the launch, or () when the arms are launched by hand


LAYOUTS = {
    "tp4": Layout(
        "DeepSeek-V4.1-Flash, 4 x VR200, TP4 EP1, DSpark block 5, "
        f"up to {VR200_REQUESTS} requests",
        4,
        VR200_REQUESTS,
        tuple(VR200_TP4_ARGS),
    ),
    "tp8": Layout(
        "DeepSeek-V4.1-Flash, 8 x VR200 (two trays), TP8 EP1, DSpark block 5, "
        "1 request",
        8,
        1,
        (),
    ),
    "pd": Layout(
        "DeepSeek-V4.1-Flash, VR200 PD: decode TP4 EP1 (DSpark block 5, up to "
        f"{VR200_REQUESTS} requests) behind a TP2 EP2 prefill",
        4,
        VR200_REQUESTS,
        (),
    ),
}
LAYOUT_NAME = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_LAYOUT", "tp4")
LAYOUT = LAYOUTS[LAYOUT_NAME]
CASE = LAYOUT.case
# What the candidate's log must show (verdict.candidate_reasons): both specs run the
# decode graphs of every batch size up to the layout's requests
SIZES = tuple(range(1, LAYOUT.requests + 1))
SPECS = {spec.SPEC.name: SIZES, draft.SPEC.name: SIZES}
# Settings a launch must not inherit from the caller's environment
REFUSED = (SLOTS_ENV, FIXED_ENV, "SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION")
SIMULATED_ACCEPTANCE = "SGLANG_SIMULATE_ACC_"


def _reasons(megakernel: bool, log: str) -> list:
    """Why the log does not show the path this arm claims ([] when it does)."""
    if megakernel:
        return verdict.candidate_reasons(log, LAYOUT.tp, SPECS)
    return verdict.baseline_reasons(log, LAYOUT.tp)


class Server:
    """One launched arm: its URL, its process and its log (kept after teardown)."""

    def __init__(self, megakernel: bool, logs):
        self.url, self.megakernel, self.process = DEFAULT_URL_FOR_TEST, megakernel, None
        self._logs, self._log = logs, None

    def log(self) -> str:
        if self._log is not None:
            return self._log
        return "".join(Path(f.name).read_text(errors="replace") for f in self._logs)

    def reasons(self) -> list:
        return _reasons(self.megakernel, self.log())

    def close(self) -> None:
        if self.process is not None:
            terminate_and_kill_process_tree(self.process)
        self._log = self.log()
        for log in self._logs:
            log.close()


@contextlib.contextmanager
def serve(megakernel: bool, extra_env=None):
    """Launch one arm of the ``tp4`` layout and tear it down on exit; a launch that
    fails raises."""
    inherited = sorted(
        k for k in os.environ if k in REFUSED or k.startswith(SIMULATED_ACCEPTANCE)
    )
    if inherited:
        raise RuntimeError(
            f"unset {inherited}: each arm sets its own (ARM_ENV), and the "
            "performance test sets its own measurement-only override"
        )
    server = Server(
        megakernel,
        tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")),
    )
    try:
        server.process = popen_launch_server(
            MODEL,
            server.url,
            timeout=LAUNCH_TIMEOUT,
            other_args=list(LAYOUT.args) + ([FLAG_CLI] if megakernel else []),
            env={
                **os.environ,
                **ENV,
                **ARM_ENV[CANDIDATE if megakernel else BASELINE],
                **(extra_env or {}),
            },
            return_stdout_stderr=server._logs,
        )
        yield server
    finally:
        server.close()


def compare(name: str, measure, extra_env=None) -> dict:
    """Arm name -> (what ``measure(url)`` returned, why its log does not show its path),
    for both arms; a hand run that finds only its own arm recorded returns that one.
    ``measure`` returns JSON data: a hand run records it."""
    if not URL:
        if not LAYOUT.args:
            raise RuntimeError(
                f"layout {LAYOUT_NAME} is launched by hand: set "
                "SGLANG_NVIDIA_MEGAKERNEL_E2E_URL and the other hand-run variables"
            )
        arms = {}
        for arm, megakernel in ARMS.items():
            with serve(megakernel, extra_env) as server:
                result = measure(server.url)
            arms[arm] = (result, server.reasons())
        return arms
    arm = _ARM_KEYS[os.environ["SGLANG_NVIDIA_MEGAKERNEL_E2E_ARM"]]
    logs = os.environ["SGLANG_NVIDIA_MEGAKERNEL_E2E_LOGS"].split(os.pathsep)
    record = Path(os.environ["SGLANG_NVIDIA_MEGAKERNEL_E2E_RECORD"])
    result = measure(URL)
    log = "".join(Path(p).read_text(errors="replace") for p in logs)
    record.mkdir(parents=True, exist_ok=True)
    mine = {"case": CASE, "result": result, "reasons": _reasons(ARMS[arm], log)}
    _path(record, name, arm).write_text(json.dumps(mine))
    arms = {}
    for other in ARMS:
        path = _path(record, name, other)
        if path.exists():
            data = json.loads(path.read_text())
            if data["case"] != CASE:
                raise RuntimeError(f"{path} records {data['case']!r}, not {CASE!r}")
            arms[other] = (data["result"], data["reasons"])
    return arms


def _path(record: Path, name: str, arm: str) -> Path:
    return record / f"{name}-{LAYOUT_NAME}-{arm.replace(' ', '-')}.json"


def engagement_failures(arms: dict) -> dict:
    """Arm name -> why its log does not show its path; {} when every arm's does."""
    return {arm: why for arm, (_, why) in arms.items() if why}


GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
SHOTS = 8


def _model(url: str) -> str:
    """The served model name (SGLang's, or the PD frontend's)."""
    r = requests.get(url + "/v1/models", timeout=60)
    r.raise_for_status()
    return r.json()["data"][0]["id"]


def _complete(url: str, model: str, prompt: str, max_tokens: int, stop=None) -> dict:
    r = requests.post(
        url + "/v1/completions",
        json={"model": model, "prompt": prompt, "max_tokens": max_tokens,
              "temperature": 0, "stop": stop},
        timeout=1800,
    )  # fmt: skip
    r.raise_for_status()
    return r.json()


def _last_integer(text: str):
    digits = "".join(c if c.isdigit() else " " for c in text.replace(",", "")).split()
    return int(digits[-1]) if digits else None


def gsm8k(url: str, n: int, threads: int) -> list:
    """Few-shot GSM8K (8 shots, 512 new tokens), greedy, through /v1/completions: per
    question, in order, whether the reply's last integer is the answer; ``threads``
    questions at a time. The shots are the test set's first 8 rows, the questions the
    n after them, the same for every arm."""
    path = os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K"
    ) or download_and_cache_file(GSM8K_URL)
    rows = list(read_jsonl(path))
    if n < 1 or len(rows) < SHOTS + n:
        raise ValueError(f"{path} holds {len(rows)} rows: not {SHOTS} shots and {n}")
    shots = "".join(
        f"Question: {r['question']}\nAnswer: {r['answer']}\n\n" for r in rows[:SHOTS]
    )
    model = _model(url)

    def correct(row) -> bool:
        reply = _complete(
            url, model, f"{shots}Question: {row['question']}\nAnswer:", 512,
            stop=["Question", "Assistant:", "<|separator|>"],
        )  # fmt: skip
        want = int(row["answer"].split("####")[-1].strip().replace(",", ""))
        return _last_integer(reply["choices"][0]["text"]) == want

    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(correct, rows[SHOTS : SHOTS + n]))


PASSKEY_FILLER = (
    "The grass is green. The sky is blue. The sun is yellow. Here we go. "
    "There and back again. "
)


def passkeys(url: str) -> list:
    """Three pass keys, each inside about 50K tokens of filler, past the indexer's
    candidate span (2048 blocks of 8 compressed positions per row, about 33K tokens
    at compress ratio 2): per key, [prompt tokens, whether the reply holds it]. The
    keys and their places are seeded, so every arm gets the same."""
    rng, model, found = random.Random(1), _model(url), []
    for _ in range(3):
        key = rng.randint(10000, 99999)
        body = PASSKEY_FILLER * 2700
        cut = rng.randint(len(body) // 8, len(body) // 4)
        prompt = (
            f"{body[:cut]} The pass key is {key}. Remember it. {key} is the pass "
            f"key. {body[cut:]}\nWhat is the pass key? The pass key is"
        )
        out = _complete(url, model, prompt, 16)
        found.append(
            [out["usage"]["prompt_tokens"], str(key) in out["choices"][0]["text"]]
        )
    return found
