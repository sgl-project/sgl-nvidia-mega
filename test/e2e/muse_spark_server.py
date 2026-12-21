# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark servers the end-to-end tests launch, and what the tests share:
GB300, TP4 = EP4, NVFP4 checkpoint, DFlash (8 draft tokens, the DFlash2 draft),
pages of 128, up to 34 running requests in one server (the TP4 point of the model page).

The accuracy and the performance test (test_muse_spark_acc.py, test_muse_spark_perf.py)
compare two arms on the same GPUs, one after the other: the baseline, native SGLang
(``serve(megakernel=False)``: the launch below without the flag), and the candidate,
the same launch with --enable-nvidia-megakernel. Both arms get the same arguments and
the same environment, so they differ only by the flag; an arm is torn down, and its GPU
memory released, before the next one launches. The stock-parity test
(test_muse_spark_stock_parity.py) launches the candidate with every slot off.

The environment of both arms (the served setup's):
- SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=0: the NVFP4 activations take one scale
  per tensor, which the slots that fuse the activation quant are built for;
- SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1, SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS=1,
  FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT=2: SGLang's and FlashInfer's settings of the
  served setup, on both arms;
- no SGLANG_SIMULATE_ACC_* from the caller, which ``serve`` refuses: every test runs on
  real speculative acceptance.

What the caller sets:
- SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH: the checkpoint (default: the Hub id);
- SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS: more server arguments, for both arms;
- SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K: a local GSM8K test.jsonl (default: downloaded).
SGLANG_NVIDIA_MEGAKERNEL_E2E_URL is not read: a server that is already up is one arm,
and the two arms cannot share the GPUs, so these tests launch both themselves.

The rules the tests judge by are minimax_m31_verdict.py's (no model in them): the paired
sign test on GSM8K, the per-point speed rule, and the reading of SGLang's megakernel lines."""

import contextlib
import os
import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import minimax_m31_verdict as verdict
import requests
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import download_and_cache_file, read_jsonl

from sgl_nvidia_mega.muse_spark import spec
from sgl_nvidia_mega.muse_spark.runtime import SLOTS_ENV
from sgl_nvidia_mega.plugin import FLAG_CLI

MODEL = os.environ.get(
    "SGLANG_NVIDIA_MEGAKERNEL_E2E_MODEL_PATH",
    "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
)
DRAFT = "RadixArk/Muse-Spark-Open-DFlash2"
DRAFT_REVISION = "46c90f412549c472941a68382d91a99e5e6372a0"
TP = 4
MAX_REQUESTS = 34
ENV = {
    "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION": "0",
    "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING": "1",
    "SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS": "1",
    "FLASHINFER_TRTLLM_GEN_MULTI_WAVE_KV_SPLIT": "2",
}
# Measurement-only overrides a launch must not inherit from the caller's environment
SIMULATED_ACCEPTANCE = "SGLANG_SIMULATE_ACC_"
ARGS = [
    "--trust-remote-code",
    "--tp",
    str(TP),
    "--ep-size",
    str(TP),
    "--quantization",
    "modelopt_fp4",
    "--moe-runner-backend",
    "flashinfer_trtllm",
    "--kv-cache-dtype",
    "fp8_e4m3",
    "--page-size",
    "128",
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-draft-model-path",
    DRAFT,
    "--speculative-draft-model-revision",
    DRAFT_REVISION,
    "--speculative-num-draft-tokens",
    "8",
    "--speculative-draft-attention-backend",
    "trtllm_mha",
    "--enable-layernorm-sp",
    "--enable-megamoe-for-layernorm-sp",
    "--layernorm-sp-min-tokens",
    "1024",
    "--swa-full-tokens-ratio",
    "0.2",
    "--max-running-requests",
    str(MAX_REQUESTS),
    "--cuda-graph-max-bs-decode",
    str(MAX_REQUESTS),
    "--chunked-prefill-size",
    "16384",
    "--max-prefill-tokens",
    "16384",
    "--mem-fraction-static",
    "0.96",
    "--reasoning-parser",
    "muse",
    # the chat template's date stays fixed, so every arm sees the same prompt
    "--default-chat-template-kwargs",
    '{"current_date": ""}',
    "--watchdog-timeout",
    "3600",
] + os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_E2E_EXTRA_ARGS", "").split()
LAUNCH_TIMEOUT = 3600
# The arms in launch order: name -> whether the launch has the flag
BASELINE, CANDIDATE = "native SGLang", "megakernel"
ARMS = {BASELINE: False, CANDIDATE: True}
CASE = "Muse Spark, 4 x GB300, TP4 = EP4, NVFP4, DFlash (8 draft tokens), page 128"


def candidate_reasons(log: str) -> list:
    """Why the log does not show the Muse Spark spec serving the candidate ([] when it
    does): its ``active`` line on every rank and its decode-graph coverage line, with
    the one-request graph among the batch sizes."""
    reasons = []
    missing = sorted(
        set(range(TP)) - verdict.active_ranks(log).get(spec.SPEC.name, set())
    )
    if missing:
        reasons.append(f"{spec.SPEC.name}: no 'active' line on ranks {missing}")
    sizes = verdict.graph_batch_sizes(log).get(spec.SPEC.name)
    if not sizes or 1 not in sizes:
        reasons.append(
            f"{spec.SPEC.name}: runs the decode graphs of batch sizes {sizes}"
        )
    return reasons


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
        """Why the log does not show the path this arm claims ([] when it does)."""
        if self.megakernel:
            return candidate_reasons(self.log())
        return verdict.baseline_reasons(self.log(), TP)

    def close(self) -> None:
        if self.process is not None:
            terminate_and_kill_process_tree(self.process)
        self._log = self.log()
        for log in self._logs:
            log.close()


@contextlib.contextmanager
def serve(megakernel: bool, slots=None):
    """Launch one arm and tear it down on exit; a launch that fails raises. ``slots``
    (with the flag): the value of SGLANG_NVIDIA_MEGAKERNEL_SLOTS, "" for every step's
    stock code; None keeps the shipped slots."""
    # popen_launch_server hands the server this process's environment too
    inherited = sorted(
        k for k in os.environ if k.startswith(SIMULATED_ACCEPTANCE) or k == SLOTS_ENV
    )
    if inherited:
        raise RuntimeError(
            f"unset {inherited}: the arms run on real acceptance, and the tests set "
            "the slots themselves"
        )
    env = {**os.environ, **ENV}
    if slots is not None:
        env[SLOTS_ENV] = slots
    server = Server(
        megakernel,
        tuple(tempfile.NamedTemporaryFile("w+", suffix=s) for s in (".out", ".err")),
    )
    try:
        server.process = popen_launch_server(
            MODEL,
            server.url,
            timeout=LAUNCH_TIMEOUT,
            other_args=ARGS + ([FLAG_CLI] if megakernel else []),
            env=env,
            return_stdout_stderr=server._logs,
        )
        yield server
    finally:
        server.close()


def engagement_failures(servers: dict) -> dict:
    """Arm name -> why its log does not show its path; {} when every arm's does."""
    return {name: why for name, s in servers.items() if (why := s.reasons())}


GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/master/"
    "grade_school_math/data/test.jsonl"
)
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def questions(n: int) -> list:
    """The first n GSM8K test questions, the same for every arm."""
    path = os.environ.get(
        "SGLANG_NVIDIA_MEGAKERNEL_E2E_GSM8K"
    ) or download_and_cache_file(GSM8K_URL)
    rows = list(read_jsonl(path))[:n]
    if n < 1 or len(rows) < n:
        raise ValueError(f"{path} holds {len(rows)} of the {n} questions asked for")
    return rows


def chat(url: str, text: str, max_tokens: int) -> str:
    r = requests.post(
        url + "/v1/chat/completions",
        json={
            "model": "default",
            "messages": [{"role": "user", "content": text}],
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        timeout=900,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def ask(url: str, row: dict, max_tokens: int = 4096) -> str:
    return chat(
        url,
        row["question"] + "\nGive the final answer as a number at the end.",
        max_tokens,
    )


def correct(url: str, row: dict) -> bool:
    want = float(row["answer"].split("####")[-1].strip().replace(",", ""))
    found = NUMBER.findall(ask(url, row))
    return bool(found) and float(found[-1].replace(",", "").rstrip(".")) == want


def gsm8k(url: str, n: int, threads: int) -> list:
    """Chat GSM8K, greedy: per question, in order, whether the reply's last number is
    the answer; ``threads`` questions at a time."""
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(lambda row: correct(url, row), questions(n)))
