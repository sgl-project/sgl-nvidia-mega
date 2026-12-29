# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The environment switches of the speculative step graph and its fusions.

Each defaults to off. ``hooks.register`` installs only the hooks of the switches
that are on, so with all of them off SGLang runs unchanged. The names are the ones
of SGLang's tree with these changes, so a launch script serves both.
"""

from __future__ import annotations

import os

# One CUDA graph per EAGLE v2 decode step (SGLang's tree:
# --enable-speculative-step-cuda-graph), reusing the per-stage CUDA graphs.
STEP_GRAPH = "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH"
# Simulated acceptance (benchmarking) with the post-verify graphs off (as the step graph
# needs them): stage the forced length on the device for the eager verify and the step
# graph alike, as those graphs do, so the verify keeps SGLang's fused chain acceptance and
# chain top-p sampling instead of the host-length reference path (top-p renorm, tree
# sampling kernel and a TP broadcast). Same forced-length stream (one draw per verify,
# same generator); real-acceptance runs are unchanged.
STEP_GRAPH_CHAIN_VERIFY = "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH_CHAIN_VERIFY"
# Allow the step graph on a PD decode worker (disaggregation_mode decode).
STEP_GRAPH_PD_DECODE = "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH_PD_DECODE"
# Log the step graph's per-step outcome counts every N decode steps (0 = off).
STEP_GRAPH_STATS_INTERVAL = "SGLANG_NVIDIA_MEGAKERNEL_SPEC_STEP_GRAPH_STATS_INTERVAL"
# Copy the step's live inputs into the graph's static buffers in one launch.
STEP_GRAPH_FUSED_INPUT_COPY = "SGLANG_SPEC_STEP_GRAPH_FUSED_INPUT_COPY"
# predict / accept_index / num_correct_drafts as views of one buffer: one rank-0
# TP broadcast of the verify result instead of three.
PACKED_VERIFY_BROADCAST = "SGLANG_SPEC_PACKED_VERIFY_BROADCAST"
# Chain sampled verify: no zero-filled draft_probs.
LEAN_SAMPLED_VERIFY = "SGLANG_SPEC_LEAN_SAMPLED_VERIFY"
# With LEAN_SAMPLED_VERIFY: the sampling passes split over vocabulary chunks.
CHUNKED_VERIFY_SAMPLING = "SGLANG_SPEC_CHUNKED_VERIFY_SAMPLING"
# The topk-1 draft-extend argmax, unit probs and DSA seed gather in two launches.
FUSED_DRAFT_EXTEND_TAIL = "SGLANG_SPEC_FUSED_DRAFT_EXTEND_TAIL"
# The relay rows (FutureMap): one scatter per stash, row views for one request.
FUSED_RELAY = "SGLANG_SPEC_FUSED_RELAY"
# The per-replay simulated acceptance length is written by one launch carrying the
# value as a kernel argument, instead of a pinned-ring host-to-device copy. Same
# name as the SGLang switch (srt/environ.py).
HOST_INTS_AS_KERNEL_ARGS = "SGLANG_OPT_SPEC_HOST_INTS_AS_KERNEL_ARGS"
# With STEP_GRAPH_FUSED_INPUT_COPY and HOST_INTS_AS_KERNEL_ARGS: a replay's input
# copy and the simulated acceptance length (simulated acceptance only) in one launch.
STEP_GRAPH_FUSED_PRELUDE = "SGLANG_OPT_SPEC_STEP_GRAPH_FUSED_PRELUDE"
# With STEP_GRAPH_FUSED_PRELUDE: the verify's mamba track-slot gather is deferred and
# made by that launch, into the graph's static input and the live tensor.
STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER = (
    "SGLANG_OPT_SPEC_STEP_GRAPH_PRELUDE_TRACK_SLOT_GATHER"
)
# The FutureMap seq-lens publish is captured at the end of the step graph; a replay
# then only records the publish event.
STEP_GRAPH_PUBLISH_IN_GRAPH = "SGLANG_OPT_SPEC_STEP_GRAPH_PUBLISH_IN_GRAPH"
# The step graph's output ring commit in one launch.
STEP_GRAPH_RING_COMMIT_ONE_LAUNCH = "SGLANG_OPT_SPEC_STEP_GRAPH_RING_COMMIT_ONE_LAUNCH"

ALL = (
    STEP_GRAPH,
    STEP_GRAPH_FUSED_INPUT_COPY,
    STEP_GRAPH_CHAIN_VERIFY,
    PACKED_VERIFY_BROADCAST,
    LEAN_SAMPLED_VERIFY,
    CHUNKED_VERIFY_SAMPLING,
    FUSED_DRAFT_EXTEND_TAIL,
    FUSED_RELAY,
)


def enabled(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def int_value(name: str, default: int = 0) -> int:
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name}={value!r} is not an integer") from exc


def any_enabled() -> bool:
    return any(enabled(name) for name in ALL)
