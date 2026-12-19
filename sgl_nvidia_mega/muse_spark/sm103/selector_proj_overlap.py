# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``selector_proj_overlap`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks pass
through unless ``gate.on`` says the slot runs.

The DFLASH2 candidate selector (folded into the draft CUDA graph) first takes the candidate top-k from the target head
(draft head, top-k, cross-rank candidate exchange) and then builds its lattice (``CandidateSelector.build_lattice``),
which starts with ``hidden_projection`` of the draft block's predicted hidden states. SGLang asks
``CandidateSelector.early_projection`` for that projection before the candidates and hands its answer to
``build_lattice`` as ``projected_hidden``. This component answers it on a side stream: the side stream waits for the
calling stream, runs the selector's own ``hidden_projection`` on the same rows into a buffer allocated on the calling
stream, and records an event; the ``build_lattice`` hook makes the calling stream wait for that event before the
lattice reads it, so the side branch joins inside the same graph. Same module call on the same input: the lattice is
bit-identical.
"""

from __future__ import annotations

import logging

import torch

from sgl_nvidia_mega.muse_spark.components import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/dflash.py": (
        "CandidateSelector",
        "early_projection",
        "build_lattice",
        "build_lattice(projected_hidden)",
        "hidden_projection",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "selector_proj_overlap"
T_EARLY = "sglang.srt.models.dflash.CandidateSelector.early_projection"
T_LATTICE = "sglang.srt.models.dflash.CandidateSelector.build_lattice"

_streams: dict = {}
# id(projection handed out by early_projection) -> (that projection, the side stream's event that finishes it)
_pending: dict = {}


# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME)


def _side(device: torch.device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _streams.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _streams[idx] = s
    return s


def around_early_projection(original, sel, hidden_states):
    proj_mod = sel.hidden_projection
    if not hidden_states.is_cuda or not _on():
        return original(sel, hidden_states)
    main = torch.cuda.current_stream(hidden_states.device)
    side = _side(hidden_states.device)
    # allocated on the calling stream, so the buffer's lifetime follows the stream (and graph) that reads it
    out = torch.empty(
        hidden_states.shape[:-1] + (proj_mod.out_features,),
        dtype=proj_mod.weight.dtype,
        device=hidden_states.device,
    )
    side.wait_stream(main)
    with torch.cuda.stream(side):
        out.copy_(proj_mod(hidden_states))
    ev = torch.cuda.Event()
    ev.record(side)
    _pending[id(out)] = (out, ev)
    return out


def around_build_lattice(original, sel, *args, **kwargs):
    projected = kwargs.get("projected_hidden")
    handed = None if projected is None else _pending.pop(id(projected), None)
    if handed is not None and handed[0] is projected:
        ev = handed[1]
        torch.cuda.current_stream(projected.device).wait_event(ev)
        # the sampler runs only inside the draft graph: count the capture too, so a silent miss shows up
        bed.count(
            NAME,
            "overlapped:capture"
            if torch.cuda.is_current_stream_capturing()
            else "overlapped",
        )
    return original(sel, *args, **kwargs)


def register() -> bool:
    """The hooks register under the flag; returns False: the slot runs only when the build's decision holds it
    (``gate``)."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def early_hook(original, *args, **kwargs):
        if kwargs or len(args) != 2:
            return original(*args, **kwargs)
        return around_early_projection(original, *args)

    HookRegistry.register(T_EARLY, early_hook, HookType.AROUND)
    HookRegistry.register(T_LATTICE, around_build_lattice, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
