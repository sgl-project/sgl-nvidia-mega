# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dtail1 (DTAIL-1, msfp): the TEP8 decode step's DFlash verify tail and the verify -> draft glue.

Verify tail: the vocab-parallel tail of ``vtails/tail.py`` at small and large M (up to ``_max_rows_l``), on the TP
group's push all-gather, run on the verify graph's own logits shard when the verify forward replayed a graph.
Draft projection: the worker's ``project_context`` (fc + column all-reduce + hidden_norm) starts on a side stream right
after the verify forward (same call, same inputs: bitwise). With AP3 (``_ap3``) the fc + zero-padded column placement
(``DFlashDraftModel.scatter_fc_columns``) run on a green-context stream of AP3_SMS SMs and the side-stream all-reduce
+ hidden_norm (``finish_fc_columns``) is issued after the fused tail's exchange (every rank: tail AG -> side AR -> draft
embedding AR, never two at once); the aux append graph, not the main stream, waits on it (``replay_aux``'s
``hidden_ready``), and the main stream waits on it before its next custom AR (the draft block embedding, or the
round's end when nothing consumed it).

Slot ``dtail1`` (``msfp.slot_on``): every hook registers on GB300 and passes through unless the slot runs (its rule:
``runtime/slots.py``).

Hooks (all AROUND, on DFlashWorkerV2's named steps):
  make_verify_tail          the worker's verify tail, when SGLang builds none
  on_verify_hidden          the verify graph flag for the tail; launch the side projection
  project_context           the side projection, when it projects this verify's hidden states
  replay_aux                AP3: the aux graph waits on the side projection (``hidden_ready``)
  embed_draft_block         AP3: the main stream waits on the side projection first
  forward_batch_generation  the round's end: the main stream waits on an unconsumed side projection

Settings (code values from the setup, ``msfp.facts()``):
  large-M row cap  ``_max_rows_l``: the widest verify step the decode graphs capture, at most MAX_ROWS_L (512 = 64
                   requests at block 8)
  AP3              ``_ap3``: on where the decode graphs capture verify steps wider than AP3_MIN_ROWS rows
"""

from __future__ import annotations

import logging
import time

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/dflash.py": (
        "fc_tp_columns",
        "quantizable",
        "get_attention_sliding_window_size",
        "scatter_fc_columns",
        "finish_fc_columns",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/kernel_plugins/nvidia/dflash_binding.py": (
        "DFlashBinding",
        '"aux_overlap"',
        '"draft_model"',
        '"draft_parallel_layout"',
        '"use_aux_graph"',
    ),
    "srt/speculative/dflash_worker_v2.py": (
        "make_verify_tail",
        "on_verify_hidden(hidden_states)",
        "on_verify_hidden(can_run_cuda_graph)",
        "project_context(target_hidden)",
        "replay_aux(hidden_ready)",
        "replay_aux(target_hidden)",
        "embed_draft_block",
        "forward_batch_generation",
    ),
    "srt/speculative/spec_utils.py": ("draft_tp_context",),
}


logger = logging.getLogger("dtail1")

LOG_S = 60.0  # stats log period (seconds)
AP3_SMS = 64  # SMs of the AP3 green context
MAX_ROWS_L = 512  # the large-M path's row cap (B64 at block 8; its merge buffers are sized for it)
# AP3 (the draft fc on a green context during the verify tail): where the decode graphs capture verify
# steps wider than this (more than 4 requests at block 8). The fc then reads more target hidden rows than the tail
# hides on the plain side stream; at 4 requests and fewer the dev recipes run without it. A shape bound, not measured
# per width.
AP3_MIN_ROWS = 32
# The DFlashBinding names the glue pulls
GLUE_NAMES = frozenset(
    {"aux_overlap", "draft_model", "draft_parallel_layout", "use_aux_graph"}
)
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"

_st = {
    "workers": {}
}  # id(worker) -> (binding, tail); "max_rows_l": decided once (_max_rows_l)
_D7 = {"c": {}, "t_log": 0.0}  # AP3 counters; "ap3": decided once (_ap3)


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("dtail1")


def _max_rows_l() -> int:
    if "max_rows_l" not in _st:
        from sgl_nvidia_mega.muse_spark.sm103 import msfp

        rows = msfp.facts().max_verify_rows
        _st["max_rows_l"] = MAX_ROWS_L if rows is None else min(MAX_ROWS_L, rows)
    return _st["max_rows_l"]


def _ap3() -> bool:
    if "ap3" not in _D7:
        from sgl_nvidia_mega.muse_spark.sm103 import msfp

        rows = msfp.facts().max_verify_rows
        _D7["ap3"] = rows is not None and rows > AP3_MIN_ROWS
    return _D7["ap3"]


def _d7c(k, n=1):
    _D7["c"][k] = _D7["c"].get(k, 0) + n


def _d7_log():
    now = time.time()
    if now - _D7["t_log"] >= LOG_S:
        _D7["t_log"] = now
        logger.info("dtail1 glue stats %s", dict(sorted(_D7["c"].items())))


# ----------------------------------------------------------------------------------------------- verify tail
def _make_verify_tail_around(original, self):
    tail = original(self)
    if tail is not None or not _on():
        return tail
    from sglang.srt.kernel_plugins.nvidia.dflash_binding import DFlashBinding

    from ...vtails.tail import BINDING_NAMES, VerifyTail

    binding = DFlashBinding(self, BINDING_NAMES | GLUE_NAMES)
    tail = VerifyTail(
        binding,
        name="dtail1",
        slot_on=_on,
        large=True,
        max_rows_large=_max_rows_l,
        gather_check=True,
        direct_shard=True,
    )
    tail.after_tail = _ap3_split_ar
    _st["workers"][id(self)] = (binding, tail)
    logger.info(
        "dtail1: the worker's verify tail is the vocab-parallel tail (large-M cap decided at prewarm)"
    )
    return tail


# ----------------------------------------------------------------------------------------------- draft projection
def _on_verify_hidden_around(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    bound = _st["workers"].get(id(self))
    if bound is None or not _on():
        return
    import torch

    binding, tail = bound
    tail.verify_graph = bool(kwargs["can_run_cuda_graph"])
    hidden = kwargs["hidden_states"]
    if hidden is None or torch.cuda.is_current_stream_capturing():
        return
    why = _auxpre_launch(self, binding, hidden, ap3=_ap3())
    if why is not None:
        _d7c("ap_" + why)


def _auxpre_launch(worker, binding, hidden, ap3):
    """Start the worker's context projection on a side stream right after the verify forward, so it overlaps the
    verify tail instead of following the accept on the main stream. Same call, same inputs (the verify graph's static
    hidden buffer): bitwise the same projection. Every condition here is rank-uniform (the AR inside must be issued
    on every rank or none). Returns None when launched, else the reason."""
    import torch
    from sglang.srt.speculative.spec_utils import draft_tp_context

    dm = binding.pull("draft_model")
    if dm.fc_tp_columns is None or not binding.pull("use_aux_graph"):
        return "not_tp_fc"
    x = hidden.reshape(-1, hidden.shape[-1])
    layout = binding.pull("draft_parallel_layout")
    dev = x.device
    cur = torch.cuda.current_stream(dev)
    side = _st.get("aux_side")
    if side is None:
        side = _st["aux_side"] = torch.cuda.Stream(device=dev)
    if ap3:
        green = _ap3_stream(dev)
        if green is None:
            _d7c("ap3_nogc")
        elif dm.quantizable:
            _d7c("ap3_fb_quantized")
        else:
            green.wait_stream(cur)
            with (
                torch.cuda.stream(green),
                torch.inference_mode(),
                draft_tp_context(layout),
            ):
                full = dm.scatter_fc_columns(x)
            done = torch.cuda.Event()
            done.record(green)
            x.record_stream(green)
            _st["ap3_pend"] = (
                dm,
                full,
                done,
                side,
                x.data_ptr(),
                tuple(x.shape),
                layout,
            )
            _d7c("ap3_launch")
            return None
    side.wait_stream(cur)
    with torch.cuda.stream(side), torch.inference_mode(), draft_tp_context(layout):
        pre = worker.project_context(x)
    ev = torch.cuda.Event()
    ev.record(side)
    pre.record_stream(cur)
    _st["auxpre"] = (x.data_ptr(), tuple(x.shape), pre, ev, False)
    return None


def _ap3_split_ar():
    """Issue the pending AP3 side AR + hidden_norm now: after the fused tail's exchange on the main stream, else at
    the context projection (a step the tail did not serve); rank-uniform. The side stream waits on the green fc and
    on everything enqueued on main so far."""
    pend = _st.pop("ap3_pend", None)
    if pend is None:
        return
    import torch
    from sglang.srt.speculative.spec_utils import draft_tp_context

    dm, full, done, side, xp, xs, layout = pend
    cur = torch.cuda.current_stream(full.device)
    side.wait_event(done)
    side.wait_stream(cur)
    with torch.cuda.stream(side), torch.inference_mode(), draft_tp_context(layout):
        pre = dm.finish_fc_columns(full)
    ev = torch.cuda.Event()
    ev.record(side)
    full.record_stream(side)
    pre.record_stream(cur)
    _st["auxpre"] = (xp, xs, pre, ev, True)
    _d7c("ap3_split")


def _project_context_around(original, self, target_hidden):
    if _st.get("auxpre") is None and _st.get("ap3_pend") is None:
        return original(self, target_hidden)
    _ap3_split_ar()
    ap = _st.get("auxpre")
    if target_hidden.data_ptr() != ap[0] or tuple(target_hidden.shape) != ap[1]:
        return original(self, target_hidden)
    import torch

    _st["auxpre"] = None
    _d7c("ap_used")
    _d7_log()
    pre, ev, split = ap[2], ap[3], ap[4]
    if split and _aux_consumes(_st["workers"][id(self)][0]):
        _st["pre_pend"] = (
            pre,
            ev,
        )  # replay_aux hands ev to the aux stream; the main stream does not wait
        return pre
    torch.cuda.current_stream(target_hidden.device).wait_event(ev)
    return pre


def _aux_consumes(binding) -> bool:
    """Whether the decode append replays the overlapped aux graph on the projection (its only reader): the aux graph
    runs (no sliding-window draft layers: those append eagerly) and replays on the aux stream."""
    return (
        binding.pull("use_aux_graph")
        and binding.pull("aux_overlap")
        and binding.pull("draft_model").get_attention_sliding_window_size() is None
    )


def _replay_aux_around(original, self, *, target_hidden, hidden_ready=None, **inputs):
    pend = _st.pop("pre_pend", None)
    if pend is None:
        return original(
            self, target_hidden=target_hidden, hidden_ready=hidden_ready, **inputs
        )
    import torch

    pre, ev = pend
    if hidden_ready is None and target_hidden is pre:
        if original(self, target_hidden=target_hidden, hidden_ready=ev, **inputs):
            _st["ao_ev"] = (
                ev  # the main stream waits on the projection before its next custom AR
            )
            _d7c("ap3_ao")
            return True
        _d7c("ap3_fb_replay")
    torch.cuda.current_stream(pre.device).wait_event(ev)
    return original(
        self, target_hidden=target_hidden, hidden_ready=hidden_ready, **inputs
    )


def _ao_wait():
    ev = _st.pop("ao_ev", None)
    if ev is None:
        return
    import torch

    torch.cuda.current_stream().wait_event(ev)
    _d7c("ao_wait")


def _embed_draft_block_around(original, self, *args, **kwargs):
    _ao_wait()
    return original(self, *args, **kwargs)


def _fbg_around(original, self, *args, **kwargs):
    try:
        return original(self, *args, **kwargs)
    finally:
        _drop_unconsumed()


def _drop_unconsumed():
    """Nothing consumed this round's side projection (rank-uniform): the main stream waits on it, so the next
    round's collectives and the next verify's writes to the hidden buffer follow it."""
    pend = _st.pop("ap3_pend", None)
    events = [pend[2]] if pend is not None else []
    ap = _st.pop("auxpre", None)
    if ap is not None:
        events.append(ap[3])
    pp = _st.pop("pre_pend", None)
    if pp is not None:
        events.append(pp[1])
    if not events:
        return
    import torch

    cur = torch.cuda.current_stream()
    for ev in events:
        cur.wait_event(ev)
    _d7c("ap_unused")


def _ap3_stream(dev):
    """The AP3 side stream: one green context of AP3_SMS SMs per process (None if unavailable; logged)."""
    s = _st.get("ap3_side")
    if s is None:
        try:
            import torch
            import torch.cuda.green_contexts as gcm

            torch.empty(
                1, device=dev
            )  # the driver context must exist before a green context is carved from it
            g = gcm.GreenContext.create(
                num_sms=AP3_SMS, device_id=dev.index if dev.index is not None else 0
            )
            s = g.Stream()
            _st["ap3_gc"] = g  # keep the context alive with its stream
            logger.info("dtail1: AP3 green context ready (%d SMs)", AP3_SMS)
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "dtail1: AP3 green context unavailable (%r): plain side stream", e
            )
            s = False
        _st["ap3_side"] = s
    return s or None


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    W2 = "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2."
    for name, hook in (
        ("make_verify_tail", _make_verify_tail_around),
        ("on_verify_hidden", _on_verify_hidden_around),
        ("project_context", _project_context_around),
        ("replay_aux", _replay_aux_around),
        ("embed_draft_block", _embed_draft_block_around),
        ("forward_batch_generation", _fbg_around),
    ):
        HookRegistry.register(W2 + name, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
