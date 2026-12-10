# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang (Apache-2.0, SGLang Team):
# python/sglang/srt/models/deepseek_v4.py (DeepseekV4ForCausalLM.forward, DeepseekV4Model.forward and its layer loop).
"""The executor: one covered decode step of the DeepSeek-V4.1 target.

``MegakernelDecode.plan`` decides from host state alone, identical on every rank,
whether a step is covered (a DSpark verify step of a built width).
``MegakernelDecode.forward`` takes and returns what ``DeepseekV4ForCausalLM.forward``
does.
It runs the step from the plugin's step functions over SGLang's loaded modules and
weights, never through a model-level or decoder-layer ``forward``:

1. SGLang's input preparation, the embedding and the Engram hashes, then the mHC
   broadcast (``boundary.start``);
2. per layer: Engram (``engram.apply``) and the draft's capture on the materialized
   streams, then
   ``a_in = boundary.pre(layer, "attn", st)``, ``part = attention.step(layer, a_in, st)``,
   ``m_in = boundary.post(layer, "attn", part, st)``, ``out = moe.step(layer, m_in, st)``,
   ``boundary.post(layer, "ffn", out, st)``;
3. ``boundary.final``, the head combine + norm and the logits (``logits``).

``SGLANG_NVIDIA_MEGAKERNEL_PARITY`` (test only) runs SGLang's own forward on the same
eager step first and logs the largest difference of the logits and auxiliary hidden states
("control": SGLang's forward twice, the run-to-run floor).
"""

from __future__ import annotations

import logging
import os

import torch

from sgl_nvidia_mega._sglang_spec import Step
from sgl_nvidia_mega.deepseek_v41 import attention, boundary, engram, logits, moe
from sgl_nvidia_mega.deepseek_v41.attention import attnE
from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS, bench, embedding, prologue
from sgl_nvidia_mega.deepseek_v41.runtime.state import StepState

logger = logging.getLogger(__name__)

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    # Step, and the BuiltMegakernel members SGLang reads
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py": (
        "Step",
        "mode",
        "rows",
        "widths",
        "draft_sampler",
        "summary",
        "plan",
        "forward",
        # slot attn_e's side rows and prefix conversion
        "SupportsKvSideRows",
        "kv_side_row_bytes",
        "kv_side_bytes_allocated",
        "SupportsPrefixReady",
        "prefix_ready",
    ),
    "srt/layers/layer_boundary/__init__.py": ("get_attn_tp_context",),
    "srt/layers/layer_boundary/adapters/attention.py": (
        "get_attn_tp_context",
        "maybe_input_scattered",
    ),
    "kernels/ops/layernorm/mhc.py": ("hc_broadcast",),
    # DeepseekV4ForCausalLM.forward, which the executor stands in for
    "srt/models/deepseek_v4.py": (
        "prepare_language_model_inputs",
        "capture_aux_hidden_states",
        "model",
        "forward(input_ids)",
        "forward(positions)",
        "forward(forward_batch)",
        "forward(input_embeds)",
        "forward(input_ids_global)",
        "hc_mult",
        "start_layer",
        "end_layer",
        "engram",
        "dspark_layers_to_capture",
        "layers",
        '"freqs_cis_c4"',
        '"freqs_cis_c128"',
    ),
    "srt/layers/logits_processor.py": ("next_token_logits", "hidden_states"),
    "srt/eplb/expert_distribution.py": (
        "get_global_expert_distribution_recorder",
        "with_current_layer",
    ),
}
# SGLang's KV side-row binding (slot attn_e): until SGLang main has it, the contract
# test skips these reads, naming it.
SGLANG_REQUIRES = {
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py:SupportsKvSideRows": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py:kv_side_row_bytes": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py:kv_side_bytes_allocated": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py:SupportsPrefixReady": "sglang#TBD-KvSide",
    "kernels/plugin_kernels/nvidia/spec.py|srt/megakernels/spec.py:prefix_ready": "sglang#TBD-KvSide",
}

# Composition parity (test only), see the module docstring
PARITY_MODE = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_PARITY", "0")
PARITY = PARITY_MODE in ("1", "control")
# slot aux_mean_stats: the DSpark capture means on the mHC stats stream (bitwise)
AUX_MEAN_STATS = "aux_mean_stats" in SLOTS

PACKAGES = {
    "boundary": boundary,
    "attention": attention,
    "moe": moe,
    "engram": engram,
    "logits": logits,
}


class MegakernelDecode:
    """One rank's covered steps: the model, each width's slots and each package's
    build result."""

    # the target offers no speculative entries or graph variants (BuiltMegakernel)
    draft_sampler = None
    draft_loop = None
    draft_extend = None
    begin_draft_round = None
    graph_variants = None
    speculative_runtime_hooks = None
    supports_dspark_projection = True
    dspark_before_logits = None

    def __init__(
        self,
        lm,
        slots: dict,
        bound: dict,
        widths: tuple[int, ...],
        summary: str = "",
        binding=None,
    ):
        self.lm, self.slots, self.bound = lm, slots, bound
        # SGLang's MegakernelBinding (BuildContext.binding)
        self.binding = binding
        self.widths = tuple(sorted(widths))
        self._summary = summary

    def summary(self) -> str:
        """What was built, for SGLang's startup line."""
        return self._summary

    def plan(
        self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None
    ) -> Step | None:
        """The step if this forward is covered, else None (SGLang's forward runs)."""
        from sgl_nvidia_mega.deepseek_v41.spec import serves_this_step

        mode = forward_batch.forward_mode
        rows = int(input_ids.shape[0])
        if pp_proxy_tensors is not None or not mode.is_target_verify():
            return None
        if not serves_this_step():
            return None
        return Step(mode="target_verify", rows=rows) if rows in self.widths else None

    def forward(
        self,
        step: Step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        """The covered step (``original``: the model's own forward, bound, for the
        parity check)."""
        if PARITY and not torch.cuda.is_current_stream_capturing():
            return self._with_parity(
                step, original, input_ids, positions, forward_batch, input_embeds
            )
        return self._forward(step, input_ids, positions, forward_batch, input_embeds)

    def _forward(self, step, input_ids, positions, forward_batch, input_embeds):
        """``DeepseekV4ForCausalLM.forward`` for a covered step."""
        from sglang.srt.layers.layer_boundary import get_attn_tp_context

        lm = self.lm
        input_ids, input_embeds = lm.prepare_language_model_inputs(
            input_ids, forward_batch, input_embeds
        )
        st = StepState(
            lm=lm,
            forward_batch=forward_batch,
            positions=positions,
            input_ids=input_ids,
            input_ids_global=getattr(forward_batch, "input_ids_global", input_ids),
            slots=self.slots[step.rows],
            bound=self.bound,
            view=step.view,
            binding=self.binding,
        )
        # benchmark only (runtime/bench.py): the step's stamps, when requested
        with bench.forward("verify", positions):
            with get_attn_tp_context().maybe_input_scattered(forward_batch):
                hidden, pre_hc_head = self._model_forward(st, input_embeds)
            aux = st.aux if lm.capture_aux_hidden_states else None
            if self.dspark_before_logits is not None:
                self.dspark_before_logits(
                    None, (input_ids, hidden, None, forward_batch, aux), {}
                )
            return logits.logits(st, hidden, pre_hc_head, aux)

    def _model_forward(self, st, input_embeds):
        """``DeepseekV4Model.forward``: the embedding, the layers, the head."""
        from sglang.kernels.ops.layernorm.mhc import hc_broadcast

        m = st.model
        try:
            if st.slots.prologue_fork:
                # the hashes (and the Engram prefetch) read only the step's inputs
                engram.fork(st)
            attention.head(st)
            if st.slots.prologue_fork:
                x = prologue.streams(st, input_embeds)
            else:
                x = embedding.embed(st) if input_embeds is None else input_embeds
                x = hc_broadcast(x, m.hc_mult)
            st.aux = [] if m.dspark_layers_to_capture is not None else None
            # the compressor caches each step's rotary tables on the batch
            for attr in ("freqs_cis_c4", "freqs_cis_c128"):
                if hasattr(st.fb, attr):
                    delattr(st.fb, attr)
            residual, pre = self._layers(st, x)
            collapsed = boundary.final_collapse(st)
            final_normed = boundary.final_normed(st)
        finally:
            engram.finish(st)
            boundary.clear(st)
        if collapsed is not None:
            return boundary.head(st, residual, collapsed, normed=final_normed)
        return logits.head(st, residual, pre)

    def _layers(self, st, x):
        """``DeepseekV4Model._forward_layers_hc_pre_from_prev`` for a covered step."""
        from sglang.srt.eplb.expert_distribution import (
            get_global_expert_distribution_recorder,
        )

        m = st.model
        capture = m.dspark_layers_to_capture if st.aux is not None else ()
        engram.hashes(st)
        boundary.start(st, x)
        recorder = get_global_expert_distribution_recorder()
        for i in range(m.start_layer, m.end_layer):
            layer = m.layers[i]
            st.layer_id = i
            engram.before_layer(i, st, layer)
            if layer.engram is not None or i in capture:
                boundary.materialize(layer, st)
            if layer.engram is not None:
                engram.apply(layer, st)
            # the draft head reads the attention input of its target layers: with slot
            # aux_mean_stats its mean runs on the mHC stats stream (joined in final)
            aux = st.aux if i in capture and AUX_MEAN_STATS else None
            if i in capture and aux is None:
                st.aux.append(st.state.residual.mean(dim=1))
            with recorder.with_current_layer(i), st.exit:
                a_in = boundary.pre(layer, "attn", st, aux)
                part = attention.step(layer, a_in, st)
                m_in = boundary.post(layer, "attn", part, st)
                engram.before_moe(i, st, layer)
                out = moe.step(layer, m_in, st)
                boundary.post(layer, "ffn", out, st)
        engram.finish(st)
        return boundary.final(st)

    def _with_parity(
        self, step, original, input_ids, positions, forward_batch, input_embeds
    ):
        """SGLang's forward, then the executor's, on the same step; logs the largest
        difference of the logits and the auxiliary hidden states."""
        want = original(input_ids, positions, forward_batch, input_embeds)
        want = (_clone(want.next_token_logits), _clone(want.hidden_states))
        if PARITY_MODE == "control":
            got = original(input_ids, positions, forward_batch, input_embeds)
        else:
            got = self._forward(step, input_ids, positions, forward_batch, input_embeds)
        diffs = [
            _max_abs(a, b)
            for a, b in zip(want, (got.next_token_logits, got.hidden_states))
        ]
        logger.info(
            "NVIDIA megakernel parity%s %s rows=%d logits_max_abs=%s hidden_max_abs=%s",
            " control" if PARITY_MODE == "control" else "",
            step.mode,
            step.rows,
            *diffs,
        )
        return got


class MegakernelDecodeAttnE(MegakernelDecode):
    """The build where slot attn_e builds: it keeps attnE's shadow beside SGLang's KV
    pool (SGLang's SupportsKvSideRows: ``kv_side_row_bytes`` before the pools are
    sized, ``kv_side_bytes_allocated`` after the spec's prepare) and converts the rows
    written outside it (SupportsPrefixReady: ``prefix_ready``).

    A decode or verify step it does not run still writes V4 rows the shadow copies. An
    eager one (a fallback) it plans as well, runs SGLang's own forward and then converts
    the step's rows (``attnE.after_sglang_step``). A graph SGLang captures with its own
    forward (a width it does not cover) stays SGLang's, so SGLang counts it as its own,
    and turns attnE off for the server (``attnE.stop``). The steps it covers plan and run
    as ``MegakernelDecode``'s."""

    def plan(
        self, input_ids, forward_batch, input_embeds=None, pp_proxy_tensors=None
    ) -> Step | None:
        from sgl_nvidia_mega.deepseek_v41.spec import capturing_decode_graphs

        step = super().plan(input_ids, forward_batch, input_embeds, pp_proxy_tensors)
        mode = forward_batch.forward_mode
        if step is not None or pp_proxy_tensors is not None or not attnE.watches(mode):
            return step
        rows = int(input_ids.shape[0])
        if capturing_decode_graphs():
            attnE.stop(int(forward_batch.batch_size), rows)
            return None
        kind = "target_verify" if mode.is_target_verify() else "decode"
        return Step(mode=kind, rows=rows)

    def forward(
        self,
        step: Step,
        original,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        if (
            MegakernelDecode.plan(
                self, input_ids, forward_batch, input_embeds, pp_proxy_tensors
            )
            is not None
        ):
            return super().forward(
                step,
                original,
                input_ids,
                positions,
                forward_batch,
                input_embeds,
                pp_proxy_tensors,
            )
        out = original(input_ids, positions, forward_batch, input_embeds)
        attnE.after_sglang_step(step.rows, forward_batch, step.view)
        return out

    def kv_side_row_bytes(self, query) -> tuple[int, int]:
        return attnE.side_row_bytes(query)

    @property
    def kv_side_bytes_allocated(self) -> int:
        return attnE.allocated_bytes()

    def prepare_side_rows(self, view) -> None:
        """The spec's prepare (spec._prepare)."""
        attnE.prepare(self.lm, view)

    def prefix_ready(self, request_rows, kv_lens, req_to_token) -> None:
        attnE.prefix_ready(request_rows, kv_lens, req_to_token)


def _clone(t):
    return None if t is None else t.clone()


def _max_abs(a, b):
    """max |a - b|, that over max |a|, and the fraction of elements that differ."""
    if a is None or b is None:
        return "n/a" if a is None and b is None else "missing"
    if a.shape != b.shape:
        return f"shape {tuple(a.shape)} vs {tuple(b.shape)}"
    d = (a.float() - b.float()).abs()
    peak = a.float().abs().max().clamp_min(1e-30)
    return (
        f"{d.max().item():.3g} (rel {(d.max() / peak).item():.2e}, "
        f"{(d > 0).float().mean().item():.2%} differ)"
    )
