# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``input_norm`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hook registers at plugin
load and passes through unless ``gate.on`` says the slot runs.

Before the first Muse Spark decoder layer, SGLang applies the embedding RMSNorm (no weight), casts the result to the
fp32 residual stream, and applies the first layer's input RMSNorm to the stream (PyTorch's composite form, because the
stream is fp32 and the weight bf16): ten kernels per forward. This component runs them as three
(``csrc/input_norm.cuh``): one kernel for the embedding norm, the stream and the squares; PyTorch's own row mean of the
squares; one kernel for the rest of the input norm. Same operations, roundings and summation orders, bit-identical
outputs (tests/test_input_norm.py).

When the embeddings arrive already normalized (``input_embeds`` given, as the multimodal model wrapper passes them),
SGLang casts them to the fp32 stream and applies the first layer's input RMSNorm (eight kernels); this component then
runs one kernel for the stream and the squares (``stream_sq``), PyTorch's row mean and the same finishing kernel, and
hands the model the fp32 stream as ``input_embeds`` (so its cast is a no-op). Bit-identical as well.

Mechanism: an AROUND hook on ``MuseSpark1xModel.embed_and_first_norm`` (the model's step from the embeddings to the
first attention input) that, for decode and target-verify batches without sequence parallelism, runs the kernels and
returns ``(stream, attn_input)`` as the stock step does. Everything else is SGLang's forward. The kernels are built at
load (``build``); a call whose kernel was not built runs the stock step.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/muse_spark.py": (
        "MuseSpark1xModel",
        "embed_and_first_norm",
        "embed_norm",
        "layers",
        "input_layernorm",
        "hopper_kernels",
        "residual_dtype",
        "operator_dtype",
    ),
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "srt/layers/muse_spark/muse_spark_layers.py": (
        "MuseSpark1xRMSNorm",
        "effective_weight",
        "eps",
    ),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger(__name__)

NAME = "input_norm"
TARGET = "sglang.srt.models.muse_spark.MuseSpark1xModel.embed_and_first_norm"
_CUH = Path(__file__).resolve().parent / "csrc" / "input_norm.cuh"

# (hidden size, PDL) of the modules built at load
_loaded: set = set()


# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME)


@functools.lru_cache(maxsize=None)
def _use_pdl() -> bool:
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return bool(is_arch_support_pdl())


@functools.lru_cache(maxsize=None)
def module(hidden: int, pdl: bool):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(hidden, pdl)
    return load_jit(
        "muse_vr_input_norm",
        *args,
        cuda_files=[str(_CUH)],
        cuda_wrappers=[
            ("embed_stream", f"muse_vr::input_norm::InputNorm<{args}>::embed_stream"),
            ("stream_sq", f"muse_vr::input_norm::InputNorm<{args}>::stream_sq"),
            ("finish", f"muse_vr::input_norm::InputNorm<{args}>::finish"),
        ],
    )


def embed_stream(x, eps, pdl=None):
    """(stream fp32, squares fp32) for the embedding output ``x`` (bf16)."""
    x = x.contiguous()
    stream = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    sq = torch.empty_like(stream)
    module(x.shape[-1], _use_pdl() if pdl is None else pdl).embed_stream(
        x, stream, sq, float(eps)
    )
    return stream, sq


def stream_sq(x, pdl=None):
    """(stream fp32, squares fp32) for already normalized embeddings ``x`` (bf16)."""
    x = x.contiguous()
    stream = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    sq = torch.empty_like(stream)
    module(x.shape[-1], _use_pdl() if pdl is None else pdl).stream_sq(x, stream, sq)
    return stream, sq


def finish(stream, sq, weight, eps, pdl=None):
    mean = sq.mean(-1, keepdim=True)
    out = torch.empty(stream.shape, dtype=torch.bfloat16, device=stream.device)
    module(stream.shape[-1], _use_pdl() if pdl is None else pdl).finish(
        stream, mean, weight, out, float(eps)
    )
    return out


def _eligible(model, hidden_states, forward_batch, apply_embed_norm) -> str | None:
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm

    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return "not decode/verify"
    if model.hopper_kernels:
        # the Hopper path norms the first input in its own form (_pre_expert_rms_norm)
        return "hopper kernels"
    if not apply_embed_norm and (
        hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2
    ):
        return "input embeddings layout"
    if apply_embed_norm and model.embed_norm is None:
        return "no embedding norm"
    en, ln = model.embed_norm, model.layers[0].input_layernorm
    if type(ln) is not MuseSpark1xRMSNorm or (
        apply_embed_norm
        and (type(en) is not MuseSpark1xRMSNorm or en.weight is not None)
    ):
        return "module types"
    w = ln.effective_weight()
    if (
        w is None
        or w.dtype != torch.bfloat16
        or w.numel() % 512
        or model.residual_dtype != torch.float32
        or (model.operator_dtype != torch.bfloat16)
    ):
        return "dtypes"
    if (w.numel(), _use_pdl()) not in _loaded:
        return "kernel not built at load"
    return None


def embed_and_first_norm(
    original, model, hidden_states, forward_batch, apply_embed_norm, sp_active
):
    """``MuseSpark1xModel.embed_and_first_norm`` on the kernels, or the stock step when they do not serve the call."""
    reason = (
        "sequence parallel"
        if sp_active
        else _eligible(model, hidden_states, forward_batch, apply_embed_norm)
    )
    if reason is not None:
        bed.count(NAME, "stock:" + reason)
        return original(
            model,
            hidden_states,
            forward_batch,
            apply_embed_norm=apply_embed_norm,
            sp_active=sp_active,
        )
    if apply_embed_norm:
        stream, sq = embed_stream(hidden_states, model.embed_norm.eps)
        tag = "fused"
    else:
        # already normalized embeddings (the multimodal wrapper's input_embeds): the stream and the squares
        stream, sq = stream_sq(hidden_states)
        tag = "fused:input_embeds"
    ln = model.layers[0].input_layernorm
    attn_input = finish(stream, sq, ln.effective_weight(), ln.eps)
    bed.count(NAME, tag)
    return stream, attn_input


def build(model) -> None:
    """Build the kernels for the model's hidden size, at load (before the KV cache is sized and before any capture)."""
    from .attn_bindings import text_model

    w = text_model(model).layers[0].input_layernorm.effective_weight()
    if w is None or w.numel() % 512:
        return  # _eligible keeps every call on the stock step
    hidden = w.numel()
    module(hidden, _use_pdl())
    _loaded.add((hidden, _use_pdl()))


def register() -> bool:
    """The hook registers with ``--enable-nvidia-megakernel`` (``register_hooks``); returns False: nothing runs before
    the flag's build decides."""
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def hook(
        original, model, hidden_states, forward_batch, *, apply_embed_norm, sp_active
    ):
        if not _on():
            return original(
                model,
                hidden_states,
                forward_batch,
                apply_embed_norm=apply_embed_norm,
                sp_active=sp_active,
            )
        return embed_and_first_norm(
            original, model, hidden_states, forward_batch, apply_embed_norm, sp_active
        )

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
