# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``prefill_qkn`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): the prefill QK norm of
``MuseSpark1xAttention.qk_norm_store`` on the plugin's kernel. The hook registers with ``--enable-nvidia-megakernel``
(``register_hooks``) and passes through unless ``gate.on`` says the slot runs.

In a plain EXTEND forward SGLang runs, per attention layer, the fused QK-norm Triton kernel without the KV store
(per-head RMS norm of q and k, RoPE in the layers that have it; bf16 q / k out); the TRT-LLM MHA backend then converts q
and stores K / V as usual. This component runs ``ops.prefill_qkn.qk_norm`` instead of that Triton launch: one warp per
token, the same arithmetic, the same bf16 outputs (bitwise: ``tests/test_prefill_qkn.py``), and returns what
``qk_norm_store`` returns (``kv_stored`` False), so everything after it (the attention call with its KV store, the
output norm and gate) is SGLang's code unchanged. It is safe inside the prefill CUDA-graph capture (no host
synchronization; it allocates its outputs as the stock call does), which is where every prefill pass of the breakable
prefill graphs runs it.

A call takes this path only when the stock call would run that Triton launch: plain EXTEND, the fused QK norm and
output gate configured, no fused KV store, the QK-norm module dispatching this call to its Triton backend
(``attn_bindings.qk_norm_backend``), not inside a torch.compile trace, a row count for which the Triton launch reduces 8
columns per thread (``ops.prefill_qkn.covers``), head_dim 64, int64 contiguous positions and an aligned QKV / RoPE
table, the module built at load (``build``). Every other call runs SGLang's method unchanged; step-asides are counted
per reason and logged once per reason (WARNING).

Engagement needs the Triton version whose code generation the arithmetic reproduces (``ops.swa_verify_attn.QK_ARITH``).
Counters: ``own:rope`` / ``own:norope`` (with ``capture`` / ``eager``) and ``stock:<reason>`` (with ``>=2^k`` progress keys).
"""

from __future__ import annotations

import logging

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/muse_spark.py": (
        "MuseSpark1xAttention",
        "qk_norm_store",
        "fused_kv_store",
        "use_qk_norm",
        "use_o_gate",
        "head_dim",
        "norm_eps",
        "q_size",
        "kv_size",
        "rotary_emb",
    ),
    "kernels/spec.py": ("KernelBackend",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger("muse_vr_plugin")

NAME = "prefill_qkn"
TARGET = "sglang.srt.models.muse_spark.MuseSpark1xAttention.qk_norm_store"
# The arithmetic reproduces the fused QK-norm Triton kernel as each validated Triton release compiles it
# (ops/swa_verify_attn.py, QK_ARITH / qk_arith); other releases keep the stock call.

_logged: set = set()


# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(NAME)


def _tally(key: str) -> None:
    """Count ``key``; at each power-of-two tally (>= 2) also leave a ``<key>>=<n>`` key (the engagement record is written
    on new keys only, so these keys show each counter's order of magnitude at the end of a run)."""
    bed.count(NAME, key)
    n = bed.counts().get(NAME, {}).get(key, 0)
    if n >= 2 and n & (n - 1) == 0:
        bed.count(NAME, f"{key}>={n}")


def _stock(original, args, kwargs, reason: str):
    _tally(f"stock:{reason}")
    if reason not in _logged:
        _logged.add(reason)
        logger.warning("muse_vr_plugin: %s steps aside (%s); stock path", NAME, reason)
    return original(*args, **kwargs)


def _triton_version() -> str | None:
    try:
        import triton

        return str(triton.__version__)
    except Exception:  # noqa: BLE001
        return None


def _reason(attn, positions, qkv, forward_batch):
    """Reason the call must run stock, or None (then also returns the RoPE table or None)."""
    from sglang.kernels.spec import KernelBackend

    from . import attn_bindings
    from .ops import prefill_qkn as op

    if forward_batch.forward_mode.name != "EXTEND":
        return "not plain extend", None
    layer = attn.attn
    m = qkv.shape[0]
    if m == 0 or not op.covers(m, layer.tp_q_head_num, layer.tp_k_head_num):
        return "row count", None
    if layer.head_dim != op.HEAD_DIM:
        return "head dim", None
    if torch.compiler.is_compiling():
        return "torch.compile trace", None
    if not attn.use_qk_norm or not attn.use_o_gate or attn.head_dim != op.HEAD_DIM:
        return "model configuration", None
    if attn.fused_kv_store(forward_batch) is not None:
        return "fused kv store", None
    rope = attn.rotary_emb
    cos_sin = rope.cos_sin_cache if rope is not None else None
    if (
        attn_bindings.qk_norm_backend(
            attn, qkv, positions if rope is not None else None, cos_sin, None
        )
        is not KernelBackend.TRITON
    ):
        return "qk norm backend", None
    if not (
        qkv.dtype == torch.bfloat16
        and qkv.stride(1) == 1
        and qkv.stride(0) % 8 == 0
        and qkv.data_ptr() % 16 == 0
    ):
        return "qkv layout", None
    if rope is not None and not (
        positions.dtype == torch.int64
        and positions.is_contiguous()
        and cos_sin.dtype == torch.float32
        and cos_sin.is_contiguous()
        and cos_sin.shape[-1] == op.HEAD_DIM
        and cos_sin.data_ptr() % 16 == 0
    ):
        return "rope layout", None
    if not op.is_built(rope is not None):
        return "kernel not built at load", None
    return None, cos_sin


def _prefill_qk_norm(attn, positions, qkv, cos_sin):
    """``MuseSpark1xAttention.qk_norm_store`` (plain EXTEND, no fused KV store) with the QK norm on the plugin's
    kernel."""
    from .ops import prefill_qkn as op

    _, _, v, o_gate = qkv.split(
        [attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1
    )
    layer = attn.attn
    mode = ":capture" if torch.cuda.is_current_stream_capturing() else ":eager"
    q, k = op.qk_norm(
        qkv,
        positions,
        cos_sin,
        layer.tp_q_head_num,
        layer.tp_k_head_num,
        float(attn.norm_eps),
    )
    _tally(("own:rope" if cos_sin is not None else "own:norope") + mode)
    return q, k, v, o_gate, False


def hook(original, *args, **kwargs):
    if len(args) != 4 or kwargs or not _on():
        return original(*args, **kwargs)
    attn, positions, qkv, forward_batch = args
    try:
        reason, cos_sin = _reason(attn, positions, qkv, forward_batch)
    except Exception as e:  # noqa: BLE001 - leave the server on the stock path for this call
        reason, cos_sin = f"error {type(e).__name__}", None
    if reason is not None:
        return _stock(original, args, kwargs, reason)
    return _prefill_qk_norm(attn, positions, qkv, cos_sin)


def build(model) -> None:
    """Build the kernel's modules (with and without RoPE) at load, before any prefill graph capture."""
    from .ops import prefill_qkn as op

    op.build()


def register() -> bool:
    """The hook registers wherever the Triton arithmetic is known; returns False: nothing runs before the flag's build
    decides."""
    global HOOK_REFUSAL
    from .ops.swa_verify_attn import qk_arith

    if qk_arith() is None:
        HOOK_REFUSAL = (
            f"Triton {_triton_version()}: its QK-norm arithmetic is not validated"
        )
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
