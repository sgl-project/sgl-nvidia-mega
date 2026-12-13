# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Slot ``prefill_qkn`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): the prefill QK norm of
``MuseSpark1xAttention.gated_attention`` on the plugin's kernel. The hook registers at plugin load and passes through
unless ``gate.on`` says the slot runs.

In a plain EXTEND forward SGLang runs, per attention layer, the fused QK-norm Triton kernel without the KV store
(per-head RMS norm of q and k, RoPE in the layers that have it; bf16 q / k out); the TRT-LLM MHA backend then converts q
and stores K / V as usual. This component runs ``ops.prefill_qkn.qk_norm`` instead of that Triton launch: one warp per
token, the same arithmetic, the same bf16 outputs (bitwise: ``tests/test_prefill_qkn.py``), so everything after it
(the attention call with its KV store, the output norm and gate) is SGLang's code unchanged. It is safe inside the
prefill CUDA-graph capture (no host synchronization; it allocates its outputs as the stock call does), which is where
every prefill pass of the breakable prefill graphs runs it.

A call takes this path only when the stock call would run that Triton launch: plain EXTEND, the fused QK norm and
output gate configured, SGLang's Triton backend for the QK norm (no torch.compile, no fused-op override, eligible
inputs), not inside a torch.compile trace, a row count for which the Triton launch reduces 8 columns per thread (``ops.prefill_qkn.covers``), head_dim 64, int64 contiguous positions and an aligned QKV / RoPE table. Every
other call runs SGLang's method unchanged; step-asides are counted per reason and logged once per reason (WARNING).

Engagement needs the sha256 of the SGLang sources whose behaviour the hook mirrors to match the pinned revision, and
the Triton version whose code generation the arithmetic reproduces.
Counters: ``own:rope`` / ``own:norope`` (with ``capture`` / ``eager``) and ``stock:<reason>`` (with ``>=2^k`` progress keys).
"""

from __future__ import annotations

import logging

import torch

from . import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/fused_op.py": ("_oot_dispatch_key", "get_fused_op_backend"),
    "kernels/spec.py": ("KernelBackend",),
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType"),
}


logger = logging.getLogger("muse_vr_plugin")

NAME = "prefill_qkn"
TARGET = "sglang.srt.models.muse_spark.MuseSpark1xAttention.gated_attention"
PINS = {
    "sglang/srt/models/muse_spark.py": (
        "7e5018b3cb2ef41ee6cf09407e91e28dde069e5a33719ea58beb0d7137087355",
        "8bafbb8802fb0d9f81c190e87b9012fca546182be08bef6c8b3db814d27bfe19",
        "c0db42467a960c509b658c3c40570ee889f73d41b52cdbd80b9c291c1792a33f",
        # SGLang daba845f: MuseSpark1xAttention.forward unchanged (gated_attention from sgl_shims)
        "46b8e36a4df2a02d806c1b2a4de107aeb080d776c8cf3f967b708cb4db3db7fc",
        # SGLang 11249fb5 with MuseSpark1xAttention.gated_attention split out of the attention forward: the forwards add
        # the Hopper-only paths (rows / glue.*, all off on other GPUs)
        "ac0dba7800b1ca35081a28e46aa8d9b31ccf02ceb7add0dcc9b6135201b7d05b",
        # SGLang 51d9f3de: only post_load_weights changes (layer 0's input-norm weight kept in FP32 off Hopper)
        "fab40eb82f1722dd0dbf8c768a4a901f7fc17e6e880b5669ec0b659245d45541",
    ),
    "sglang/kernels/ops/muse_spark_v12/fused_qk_norm.py": (
        "99ed08f1f35bbd4174c4a40becfc7978b7a5ba0a055818e79470254e5c8a2b67",
        "af4a5bb8de205a99761e6959447748e2e00af0831e58e37fa0f862ce9e964a25",
        # SGLang daba845f: adds HND-page KV stores only; the norm-only launch is unchanged
        "27d90ad202b4247f3c60cb3ae1fc9dea8983cec645282e606f659303cbe8cabf",
    ),
    "sglang/srt/layers/radix_attention.py": (
        "df6e94b67b61feb4f8e3a7b1fdb0c0444cc56e4bf9d90a622e028bddff31619e",
        "56a6acb0aaeb78c7c9bb8d1d78e5a23ac51fa35436b993aeb5a630cc9f285ff0",
        # SGLang daba845f: extend kwargs still reach forward_extend unchanged (CP-only query trimming)
        "f68835660cdf5a7852fde037b706278619b05fcb2d738e5abf69f1f4b275d54b",
        # SGLang 51d9f3de: forward takes optional positions for RoPE (this model passes none); same diversion rule
        "ebb5a505ff3ac10433a360511c64bfaba2b8efb0dfdfa381bec4b71c96515ce5",
    ),
}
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
    import sglang.kernels.fused_op as fused_op
    from sglang.kernels.spec import KernelBackend

    from .ops import prefill_qkn as op

    if getattr(forward_batch.forward_mode, "name", "") != "EXTEND":
        return "not plain extend", None
    layer = attn.attn
    m = qkv.shape[0]
    if m == 0 or not op.covers(m, layer.tp_q_head_num, layer.tp_k_head_num):
        return "row count", None
    if layer.head_dim != op.HEAD_DIM:
        return "head dim", None
    if torch.compiler.is_compiling():
        return "torch.compile trace", None
    qkn = attn._fused_qk_norm
    if (
        qkn is None
        or not attn.use_o_gate
        or qkn.is_torch_compile
        or qkn._head_dim != op.HEAD_DIM
    ):
        return "model configuration", None
    if (
        fused_op.get_fused_op_backend() is not None
        or fused_op._oot_dispatch_key() is not None
    ):
        return "fused-op override", None
    if attn._fused_kv_store(forward_batch) is not None:
        return "fused kv store", None
    rope = attn.rotary_emb
    cos_sin = rope.cos_sin_cache if rope is not None else None
    cands = qkn._auto_backend_candidates()
    if not cands or cands[0] is not KernelBackend.TRITON:
        return "qk norm backend", None
    if not qkn.backend_eligible(
        KernelBackend.TRITON,
        qkv,
        positions if rope is not None else None,
        cos_sin,
        None,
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
    return None, cos_sin


def _prefill_path(attn, positions, qkv, forward_batch, cos_sin):
    """MuseSpark1xAttention.gated_attention (plain EXTEND, no fused KV store) with the QK norm on the plugin's kernel."""
    from .ops import prefill_qkn as op

    _, _, v, o_gate = qkv.split(
        [attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1
    )
    layer = attn.attn
    eps = float(attn._fused_qk_norm._eps)
    mode = ":capture" if torch.cuda.is_current_stream_capturing() else ":eager"
    q, k = op.qk_norm(
        qkv, positions, cos_sin, layer.tp_q_head_num, layer.tp_k_head_num, eps
    )
    _tally(("own:rope" if cos_sin is not None else "own:norope") + mode)
    output = attn.attn(q, k, v, forward_batch, save_kv_cache=True)
    return attn._fused_o_norm_gate(output, o_gate)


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
    return _prefill_path(attn, positions, qkv, forward_batch, cos_sin)


def register() -> bool:
    """The hook registers wherever the SGLang sources match the pins and the Triton arithmetic is known; returns False:
    nothing runs before the flag's build decides."""
    global HOOK_REFUSAL
    pins_ok = all(bed.pinned(rel, sha) for rel, sha in PINS.items())
    from .ops.swa_verify_attn import qk_arith

    triton_ok = qk_arith() is not None
    if not (pins_ok and triton_ok):
        HOOK_REFUSAL = (
            "the SGLang sources differ from the pinned revision"
            if not pins_ok
            else f"Triton {_triton_version()}: its QK-norm arithmetic is not validated"
        )
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, hook, HookType.AROUND)
    HOOK_REFUSAL = ""
    return False
