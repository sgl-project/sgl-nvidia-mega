# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mintail4: the target's plain LM head GEMM on small-M split-K kernels for the TEP16 B1 DFlash step. Acts only inside
the low-M CUDA graph scope (``unquant.in_low_m_graph_scope``), on M <= MAX_M rows, so eager / prefill / extend paths
are untouched.

AROUND LogitsProcessor.lm_head_matmul (SGLang's plain-weight LM head; Muse Spark's head calls it too), with a BF16
weight:
  - out_dtype float32 (Muse Spark's FP32 logits): the sm100 cluster split-K BF16 GEMM compiled with an FP32 C
    (mt4lib.sk32), tactic SK32_TACTICS[8] for M <= 8 else SK32_TACTICS[16]; same FP32 output dtype.
  - out_dtype None (BF16 logits): unquant.bf16_low_m_autotune, the kernel the DFlash draft candidate head already
    runs on the same shard (it profiles the shape under FlashInfer autotune and returns None outside the scope).
Declared numerics: both keep BF16 in / FP32 accumulate and change only the accumulation order.
Handed back to the stock GEMM (counted): sk32 not compiled yet when a capture reaches it (the JIT never runs inside
a capture), a kernel error, a non-contiguous operand.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/logits_processor.py": (
        "lm_head_matmul(hidden_states)",
        "lm_head_matmul(weight)",
        "lm_head_matmul(out_dtype)",
        "lm_head_matmul(out)",
    ),
    "srt/layers/quantization/unquant.py": (
        "bf16_low_m_autotune",
        "in_low_m_graph_scope",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": ("get_parallel",),
}


logger = logging.getLogger("mintail4")

MAX_M = 16
# sk32 SplitKTactic fields per M bucket (M <= 8, M <= 16): cluster split-K 4, more accurate than stock vs FP64.
SK32_TACTICS = {8: "128,8,4,6", 16: "64,16,4,6"}
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"

_st = {"compiled": set(), "bad": set(), "logged": set(), "fb": {}}


def _on() -> bool:
    """Slot ``mintail4`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hook registers on GB300
    and passes through when it does not run."""
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("mintail4")


def _log_once(key, msg, *a):
    from sglang.srt.runtime_context import get_parallel

    if key not in _st["logged"] and get_parallel().tp_group.rank_in_group == 0:
        _st["logged"].add(key)
        logger.info(msg, *a)


def _fb(why):
    _st["fb"][why] = _st["fb"].get(why, 0) + 1
    _log_once(("fb", why), "mintail4: lm head handed back to the stock GEMM (%s)", why)


def _small(h, w) -> bool:
    import torch

    return (
        h.dim() == 2
        and 0 < h.shape[0] <= MAX_M
        and h.is_cuda
        and w.dim() == 2
        and w.dtype == torch.bfloat16
        and w.is_contiguous()
        and h.shape[1] == w.shape[1]
    )


def _lmh_around(original, self, **kw):
    import torch

    h, w, out_dtype = kw["hidden_states"], kw["weight"], kw.get("out_dtype")
    if not _on() or out_dtype not in (None, torch.float32) or not _small(h, w):
        return original(self, **kw)
    lhs = h.to(w.dtype)  # the stock GEMM's lhs
    if not lhs.is_contiguous():
        _fb("layout")
        return original(self, **kw)
    if out_dtype is torch.float32:
        return _lmh32(original, self, kw, lhs, w)
    import sglang.srt.layers.quantization.unquant as U

    m, n = lhs.shape[0], w.shape[0]
    out = kw.get("out")
    usable = (
        out is not None
        and out.dtype == w.dtype
        and out.is_contiguous()
        and tuple(out.shape) == (m, n)
    )
    r = U.bf16_low_m_autotune(lhs, w, None, out=out if usable else None)
    if r is None:
        return original(self, **kw)
    _log_once(
        ("d4", m, n), "mintail4: lm head m=%d n=%d k=%d -> cute-dsl", m, n, w.shape[1]
    )
    return r


def _sk32_tac(m):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.mintail4.mt4lib import sk32

    return sk32.tactic(SK32_TACTICS[8] if m <= 8 else SK32_TACTICS[16])


def _lmh32(original, self, kw, lhs, w):
    """FP32 logits: the sm100 cluster split-K BF16 GEMM compiled with an FP32 C (mt4lib.sk32), same FP32 output dtype
    as the stock torch.mm(lhs, W.T, out_dtype=fp32). Eager calls compile it once and serve stock."""
    import sglang.srt.layers.quantization.unquant as U
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.mintail4.mt4lib import sk32

    m, n, k = lhs.shape[0], w.shape[0], w.shape[1]
    key = (m, n, k)
    capturing = torch.cuda.is_current_stream_capturing()
    if key not in _st["compiled"] and key not in _st["bad"] and not capturing:
        # eager (graph warmup, inside or outside the scope): JIT sk32 once; never inside a stream capture
        try:
            scratch = torch.empty((m, n), dtype=torch.float32, device=lhs.device)
            sk32.run(lhs, w.T, scratch, True, _sk32_tac(m))
            torch.cuda.synchronize()
            _st["compiled"].add(key)
        except Exception as e:  # noqa: BLE001
            _st["bad"].add(key)
            _fb("sk32_error")
            logger.warning(
                "mintail4: sk32 failed m=%d n=%d k=%d: %r; stock", m, n, k, e
            )
    if not U.in_low_m_graph_scope(lhs):
        return original(self, **kw)
    if key not in _st["compiled"]:
        _fb("sk32_uncompiled_in_capture")
        return original(self, **kw)
    out = kw.get("out")
    if (
        out is None
        or out.dtype != torch.float32
        or not out.is_contiguous()
        or tuple(out.shape) != (m, n)
    ):
        out = torch.empty((m, n), dtype=torch.float32, device=lhs.device)
    sk32.run(lhs, w.T, out, True, _sk32_tac(m), validate=False)
    _log_once(
        ("d4f", m, n),
        "mintail4: lm head m=%d n=%d k=%d -> sk32 fp32-out tactic %s",
        m,
        n,
        k,
        _sk32_tac(m),
    )
    return out


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor.lm_head_matmul",
        _lmh_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
