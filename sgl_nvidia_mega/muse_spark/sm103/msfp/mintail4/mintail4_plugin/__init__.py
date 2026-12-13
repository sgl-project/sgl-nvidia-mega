# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mintail4: target LM head on the small-M split-K GEMM for the TEP16 B1 DFlash step. Acts only while a CUDA graph is
being captured (or warmed up inside the capture scope), on M <= MAX_M rows, so eager / prefill / extend paths are
untouched.

AROUND LogitsProcessor._compute_lm_head (and MuseSpark1xLogitsProcessor's override): the stock plain-weight path is
torch.mm (cuBLAS). Under capture with M <= MAX_M, a BF16 weight, BF16 hidden states and no bias / LoRA / quant head /
fp32 head flags:
  - FP32 logits (Muse Spark: torch.mm(h.bf16, W.T, out_dtype=fp32)): the sm100 cluster split-K BF16 GEMM compiled with
    an FP32 C (mt4lib.sk32), tactic SK32_TACTICS[8] for M <= 8 else SK32_TACTICS[16]; same FP32 output dtype.
  - BF16 logits: unquant._bf16_low_m_autotune(h, W, None, out), the kernel the DFlash draft candidate head already runs
    on the same shard.
Both keep BF16 in / FP32 accumulate and change only the accumulation order. In autotune (tuning) mode the BF16 path
lets that function profile the shape, then returns the stock result.

Logs: "mintail4 plugin v0.3: hooks registered (...)" at load; once per key and rank at capture "mintail4 d4f: lm head
m=.. n=.. k=.. -> sk32 fp32-out tactic .." (or "mintail4 d4: lm head ... -> cute-dsl"); once per (m, eligible,
capturing) "mintail4 d4 dbg: ..." with the eligibility inputs; every LOG_PERIOD_S seconds TP0 logs "mintail4 stats
d4_calls=.. fallbacks=..".
Fallbacks (counted, stock path): not compiled yet while stream-capturing (the JIT never runs inside a capture), a
kernel error, non-contiguous / non-BF16 operands, bias.
"""

from __future__ import annotations

import logging
import time

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/logits_processor.py": ("should_apply_lm_head_quant_method",),
    "srt/layers/quantization/unquant.py": (
        "_bf16_low_m_autotune",
        "_flashinfer_autotuner",
        "_mm_bf16",
        "get_is_capture_mode",
        "is_in_prefill_graph_scope",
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
LOG_PERIOD_S = 60.0
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    """Slot ``mintail4`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``). The hooks register on GB300
    and pass through when it does not run."""
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("mintail4")


_st = {
    "compiled": set(),
    "bad": set(),
    "logged": set(),
    "n_d4": 0,
    "fb": {},
    "t_log": 0.0,
}


def _rank():
    try:
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().tp_group.rank_in_group
    except Exception:
        return 0


def _log_once(key, msg, *a):
    if key not in _st["logged"]:
        _st["logged"].add(key)
        logger.warning(msg, *a)


def _fb(why):
    _st["fb"][why] = _st["fb"].get(why, 0) + 1


def _capturing():
    import torch

    return torch.cuda.is_current_stream_capturing()


def _in_capture_scope(x):
    import sglang.srt.layers.quantization.unquant as U
    import torch

    return (
        torch.compiler.is_compiling()
        or U.get_is_capture_mode()
        or U.is_in_prefill_graph_scope()
        or (x.is_cuda and torch.cuda.is_current_stream_capturing())
    )


def _maybe_log():
    now = time.time()
    if now - _st["t_log"] < LOG_PERIOD_S:
        return
    _st["t_log"] = now
    if _rank() != 0:
        return
    logger.warning(
        "mintail4 stats d4_calls=%d fallbacks=%s",
        _st["n_d4"],
        dict(sorted(_st["fb"].items())),
    )


# ------------------------------------------------------------------------------------------------ LM head
def _lmh_around(
    original, self, hidden_states, lm_head, embedding_bias=None, *args, **kwargs
):
    if args or set(kwargs) - {"out"} or not _on():
        return original(self, hidden_states, lm_head, embedding_bias, *args, **kwargs)
    import sglang.srt.layers.logits_processor as LP
    import sglang.srt.layers.quantization.unquant as U
    import torch

    out = kwargs.get("out")
    h = hidden_states
    w = getattr(lm_head, "weight", None)
    if (
        w is not None
        and w.dtype == torch.bfloat16
        and h.dtype in (torch.float32, torch.float16)
        and h.dim() == 2
        and 0 < h.shape[0] <= MAX_M
    ):
        h = h.to(
            torch.bfloat16
        )  # = the stock path's lhs = hidden_states.to(lm_head.weight.dtype)
    ok = (
        embedding_bias is None
        and w is not None
        and h.is_cuda
        and h.dim() == 2
        and 0 < h.shape[0] <= MAX_M
        and h.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and w.dim() == 2
        and h.shape[1] == w.shape[1]
        and h.is_contiguous()
        and w.is_contiguous()
        and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora"))
        and not LP.should_apply_lm_head_quant_method(
            lm_head, getattr(lm_head, "quant_method", None)
        )
        and not getattr(self, "use_fp32_lm_head", False)
        and not getattr(self, "use_fp32_lm_head_output", False)
        and getattr(self, "rl_on_policy_target", None) is None
        # MuseSpark1xLogitsProcessor may fold logit_scale into its GEMM (lm_scale as the addmm alpha, and
        # logit_scale set to None) when SGLANG_MUSE_SPARK_HOPPER_KERNELS runs on Hopper; this head computes no
        # scale, so keep the stock path there (None on Blackwell).
        and getattr(self, "lm_scale", None) is None
    )
    if h.dim() == 2 and h.shape[0] <= 64:
        _log_once(
            ("d4dbg", h.shape[0], bool(ok), _capturing()),
            "mintail4 d4 dbg: m=%d ok=%s capturing=%s scope=%s h=%s/%s "
            "w=%s/%s bias=%s lora=%s quant=%s fp32=%s/%s rl=%s mm=%s out=%s (tp rank %d)",
            h.shape[0],
            ok,
            _capturing(),
            _in_capture_scope(h) if h.is_cuda else None,
            hidden_states.dtype,
            h.is_contiguous(),
            None if w is None else (w.dtype, tuple(w.shape)),
            None if w is None else w.is_contiguous(),
            embedding_bias is not None,
            hasattr(lm_head, "set_lora"),
            type(getattr(lm_head, "quant_method", None)).__name__,
            getattr(self, "use_fp32_lm_head", None),
            getattr(self, "use_fp32_lm_head_output", None),
            getattr(self, "rl_on_policy_target", None),
            U._mm_bf16 is not None,
            None if out is None else (out.dtype, tuple(out.shape)),
            _rank(),
        )
    if ok and getattr(self, "use_fp32_output", False):
        return _lmh32(
            original, self, hidden_states, lm_head, embedding_bias, h, w, kwargs
        )
    if not ok or U._mm_bf16 is None:
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    m, n, k = h.shape[0], w.shape[0], w.shape[1]
    tuning = (
        U._flashinfer_autotuner is not None and U._flashinfer_autotuner.is_tuning_mode
    )
    if not _in_capture_scope(h):
        if tuning:  # let the autotuner profile this shape (returns None outside capture), then stock
            U._bf16_low_m_autotune(h, w, None)
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    o = (
        out
        if (
            out is not None
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and tuple(out.shape) == (m, n)
        )
        else None
    )
    r = U._bf16_low_m_autotune(h, w, None, out=o)
    if r is None:
        _fb("d4_not_taken")
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    _st["n_d4"] += 1
    if _capturing():
        _log_once(
            ("d4", m, n, k),
            "mintail4 d4: lm head m=%d n=%d k=%d -> cute-dsl (tp rank %d)",
            m,
            n,
            k,
            _rank(),
        )
    return r


def _sk32_tac(m):
    from sgl_nvidia_mega.muse_spark.sm103.msfp.mintail4.mt4lib import sk32

    return sk32.tactic(SK32_TACTICS[8] if m <= 8 else SK32_TACTICS[16])


def _lmh32(original, self, hidden_states, lm_head, embedding_bias, h, w, kwargs):
    """FP32 logits: the sm100 cluster split-K BF16 GEMM compiled with an FP32 C (mt4lib.sk32), same FP32 output dtype
    as the stock torch.mm(h.bf16, W.T, out_dtype=fp32). Eager calls compile it once and serve stock."""
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.mintail4.mt4lib import sk32

    out = kwargs.get("out")
    m, n, k = h.shape[0], w.shape[0], w.shape[1]
    key = ("d4f", m, n, k)
    if key not in _st["compiled"] and key not in _st["bad"] and not _capturing():
        # eager (warmup, inside or outside the capture scope): JIT sk32 once; never inside a stream capture
        try:
            scratch = torch.empty((m, n), dtype=torch.float32, device=h.device)
            sk32.run(h, w.T, scratch, True, _sk32_tac(m))
            torch.cuda.synchronize()
            _st["compiled"].add(key)
        except Exception as e:  # noqa: BLE001
            _st["bad"].add(key)
            _fb("d4f_error")
            _log_once(
                ("d4ferr", key),
                "mintail4 d4f: sk32 failed m=%d n=%d k=%d: %r; stock",
                m,
                n,
                k,
                e,
            )
    if not _in_capture_scope(h):
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    if key not in _st["compiled"]:
        _fb("d4f_uncompiled_in_capture")
        return original(self, hidden_states, lm_head, embedding_bias, **kwargs)
    o = (
        out
        if (
            out is not None
            and out.dtype == torch.float32
            and out.is_contiguous()
            and tuple(out.shape) == (m, n)
        )
        else None
    )
    if o is None:
        o = torch.empty((m, n), dtype=torch.float32, device=h.device)
    sk32.run(h, w.T, o, True, _sk32_tac(m), validate=False)
    _st["n_d4"] += 1
    if _capturing():
        _log_once(
            ("d4f", m, n, k),
            "mintail4 d4f: lm head m=%d n=%d k=%d -> sk32 fp32-out tactic %s (tp rank %d)",
            m,
            n,
            k,
            _sk32_tac(m),
            _rank(),
        )
    if embedding_bias is not None:
        return o + embedding_bias
    return o


def _fbg_around(original, *args, **kwargs):
    res = original(*args, **kwargs)
    if not _on():
        return res
    try:
        _maybe_log()
    except Exception as e:  # noqa: BLE001
        _log_once("logerr", "mintail4: stats log failed: %r", e)
    return res


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # Muse Spark overrides _compute_lm_head (MuseSpark1xLogitsProcessor: torch.mm(h.bf16, W.T, out_dtype=fp32)),
    # so the base-class hook never fires for this model; hook both.
    for tgt in (
        "sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head",
        "sglang.srt.models.muse_spark.MuseSpark1xLogitsProcessor._compute_lm_head",
    ):
        HookRegistry.register(tgt, _lmh_around, HookType.AROUND)
    HookRegistry.register(
        "sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
        _fbg_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning(
        "mintail4 plugin v0.3: hooks registered (lm head: sk32 fp32-out, cute-dsl bf16-out)"
    )
