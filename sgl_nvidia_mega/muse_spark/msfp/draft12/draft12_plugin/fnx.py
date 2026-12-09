# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-12 fnx: the target decode / verify forward's pre-head glue, fused. One AROUND hook on the stock
MuseSpark1xModel.forward (TP8 decode). Per decode / target-verify call:
  final norm: the last layer's post-FFN norm (input scale) + norm-preserving residual gate + the stream cast + the final
             RMSNorm run as ONE kernel (csrc/final_norm.cuh / final_norm_split.cuh, the megakernel's bitwise
             final_norm component with its own namespace and JIT names), same roundings and summation order (Q1). The
             last layer's post_feedforward_layernorm / residual_gate record their inputs, model.norm runs fused.
  taps:      the DFlash tap casts (stream fp32 -> bf16 at layers_to_capture) are written into slices of one
             [M, n x H] bf16 buffer, which the forward returns packed (pack_aux_hidden_states passes a tensor through),
             so the logits processor's torch.cat goes (Q1: the same cast into a strided destination). The slice write
             is the CuTe DSL tapcast kernel (tapcast.py); a tap it cannot take, or a process where it did not load,
             falls back to copy_ (counted "tap:copy:<why>").
Every other pass (sequence parallel included) and any ineligible model runs stock (counted).
Final-norm CTAs per row: 4 at M <= SPLIT_M_MAX (256) else 0 (every split is bitwise). Summation-order vector width:
by torch build (TORCH_VEC_PREFIX). PDL per arch. The hook installs only when the SGLang sources in PINS match."""

from __future__ import annotations

import functools
import hashlib
import logging
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "is_arch_support_pdl",
        "load_jit",
        "make_cpp_args",
    ),
    "srt/layers/layernorm_sp.py": ("runs_sp",),
    "srt/layers/muse_spark/muse_spark_layers.py": (
        "MuseSpark1xNormPreservingResidualConnection",
        "MuseSpark1xRMSNorm",
        "MuseSpark1xRMSNormWithInputScale",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("draft12_plugin")
FORWARD = "sglang.srt.models.muse_spark.MuseSpark1xModel.forward"
_CSRC = Path(__file__).resolve().parent / "csrc"
TORCH_VEC_PREFIX = {"5c48869": 4}
SPLIT_M_MAX = (
    256  # final-norm split: 4 CTAs per row up to this M, one CTA per row above
)
PINS = {  # SGLang 11249fb587ad (1207)
    "sglang/srt/models/muse_spark.py": "2bcb712e9f7a70973ceaaacada3bdc72e637ffcedde533a56bfade0309139de8",
    "sglang/srt/layers/muse_spark/muse_spark_layers.py": "db0e136f91df2c1d1459ad5a2fff6eb9ac58b7d50e19b4ff8cac9803308d32f4",
    "sglang/srt/layers/layernorm_sp.py": "6225aace9a7268cde4957c76375b486deb1c3496438312a423888f1d53c188d4",
    "sglang/srt/layers/aux_hidden_states.py": "29d2f3c202a8e870d1ff230462c32dc17703ecd935730982fc4e4068ccab06b7",
}


class _S:
    pre = False
    tapk = False
    logged: set = set()
    loaded: set = set()


def _count(key):
    k2 = (key, torch.cuda.is_current_stream_capturing())
    if (
        k2 not in _S.logged
    ):  # once per (key, capture): the engage gate needs the "(capture True)" line
        _S.logged.add(k2)
        logger.warning("d12 fnx: %s (capture %s)", *k2)


def _preload(model):
    """JIT-load the fused kernels on the first eager call of ANY pass, so the first capture finds them loaded (the
    capture path refuses to load)"""
    _S.pre = True
    try:
        vec = vec_width()
        if vec is None or model.norm.weight is None:
            return
        for sp in split_set():
            key = (int(model.norm.weight.numel()), _use_pdl(), sp, vec)
            _kernel(*key)
            _S.loaded.add(key)
            logger.warning("d12 fnx: preloaded final_norm kernel %s", key)
    except Exception as e:  # noqa: BLE001
        logger.warning("d12 fnx: preload failed: %r", e)
    try:
        from . import tapcast

        tapcast.compiled(int(model.norm.weight.numel()))
        _S.tapk = True
        logger.warning(
            "d12 fnx: preloaded tapcast kernel (hidden %d)",
            int(model.norm.weight.numel()),
        )
    except Exception as e:  # noqa: BLE001
        logger.warning("d12 fnx: tapcast preload failed: %r", e)


def pins_match():
    import sglang

    root = Path(sglang.__file__).resolve().parent.parent
    for rel, want in PINS.items():
        try:
            got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        except OSError:
            return False, f"{rel} missing"
        if got != want:
            return False, f"{rel} sha256 {got[:16]} != pin {want[:16]}"
    return True, "ok"


def vec_width():
    git = torch.version.git_version
    for pre, w in TORCH_VEC_PREFIX.items():
        if git.startswith(pre):
            return w
    return None


def split(m=None):
    """CTAs per row for M rows: 4 at M <= SPLIT_M_MAX else 0; m None = the M <= SPLIT_M_MAX choice."""
    return 4 if m is None or m <= SPLIT_M_MAX else 0


def split_set():
    return (4, 0)


@functools.lru_cache(maxsize=None)
def _use_pdl():
    from sglang.kernels.jit.utils import is_arch_support_pdl

    return bool(is_arch_support_pdl())


@functools.lru_cache(maxsize=None)
def _kernel(hidden, pdl, sp, vec):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    if sp:
        args = (
            make_cpp_args(hidden, sp, pdl)
            if vec == 4
            else make_cpp_args(hidden, sp, pdl, vec)
        )
        return load_jit(
            "d12fnx_final_norm_split",
            *args,
            cuda_files=[str(_CSRC / "final_norm_split.cuh")],
            cuda_wrappers=[
                ("run", f"d12fnx::final_norm_split::FinalNormSplit<{args}>::run")
            ],
        )
    args = make_cpp_args(hidden, pdl) if vec == 4 else make_cpp_args(hidden, pdl, vec)
    return load_jit(
        "d12fnx_final_norm",
        *args,
        cuda_files=[str(_CSRC / "final_norm.cuh")],
        cuda_wrappers=[("run", f"d12fnx::final_norm::FinalNorm<{args}>::run")],
    )


def gate_coefficients(gate):
    """(alpha, beta) fp32 [H] exactly as MuseSpark1xNormPreservingResidualConnection.forward uses them (m45d1)."""
    if gate._alpha is None:
        alpha, beta = gate._coefficients(
            gate.gate.view(1, -1).float() / gate.temperature
        )
    else:
        alpha, beta = gate._alpha, gate._beta
    h = gate.gate.numel()
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.full(
            (1, h), float(alpha), dtype=torch.float32, device=gate.gate.device
        )
    return alpha.reshape(-1).contiguous(), beta.reshape(-1).contiguous()


def fused(
    ffn, stream, post_norm, gate, final_norm, out=None, pdl=None, sp=None, vec=None
):
    alpha, beta = gate_coefficients(gate)
    ffn, stream = ffn.contiguous(), stream.contiguous()
    if out is None:
        out = torch.empty(ffn.shape, dtype=torch.bfloat16, device=ffn.device)
    _kernel(
        ffn.shape[-1],
        _use_pdl() if pdl is None else pdl,
        split(ffn.shape[0]) if sp is None else sp,
        vec_width() if vec is None else vec,
    ).run(
        ffn,
        stream,
        post_norm._get_effective_weight(),
        alpha,
        beta,
        final_norm._get_effective_weight(),
        out,
        float(post_norm.eps),
        float(final_norm.eps),
    )
    return out


def _fn_eligible(model, m=None):
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xNormPreservingResidualConnection,
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )

    last = model.layers[-1]
    if last._fused_ffn_boundary is not None:
        return "last layer has a fused boundary"
    if len(model.layers) - 1 in getattr(model, "layers_to_capture", ()):
        return "last layer's stream is captured"
    pn, gt, fn = (
        last.post_feedforward_layernorm,
        last.post_feedforward_residual_gate,
        model.norm,
    )
    if (
        type(pn) is not MuseSpark1xRMSNormWithInputScale
        or type(fn) is not MuseSpark1xRMSNorm
        or type(gt) is not MuseSpark1xNormPreservingResidualConnection
    ):
        return "module types"
    if (
        pn.weight is None
        or fn.weight is None
        or model.residual_dtype != torch.float32
        or model.operator_dtype != torch.bfloat16
    ):
        return "dtypes"
    vec = vec_width()
    if vec is None:
        return "torch build without a summation-order rule"
    wp, wf = pn._get_effective_weight(), fn._get_effective_weight()
    if (
        wp.dtype != torch.bfloat16
        or wf.dtype != torch.bfloat16
        or wp.numel() % (128 * vec)
        or not gt.use_stream_gate
    ):
        return "weights"
    key = (wp.numel(), _use_pdl(), split(m), vec)
    if torch.cuda.is_current_stream_capturing():
        if key not in _S.loaded:
            return "kernel not loaded before graph capture"
    else:
        _kernel(*key)
        _S.loaded.add(key)
    return None


class _Record(torch.nn.Module):
    def __init__(self, ctx):
        super().__init__()
        self._ctx = ctx

    def forward(self, x):
        self._ctx["ffn"] = x
        return x


class _Gate(torch.nn.Module):
    def __init__(self, ctx):
        super().__init__()
        self._ctx = ctx

    def forward(self, stream, branch):
        self._ctx["stream"] = stream
        return branch  # bf16: the model's stream cast is then a no-op


class _Norm(torch.nn.Module):
    def __init__(self, ctx, mods):
        super().__init__()
        self._ctx, self._mods = ctx, mods

    def forward(self, x):
        ffn, stream = self._ctx.pop("ffn"), self._ctx.pop("stream")
        if x.data_ptr() != ffn.data_ptr():
            raise RuntimeError("d12 fnx: unexpected call order")
        self._ctx["fused"] = True
        return fused(ffn, stream, *self._mods)


class _Tap(torch.nn.Module):
    """wraps a captured decoder layer: its output stream's bf16 cast goes into buf[:, lo:hi] (the stock cast's
    rounding, strided destination)"""

    def __init__(self, inner, buf, lo, hi):
        super().__init__()
        self.inner, self._buf, self._lo, self._hi = inner, buf, lo, hi

    def self_attn_input_norm(self, stream):  # the forward calls it on layers[0]
        return self.inner.self_attn_input_norm(stream)

    def forward(self, positions, stream, attn_input, forward_batch):
        stream, attn_input = self.inner(positions, stream, attn_input, forward_batch)
        dst = self._buf[:, self._lo : self._hi]
        why = "off" if not _S.tapk else None
        if why is None:
            from . import tapcast

            why = tapcast.eligible(stream, dst)
        if why is None:
            tapcast.tap_cast(stream, dst)
            _count("tap:k")
        else:
            dst.copy_(stream)
            _count("tap:copy:" + why)
        return stream, attn_input


def model_forward(
    original, model, input_ids, positions, forward_batch, input_embeds=None
):
    if not _S.pre and not torch.cuda.is_current_stream_capturing():
        _preload(model)
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        _count("stock:not decode/verify")
        return original(model, input_ids, positions, forward_batch, input_embeds)
    import sglang.srt.layers.layernorm_sp as layernorm_sp

    if layernorm_sp.runs_sp(mode):
        _count("stock:sequence parallel")
        return original(model, input_ids, positions, forward_batch, input_embeds)
    m_rows = (
        int(input_ids.shape[0]) if input_ids is not None else int(input_embeds.shape[0])
    )
    why = _fn_eligible(model, m_rows)
    do_fn = why is None
    _count("fn:engaged" if do_fn else "fn:stock:" + why)
    caps = list(getattr(model, "layers_to_capture", ()) or ())
    tap_idx = [i for i in range(len(model.layers)) if i in caps]
    do_tap = bool(tap_idx)
    _count("tap:engaged n%d" % len(tap_idx) if do_tap else "tap:stock:no taps")
    if not (do_fn or do_tap):
        return original(model, input_ids, positions, forward_batch, input_embeds)
    n = int(input_ids.shape[0]) if input_ids is not None else int(input_embeds.shape[0])
    hid = int(model.norm.weight.numel())
    last = model.layers[-1]
    saved_fn = (
        last.post_feedforward_layernorm,
        last.post_feedforward_residual_gate,
        model.norm,
    )
    saved_layers = {i: model.layers[i] for i in tap_idx}
    ctx: dict = {}
    buf = None
    try:
        if do_fn:
            last.post_feedforward_layernorm = _Record(ctx)
            last.post_feedforward_residual_gate = _Gate(ctx)
            model.norm = _Norm(ctx, saved_fn)
        if do_tap:
            dev = model.norm.weight.device if not do_fn else saved_fn[2].weight.device
            buf = torch.empty(
                n, len(tap_idx) * hid, dtype=model.operator_dtype, device=dev
            )
            for j, i in enumerate(tap_idx):
                model.layers[i] = _Tap(saved_layers[i], buf, j * hid, (j + 1) * hid)
            model.layers_to_capture = []
        out = original(model, input_ids, positions, forward_batch, input_embeds)
    finally:
        (
            last.post_feedforward_layernorm,
            last.post_feedforward_residual_gate,
            model.norm,
        ) = saved_fn
        for i, m in saved_layers.items():
            model.layers[i] = m
        if do_tap:
            model.layers_to_capture = caps
    if do_fn and not ctx.get("fused"):
        raise RuntimeError("d12 fnx: the output boundary was not reached")
    if do_tap:
        if isinstance(out, tuple):
            raise RuntimeError(
                "d12 fnx: forward returned taps with layers_to_capture emptied"
            )
        return out, buf
    return out


def register():
    ok, why = pins_match()
    vec = vec_width()
    if not ok:
        logger.warning("d12 fnx: NOT installed (%s)", why)
        return False
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def hook(original, *args, **kwargs):
        names = ("input_ids", "positions", "forward_batch", "input_embeds")
        if len(args) < 4 or len(args) > 5 or set(kwargs) - set(names[len(args) - 1 :]):
            return original(*args, **kwargs)
        model, rest = args[0], list(args[1:])
        kw = dict(zip(names, rest))
        kw.update(kwargs)
        return model_forward(
            original,
            model,
            kw["input_ids"],
            kw["positions"],
            kw["forward_batch"],
            kw.get("input_embeds"),
        )

    HookRegistry.register(FORWARD, hook, HookType.AROUND)
    logger.warning("d12 fnx: installed AROUND %s (pins ok, vec %s)", FORWARD, vec)
    return True
