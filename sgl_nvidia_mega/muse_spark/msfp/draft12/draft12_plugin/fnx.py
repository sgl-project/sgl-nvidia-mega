"""DRAFT-12 fnx: fx-T pre-head glue (notes/kernels/draft12.md s5). One AROUND hook on the stock
MuseSpark1xModel.forward (b49ff244, the fx-T TP8 D target forward). Both switches are read per call, so mab twins
switched at graph capture take effect:
  D12_FN=1   the last layer's post-FFN norm (input scale) + norm-preserving residual gate + the stream cast + the final
             RMSNorm run as ONE kernel: the mk tree's bitwise component final_norm (LMH-1 #6), vendored from m45d1
             (csrc md5 730a2eff / 7c7e47d0 before DRAFT-13 renamed the namespace + JIT names muse_vr -> d12fnx for the
             launcher kernel-symbol gate; code otherwise identical), same roundings and summation order (Q1). The component's stand-in method:
             the last layer's post_feedforward_layernorm / residual_gate record their inputs, model.norm runs fused.
  D12_TAP=1  the DFlash tap casts (stream fp32 -> bf16 at layers_to_capture) are written into slices of one
             [M, n x H] bf16 buffer, which the forward returns packed (pack_aux_hidden_states passes a tensor through),
             so the logits processor's torch.cat goes (Q1: the same cast into a strided destination). DRAFT-13: the
             slice write is the CuTe DSL tapcast kernel (torch's strided copy_ lost to stock in the d12_fn lab);
             D12_TAP_K=0 falls back to copy_ (counted "tap:copy:<why>").
Decode / target-verify only (never SP there); every other pass, and any ineligible model, runs stock (counted).
Env: D12_FNX=1 installs; D12_FN, D12_TAP per call; D12_FN_SPLIT (CTAs per row: 0 / 2 / 4 / 8, or auto (default,
DRAFT-13): 4 at M <= D12_FN_SPLIT_M (256) else 0, the d12_fn lab's per-M best; every split is bitwise);
D12_FN_VEC (summation-order vector width; default by torch build: 5c48869 -> 4, LMH-1 lab10 + d12_fn); PDL per arch."""
from __future__ import annotations

import functools
import hashlib
import logging
import os
from pathlib import Path

import torch

logger = logging.getLogger("draft12_plugin")
FORWARD = "sglang.srt.models.muse_spark.MuseSpark1xModel.forward"
_CSRC = Path(__file__).resolve().parent / "csrc"
SPLITS = (0, 2, 4, 8)
TORCH_VEC_PREFIX = {"5c48869": 4}
PINS = {  # SGLang 11249fb587ad (1207); the 1119 (6b374a55) digests are no longer accepted (p2_mega 12/08)
    "sglang/srt/models/muse_spark.py": "2bcb712e9f7a70973ceaaacada3bdc72e637ffcedde533a56bfade0309139de8",
    "sglang/srt/layers/muse_spark/muse_spark_layers.py":
        "db0e136f91df2c1d1459ad5a2fff6eb9ac58b7d50e19b4ff8cac9803308d32f4",
    "sglang/srt/layers/layernorm_sp.py": "6225aace9a7268cde4957c76375b486deb1c3496438312a423888f1d53c188d4",
    "sglang/srt/layers/aux_hidden_states.py": "29d2f3c202a8e870d1ff230462c32dc17703ecd935730982fc4e4068ccab06b7",
}
# p1207: SGLang 1207 (11249fb5) revisions also accepted (reviewed 12-08 on the GB300 path, hopper_kernels off):
# MuseSpark1xModel.forward (non-hopper) is 1119's loop + stream.to(op) -> self.norm(.).to(op) (the hopper tail /
# _last_layer and the fp32 _pack_taps need hopper; GB300 taps are bf16 -> list, as 1119); the decoder layer only adds
# rows= (None from the model loop, _Tap's 4-arg call unchanged) and an SP-only _sp_ag_next branch (fnx refuses SP);
# the last layer still returns post_feedforward_residual_gate(stream, post_feedforward_layernorm(ffn_output));
# muse_spark_layers.py: only refill_cached on weight reload + removed unused MuseSpark1xResidualConnection;
# layernorm_sp.py: Hopper SP defaults / Kimi / GLM archs / stack_rows; aux_hidden_states.py identical.
PINS_P1207 = {
    "sglang/srt/models/muse_spark.py": "2bcb712e9f7a70973ceaaacada3bdc72e637ffcedde533a56bfade0309139de8",
    "sglang/srt/layers/muse_spark/muse_spark_layers.py":
        "db0e136f91df2c1d1459ad5a2fff6eb9ac58b7d50e19b4ff8cac9803308d32f4",
    "sglang/srt/layers/layernorm_sp.py": "6225aace9a7268cde4957c76375b486deb1c3496438312a423888f1d53c188d4",
}


class _S:
    pre = False
    tapk = False
    counts: dict = {}
    logged: set = set()
    loaded: set = set()


def _on(name):
    return os.environ.get(name, "0") not in ("", "0")


def _count(key):
    _S.counts[key] = _S.counts.get(key, 0) + 1
    k2 = (key, torch.cuda.is_current_stream_capturing())
    if k2 not in _S.logged:  # once per (key, capture): the engage gate needs the "(capture True)" line
        _S.logged.add(k2)
        logger.warning("d12 fnx: %s (capture %s)", *k2)


def _preload(model):
    """JIT-load the fused kernel on the first eager call of ANY pass (also with D12_FN=0), so a mab B twin that turns
    D12_FN on at its capture finds it loaded (the capture path refuses to load)"""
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
    if os.environ.get("D12_TAP_K", "1") not in ("", "0"):
        try:
            from . import tapcast
            tapcast.compiled(int(model.norm.weight.numel()))
            _S.tapk = True
            logger.warning("d12 fnx: preloaded tapcast kernel (hidden %d)", int(model.norm.weight.numel()))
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
    v = os.environ.get("D12_FN_VEC", "").strip()
    if v:
        return int(v)
    git = torch.version.git_version
    for pre, w in TORCH_VEC_PREFIX.items():
        if git.startswith(pre):
            return w
    return None


def split(m=None):
    """CTAs per row for M rows. auto: 4 at M <= D12_FN_SPLIT_M (256) else 0 (d12_fn lab, us: M128 s4 4.05 / s0 8.19,
    M256 s4 7.49 / s0 8.66, M384 s0 8.92 / s4 10.73); m None = the M <= threshold choice."""
    v = (os.environ.get("D12_FN_SPLIT", "auto") or "0").strip()
    if v == "auto":
        return 4 if m is None or m <= int(os.environ.get("D12_FN_SPLIT_M", "256")) else 0
    s = int(v)
    if s not in SPLITS:
        raise ValueError(f"D12_FN_SPLIT={s}: expected one of {SPLITS}")
    return s


def split_set():
    v = (os.environ.get("D12_FN_SPLIT", "auto") or "0").strip()
    return (4, 0) if v == "auto" else (split(),)


@functools.lru_cache(maxsize=None)
def _use_pdl():
    from sglang.kernels.jit.utils import is_arch_support_pdl
    return bool(is_arch_support_pdl())


@functools.lru_cache(maxsize=None)
def _kernel(hidden, pdl, sp, vec):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    if sp:
        args = make_cpp_args(hidden, sp, pdl) if vec == 4 else make_cpp_args(hidden, sp, pdl, vec)
        return load_jit("d12fnx_final_norm_split", *args, cuda_files=[str(_CSRC / "final_norm_split.cuh")],
                        cuda_wrappers=[("run", f"d12fnx::final_norm_split::FinalNormSplit<{args}>::run")])
    args = make_cpp_args(hidden, pdl) if vec == 4 else make_cpp_args(hidden, pdl, vec)
    return load_jit("d12fnx_final_norm", *args, cuda_files=[str(_CSRC / "final_norm.cuh")],
                    cuda_wrappers=[("run", f"d12fnx::final_norm::FinalNorm<{args}>::run")])


def gate_coefficients(gate):
    """(alpha, beta) fp32 [H] exactly as MuseSpark1xNormPreservingResidualConnection.forward uses them (m45d1)."""
    if gate._alpha is None:
        alpha, beta = gate._coefficients(gate.gate.view(1, -1).float() / gate.temperature)
    else:
        alpha, beta = gate._alpha, gate._beta
    h = gate.gate.numel()
    if not isinstance(alpha, torch.Tensor):
        alpha = torch.full((1, h), float(alpha), dtype=torch.float32, device=gate.gate.device)
    return alpha.reshape(-1).contiguous(), beta.reshape(-1).contiguous()


def fused(ffn, stream, post_norm, gate, final_norm, out=None, pdl=None, sp=None, vec=None):
    alpha, beta = gate_coefficients(gate)
    ffn, stream = ffn.contiguous(), stream.contiguous()
    if out is None:
        out = torch.empty(ffn.shape, dtype=torch.bfloat16, device=ffn.device)
    _kernel(ffn.shape[-1], _use_pdl() if pdl is None else pdl, split(ffn.shape[0]) if sp is None else sp,
            vec_width() if vec is None else vec).run(
        ffn, stream, post_norm._get_effective_weight(), alpha, beta, final_norm._get_effective_weight(), out,
        float(post_norm.eps), float(final_norm.eps))
    return out


def _fn_eligible(model, m=None):
    from sglang.srt.layers.muse_spark.muse_spark_layers import (MuseSpark1xNormPreservingResidualConnection,
                                                                MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale)
    last = model.layers[-1]
    if last._fused_ffn_boundary is not None:
        return "last layer has a fused boundary"
    if len(model.layers) - 1 in getattr(model, "layers_to_capture", ()):
        return "last layer's stream is captured"
    pn, gt, fn = last.post_feedforward_layernorm, last.post_feedforward_residual_gate, model.norm
    if (type(pn) is not MuseSpark1xRMSNormWithInputScale or type(fn) is not MuseSpark1xRMSNorm
            or type(gt) is not MuseSpark1xNormPreservingResidualConnection):
        return "module types"
    if pn.weight is None or fn.weight is None or model.residual_dtype != torch.float32 \
            or model.operator_dtype != torch.bfloat16:
        return "dtypes"
    vec = vec_width()
    if vec is None:
        return "torch build without a summation-order rule"
    wp, wf = pn._get_effective_weight(), fn._get_effective_weight()
    if wp.dtype != torch.bfloat16 or wf.dtype != torch.bfloat16 or wp.numel() % (128 * vec) or not gt.use_stream_gate:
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
        dst = self._buf[:, self._lo:self._hi]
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


def model_forward(original, model, input_ids, positions, forward_batch, input_embeds=None):
    if not _S.pre and not torch.cuda.is_current_stream_capturing():
        _preload(model)
    fn_on, tap_on = _on("D12_FN"), _on("D12_TAP")
    if not (fn_on or tap_on):
        return original(model, input_ids, positions, forward_batch, input_embeds)
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        _count("stock:not decode/verify")
        return original(model, input_ids, positions, forward_batch, input_embeds)
    import sglang.srt.layers.layernorm_sp as layernorm_sp
    if layernorm_sp.runs_sp(mode):
        _count("stock:sequence parallel")
        return original(model, input_ids, positions, forward_batch, input_embeds)
    do_fn = False
    if fn_on:
        m_rows = int(input_ids.shape[0]) if input_ids is not None else int(input_embeds.shape[0])
        why = _fn_eligible(model, m_rows)
        do_fn = why is None
        _count("fn:engaged" if do_fn else "fn:stock:" + why)
    caps = list(getattr(model, "layers_to_capture", ()) or ())
    tap_idx = [i for i in range(len(model.layers)) if i in caps]
    do_tap = tap_on and bool(tap_idx)
    if tap_on:
        _count("tap:engaged n%d" % len(tap_idx) if do_tap else "tap:stock:no taps")
    if not (do_fn or do_tap):
        return original(model, input_ids, positions, forward_batch, input_embeds)
    n = int(input_ids.shape[0]) if input_ids is not None else int(input_embeds.shape[0])
    hid = int(model.norm.weight.numel())
    last = model.layers[-1]
    saved_fn = (last.post_feedforward_layernorm, last.post_feedforward_residual_gate, model.norm)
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
            buf = torch.empty(n, len(tap_idx) * hid, dtype=model.operator_dtype, device=dev)
            for j, i in enumerate(tap_idx):
                model.layers[i] = _Tap(saved_layers[i], buf, j * hid, (j + 1) * hid)
            model.layers_to_capture = []
        out = original(model, input_ids, positions, forward_batch, input_embeds)
    finally:
        last.post_feedforward_layernorm, last.post_feedforward_residual_gate, model.norm = saved_fn
        for i, m in saved_layers.items():
            model.layers[i] = m
        if do_tap:
            model.layers_to_capture = caps
    if do_fn and not ctx.get("fused"):
        raise RuntimeError("d12 fnx: the output boundary was not reached")
    if do_tap:
        if isinstance(out, tuple):
            raise RuntimeError("d12 fnx: forward returned taps with layers_to_capture emptied")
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
        if len(args) < 4 or len(args) > 5 or set(kwargs) - set(names[len(args) - 1:]):
            return original(*args, **kwargs)
        model, rest = args[0], list(args[1:])
        kw = dict(zip(names, rest))
        kw.update(kwargs)
        return model_forward(original, model, kw["input_ids"], kw["positions"], kw["forward_batch"],
                             kw.get("input_embeds"))

    HookRegistry.register(FORWARD, hook, HookType.AROUND)
    logger.warning("d12 fnx: installed AROUND %s (pins ok, vec %s, split %s, D12_FN=%s D12_TAP=%s)", FORWARD, vec,
                   os.environ.get("D12_FN_SPLIT", "auto"), os.environ.get("D12_FN", "0"), os.environ.get("D12_TAP", "0"))
    return True
