"""DRAFT-2 SGLang plugin draft2: the w16 DFlash draft boundary in one kernel per site (d2bnd.cuh).

At TEP16 B1 every draft layer has two boundaries: the row-parallel partial of o_proj (attention) and of down_proj (MLP)
-> car16x ar2x all-reduce (128 KiB) -> Triton grouped-conv output side (DFlashGroupedConv.finish) -> JIT fused add +
RMSNorm (the next sublayer's norm: post_attention_layernorm, the next layer's input_layernorm, or the model's final
norm). d2bnd does all three in one launch on car16x's own ar2x workspace and epoch counter (no new collective state):
RS push -> owner reduce (car16x's exact fp32 rank-order sum + bf16 round) -> AG push of the reduced row (and of the
row it is the conv's t - 1 operand for) -> per-row conv + residual add + RMSNorm with the stock kernels' float ops.
Numerics: Q1 (bit-identical to the served car16x + Triton conv + JIT fused_add_rmsnorm; lab_bnd.py, D2_CHECK).
Draft-side only: target layers never reach these hooks.

Hooks (HookRegistry AROUND):
  DFlashDecoderLayer.forward: when eligible, the layer runs with o_proj / down_proj deferred (skip_all_reduce on those
      two instances only) and returns (mlp_partial, residual, (_Pending(mlp_conv), coefficients)); the consumer (the
      next layer, or DFlashDraftModel.forward's final norm through conv.finish_add_norm) runs the fused boundary.
      Not eligible -> the stock forward (a _Pending input still resolves: stock AR + finish + norm).
  DFlashDraftModel.__init__: JIT-build + load the kernel, then all ranks of the TP group agree (MIN) on enabling.
  DFlashWorkerV2.forward_batch_generation (D2_CHECK / D2_SPAN only): log the check counters; poll spans.
Eligible (identical on every rank): bf16 [M, 8192], M % 8 == 0, M <= 64; taps 2 / group 16 / block 8 convs (not the
  ROCm fused conv); plain RMSNorm (bf16 weight, no HF cast / fp32 residual / overrides); o_proj / down_proj reduce
  over the TP group (reduce_results, no DP-attention reduce, no SP); car16x set up on the TP group's CA (world 16)
  and the stock route for this AR is car16x (CAR16X_MIN_KB <= bytes <= CAR16X_MAX_KB).
Env: D2B=1 enables. D2B_GRID (16) CTAs per site; D2B_EARLY=1 PDL trigger right after the wait; D2B_CONV_MODE (2) the
  conv's FMA contraction (pinned by lab_bnd.py against the Triton kernel); D2_CHECK=1 (dev) also runs the stock chain
  on a residual copy and counts differing bits (served = fused); D2_SPAN=1 (dev, needs mintail4_plugin with
  MT4_SPAN=1) in-graph device spans "d2L<i>" around draft layers D2_SPAN_LAYERS (2), registered in both arms.
Logs: "draft2: hooks registered (...)"; per rank "draft2: d2bnd ready (...)" / "draft2: d2bnd DISABLED (...)";
  per capture and rank "draft2: d2bnd captured m=.. sites=.. (tp rank r)"; TP0 "draft2 stats ..." with the check.
"""
from __future__ import annotations

import logging
import os
import time

logger = logging.getLogger("draft2")


def _env(name, default="0"):
    return os.environ.get(name, default).strip()


_ON = _env("D2B") == "1"
_GRID = int(_env("D2B_GRID", "16"))
_EARLY = _env("D2B_EARLY") == "1"
_CONV_MODE = int(_env("D2B_CONV_MODE", "2"))
_CHECK = _env("D2_CHECK") == "1"
_SPAN = _env("D2_SPAN") == "1"
_SPAN_LAYERS = {int(x) for x in _env("D2_SPAN_LAYERS", "2").split(",") if x.strip()}
_LOG_S = float(_env("D2_LOG_S", "60"))
_TOPK = _env("D2T") == "1"
_TOPK_ZEROEQ = _env("D2T_ZEROEQ", "0") == "1"
_TOPK_ORDER = int(_env("D2T_ORDER", "2"))  # 2 = FlashInfer 0.7.4 deterministic single-CTA tie order (topk16.cuh)
_H = 8192

_st = {"mod": None, "ok": None, "why": "", "ptrs": {}, "lids": {}, "logged": set(), "n_fused": 0, "n_cap": 0,
       "fb": {}, "chk": None, "t_log": 0.0, "deferred": set(), "tmod": {}, "topk_orig": None, "n_topk": 0,
       "topk_fb": {}, "topk_on": False, "cand_depth": 0}
_DEFER = [False]


def _log_once(key, msg, *a):
    if key in _st["logged"]:
        return
    _st["logged"].add(key)
    logger.warning(msg, *a)


def _fb(why):
    _st["fb"][why] = _st["fb"].get(why, 0) + 1


def _capturing():
    import torch
    return torch.cuda.is_current_stream_capturing()


def _tp():
    from sglang.srt.distributed.parallel_state import get_tp_group
    return get_tp_group()


def _rank():
    try:
        return _tp().rank_in_group
    except Exception:  # noqa: BLE001
        return -1


# ------------------------------------------------------------------------------------------------ kernel module
def _module(early=None, conv_mode=None, pdl=True):
    early = _EARLY if early is None else early
    conv_mode = _CONV_MODE if conv_mode is None else conv_mode
    key = (bool(pdl), bool(early), int(conv_mode))
    mods = _st["mod"] = _st["mod"] or {}
    if key not in mods:
        from sglang.kernels.jit.utils import load_jit
        here = os.path.dirname(os.path.abspath(__file__))
        b = lambda v: "true" if v else "false"  # noqa: E731
        mods[key] = load_jit("draft2_d2bnd", b(pdl), b(early), str(int(conv_mode)),
                             cuda_files=[os.path.join(here, "d2bnd.cuh")],
                             cuda_wrappers=[("run", f"D2Bnd<{b(pdl)}, {b(early)}, {int(conv_mode)}>::run"),
                                            ("occ", f"D2Bnd<{b(pdl)}, {b(early)}, {int(conv_mode)}>::occupancy")])
    return mods[key]


def _launch(st, ca_rank, partial, coef, base, residual, weight, out, eps, grid=None):
    import torch
    ptrs = _st["ptrs"].get(id(st))
    if ptrs is None:
        ptrs = _st["ptrs"][id(st)] = torch.tensor(list(st.ptrs), dtype=torch.int64, device="cpu")
    _module().run(ptrs, int(st.ch), st.ctr.data_ptr(), partial.data_ptr(), coef.data_ptr(), coef.stride(0),
                  coef.stride(1), base.data_ptr(), base.stride(0), residual.data_ptr(), weight.data_ptr(),
                  out.data_ptr(), float(eps), int(ca_rank), int(partial.shape[0]), int(grid or _GRID),
                  torch.cuda.current_stream().cuda_stream)


def _prebuild():
    """JIT-build, load and run the kernel once (m = 0 on a private counter: no peer traffic) outside any capture."""
    import torch
    mod = _module()
    ctr = torch.zeros(2, dtype=torch.int64, device="cuda")
    z = torch.zeros(2 * _H, dtype=torch.bfloat16, device="cuda")  # weight / base taps are read before the m loops
    ptrs = torch.zeros(16, dtype=torch.int64, device="cpu")  # model init may run under a cuda default device
    mod.run(ptrs, 0, ctr.data_ptr(), z.data_ptr(), z.data_ptr(), 0, 0, z.data_ptr(), _H, z.data_ptr(), z.data_ptr(),
            z.data_ptr(), 1e-6, 0, 0, 1, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    c = int(ctr[0].item())
    if c != 1 << 32:
        raise RuntimeError(f"probe launch: counter {c:#x}, expected {1 << 32:#x}")


def _car():
    """car16x state of the TP group's CA (None when car16x does not serve it)."""
    try:
        import sgl_nvidia_mega.muse_spark.msfp.car16x.car16x_plugin as cx
    except Exception:  # noqa: BLE001
        return None, None
    if cx.BYPASS:
        return None, None
    ca = getattr(_tp(), "ca_comm", None)
    if ca is None:
        return None, None
    return cx._STATE.get(id(ca)), ca


# ------------------------------------------------------------------------------------------------ eligibility
def _plain_norm(norm):
    import torch
    from sglang.srt.layers.layernorm import RMSNorm
    return (type(norm) is RMSNorm and getattr(norm, "has_weight", True) and norm.weight.dtype == torch.bfloat16
            and not getattr(norm, "cast_x_before_out_mul", False) and not getattr(norm, "fp32_residual", False)
            and getattr(norm, "override_orig_dtype", None) is None
            and getattr(norm, "variance_size_override", None) is None
            and norm.weight.is_contiguous() and norm.weight.data_ptr() % 32 == 0 and norm.weight.numel() == _H)


def _conv_ok(conv):
    if conv is None or getattr(conv, "fused", False):
        return False
    if conv.taps != 2 or conv.group_size != 16 or conv.block_size != 8 or conv.num_groups != _H // 16:
        return False
    b = conv.base_kernel
    import torch
    return (b.dtype == torch.bfloat16 and tuple(b.shape) == (2, 2, _H) and b.is_contiguous()
            and b.data_ptr() % 32 == 0)


def _lin_ok(lin):
    from sglang.srt.distributed.utils import get_group_rank_size
    if lin.parallel_group not in (None, "tp") or not lin.reduce_results:
        return False
    if getattr(lin, "use_dp_attention_reduce", False) or getattr(lin, "use_decode_attn_tp", False):
        return False
    _, tp_size = get_group_rank_size(lin.tp_group)
    return tp_size == 16


def _static_ok(layer):
    """config-only conditions, cached per layer (identical on every rank)."""
    v = getattr(layer, "_d2_static", None)
    if v is None:
        why = ""
        # 1207: DFlashDecoderLayer gained optional sandwich norms (post_self_attn_layernorm after attention,
        # post_feedforward_layernorm after the MLP, which also finishes the conv inside the layer); the fused layer
        # implements the 1119 layout only, so such a layer keeps the stock forward (as the p1 1207 port).
        if (getattr(layer, "post_self_attn_layernorm", None) is not None
                or getattr(layer, "post_feedforward_layernorm", None) is not None):
            why = "sandwich_norm"
        elif not (_conv_ok(layer.attention_conv) and _conv_ok(layer.mlp_conv)):
            why = "conv"
        elif not (_plain_norm(layer.post_attention_layernorm) and _plain_norm(layer.input_layernorm)):
            why = "norm"
        elif not (_lin_ok(layer.self_attn.o_proj) and _lin_ok(layer.mlp.down_proj)):
            why = "linear"
        v = layer._d2_static = why
    return v


def _dyn_ok(m, dtype):
    import torch
    if not _st["ok"]:
        return "disabled"
    if dtype != torch.bfloat16 or m == 0 or m % 8 or m > 64:
        return "m"
    from sglang.srt.runtime_context import get_forward
    if get_forward().sp_active:
        return "sp"
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    if should_skip_mlp_all_reduce():
        return "skip_mlp_ar"
    st, ca = _car()
    if st is None:
        return "nocar"
    import sgl_nvidia_mega.muse_spark.msfp.car16x.car16x_plugin as cx
    nb = m * _H * 2
    if not (cx._MIN <= nb <= cx._MAX) or ca.world_size != 16 or 2 * m * 1024 > st.ch:
        return "car_route"
    return ""


def _defer_forward(lin):
    """o_proj / down_proj of an eligible draft layer: skip the all-reduce while _DEFER is set (this instance only)."""
    if id(lin) in _st["deferred"]:
        return
    orig = lin.forward

    def fwd(input_, skip_all_reduce=False, *a, **kw):
        return orig(input_, skip_all_reduce or _DEFER[0], *a, **kw)

    lin.forward = fwd
    _st["deferred"].add(id(lin))


# ------------------------------------------------------------------------------------------------ the boundary
def _check_add(out, residual, partial, coef, conv, res_in, norm):
    """D2_CHECK: the stock chain on a copy of the input residual; counters += (elements, differing out, differing
    residual). Runs after the fused kernel, in the same order on every rank (car16x AR is collective)."""
    import torch
    y = conv.finish(_tp().all_reduce(partial), coef)
    y, r = norm(y, res_in)
    c = _st["chk"]
    if c is None:
        c = _st["chk"] = torch.zeros(3, dtype=torch.int64, device=out.device)
    c[0] += out.numel()
    c[1] += (out.view(torch.int16) != y.view(torch.int16)).sum()
    c[2] += (residual.view(torch.int16) != r.view(torch.int16)).sum()


def _boundary(partial, coef, conv, residual, norm):
    import torch
    m = partial.shape[0]
    why = ""
    if not (partial.is_contiguous() and partial.dim() == 2 and partial.shape[1] == _H and partial.data_ptr() % 16 == 0):
        why = "partial_layout"
    elif not (residual.is_contiguous() and tuple(residual.shape) == (m, _H) and residual.data_ptr() % 32 == 0
              and residual.dtype == torch.bfloat16):
        why = "residual_layout"
    elif not (coef.dim() == 3 and tuple(coef.shape) == (m, 2, _H // 16) and coef.stride(2) == 1
              and coef.dtype == torch.bfloat16):
        why = "coef_layout"
    elif not _plain_norm(norm):
        why = "norm"
    if why:
        # layouts are shape-determined, so every rank takes the same branch
        _fb(why)
        _log_once(("bnd_fb", why), "draft2: boundary fallback (%s): stock AR + finish + norm (tp rank %d)", why,
                  _rank())
        return norm(conv.finish(_tp().all_reduce(partial), coef), residual)
    st, ca = _car()
    res_in = residual.clone() if _CHECK else None
    out = torch.empty_like(partial)
    _launch(st, ca.rank, partial, coef, conv.base_kernel[1], residual, norm.weight, out, norm.variance_epsilon)
    _st["n_fused"] += 1
    if _capturing():
        _st["n_cap"] += 1
    if _CHECK:
        _check_add(out, residual, partial, coef, conv, res_in, norm)
    return out, residual


class _Pending:
    """An MLP output conv whose all-reduce is still pending: `hidden_states` travelling with it is the down_proj
    partial. Duck-types the DFlashGroupedConv methods its consumers call."""

    fused = False

    def __init__(self, conv):
        self.conv = conv

    def finish_add_norm(self, partial, coefficients, residual, norm):
        return _boundary(partial, coefficients, self.conv, residual, norm)

    def finish(self, partial, coefficients):
        return self.conv.finish(_tp().all_reduce(partial), coefficients)


def _fused_layer(layer, positions, hidden_states, forward_batch, residual, input_conv, attn_kwargs):
    if residual is None:
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)
    elif input_conv is not None:
        conv, coefficients = input_conv
        hidden_states, residual = conv.finish_add_norm(hidden_states, coefficients, residual, layer.input_layernorm)
    else:
        hidden_states, residual = layer.input_layernorm(hidden_states, residual)
    hidden_states, attention_kernel = layer.attention_conv.prepare(hidden_states)
    _DEFER[0] = True
    try:
        attn_partial = layer.self_attn(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch,
                                       **attn_kwargs)
    finally:
        _DEFER[0] = False
    hidden_states, residual = _boundary(attn_partial, attention_kernel, layer.attention_conv, residual,
                                        layer.post_attention_layernorm)
    hidden_states, mlp_kernel = layer.mlp_conv.prepare(hidden_states)
    _DEFER[0] = True
    try:
        mlp_partial = layer.mlp(hidden_states)
    finally:
        _DEFER[0] = False
    return mlp_partial, residual, (_Pending(layer.mlp_conv), mlp_kernel)


def _layer_around(original, self, positions, hidden_states, forward_batch, residual, input_conv=None, **attn_kwargs):
    lid = _st["lids"].setdefault(id(self), len(_st["lids"]))
    why = "off"
    if _ON and hidden_states.numel() != 0 and hidden_states.dim() == 2:
        why = _static_ok(self) or _dyn_ok(hidden_states.shape[0], hidden_states.dtype)
    if not why:
        _defer_forward(self.self_attn.o_proj)
        _defer_forward(self.mlp.down_proj)
        fn = lambda: _fused_layer(self, positions, hidden_states, forward_batch, residual, input_conv, attn_kwargs)  # noqa: E731
    else:
        if _ON:
            _fb("layer_" + why)
            _log_once(("layer_fb", why), "draft2: layer not fused (%s) (tp rank %d)", why, _rank())
        fn = lambda: original(self, positions, hidden_states, forward_batch, residual, input_conv, **attn_kwargs)  # noqa: E731
    if _SPAN and lid in _SPAN_LAYERS:
        try:
            import sgl_nvidia_mega.muse_spark.msfp.mintail4.mintail4_plugin as mt4
            return mt4._spanned(f"d2L{lid}", fn)
        except ImportError:
            _log_once("nomt4", "draft2: D2_SPAN needs mintail4_plugin; no span")
    return fn()


# ------------------------------------------------------------------------------------------------ T2: shard top-16
def _topk_module(pdl=True, zero_eq=None, order=None):
    zero_eq = _TOPK_ZEROEQ if zero_eq is None else zero_eq
    order = _TOPK_ORDER if order is None else order
    key = (bool(pdl), bool(zero_eq), int(order))
    if key not in _st["tmod"]:
        from sglang.kernels.jit.utils import load_jit
        here = os.path.dirname(os.path.abspath(__file__))
        b = lambda v: "true" if v else "false"  # noqa: E731
        t = f"Topk16<{b(pdl)}, {b(zero_eq)}, {int(order)}>"
        _st["tmod"][key] = load_jit("draft2_topk16", b(pdl), b(zero_eq), str(int(order)),
                                    cuda_files=[os.path.join(here, "topk16.cuh")],
                                    cuda_wrappers=[("run", f"{t}::run")])
    return _st["tmod"][key]


def topk16(scores, mod=None):
    """[n, V] bf16 (unit column stride) -> (values bf16 [n, 16], ids int64 [n, 16]), sorted descending."""
    import torch
    n, v = scores.shape
    vals = torch.empty((n, 16), dtype=scores.dtype, device=scores.device)
    ids = torch.empty((n, 16), dtype=torch.int64, device=scores.device)
    (mod or _topk_module()).run(scores.data_ptr(), scores.stride(0), n, v, vals.data_ptr(), ids.data_ptr(),
                                torch.cuda.current_stream().cuda_stream)
    return vals, ids


def _topk_why(scores, k):
    import torch
    if k != 16:
        return "k"
    if not (scores.is_cuda and scores.dtype == torch.bfloat16 and scores.dim() == 2):
        return "dtype"
    n, v = scores.shape
    if not (512 <= v <= 16384 and scores.stride(1) == 1 and scores.data_ptr() % 2 == 0):
        return "shape"
    # FlashInfer 0.7.4 TopKDispatch, bf16 + deterministic: RadixTopKMultiCTA (single CTA per row at these widths,
    # the order topk16 reproduces) only while num_rows <= max_len / 256; above it FilteredTopK (another tie order)
    if n < 1 or n > v // 256:
        return "rows"
    return ""


# The shard top-k of the draft candidate path: ``sglang.srt.models.dflash.candidate_topk`` calls the module global
# ``radix_topk`` (dflash.py imports it from sglang.kernels.ops.sampling.topk). The former direct patch rebound only
# ``dflash.radix_topk``, so the target-side callers (speculative/dflash_utils, kernels/ops/speculative/
# dflash_sparse_verify, which import the same function) never saw topk16. HookRegistry propagates a hook on that name
# to every module holding the function, so the hook engages only inside candidate_topk (a depth counter set by the
# second hook) and is a plain pass-through (same arguments) everywhere else.
_TOPK_TARGET = "sglang.srt.models.dflash.radix_topk"
_CAND_TARGET = "sglang.srt.models.dflash.candidate_topk"


def _topk_wrapper(orig, scores, k, sorted=True):  # noqa: A002  (1207 radix_topk has sorted=True)
    if not sorted:  # 1207: radix_topk(..., sorted=False); topk16 only returns sorted rows
        _st["topk_fb"]["unsorted"] = _st["topk_fb"].get("unsorted", 0) + 1
        return orig(scores, k, sorted=False)
    why = _topk_why(scores, k)
    if why:
        _st["topk_fb"][why] = _st["topk_fb"].get(why, 0) + 1
        return orig(scores, k)
    _st["n_topk"] += 1
    return topk16(scores)


def _radix_topk_around(original, *args, **kwargs):
    """AROUND radix_topk: topk16 for candidate_topk's call once installed on this rank; else the stock call."""
    if _st["topk_on"] and _st["cand_depth"] > 0:
        return _topk_wrapper(original, *args, **kwargs)
    return original(*args, **kwargs)


def _candidate_topk_around(original, *args, **kwargs):
    _st["cand_depth"] += 1
    try:
        return original(*args, **kwargs)
    finally:
        _st["cand_depth"] -= 1


def _install_topk():
    """Engage topk16 for the draft candidate path's shard top-k (``dflash.candidate_topk``'s ``radix_topk`` call;
    the hooks are registered at register() and pass through until this sets ``_st["topk_on"]``). The target path
    never sees it."""
    import sys
    d = sys.modules.get("sglang.srt.models.dflash")
    if d is None or _st["topk_on"]:
        return
    # the order was pinned against FlashInfer 0.7.4's radix path (lab_topk.py): refuse anything else.
    # 1207 ships FlashInfer 0.7.5.post1: v0.7.4 -> v0.7.5.post1 changes include/flashinfer/topk.cuh by three added
    # barriers only; csrc/topk.cu and flashinfer/topk.py are unchanged, so the dispatch and the deterministic tie
    # order topk16 reproduces are the same (p1 1207 port's reading). Accept exactly these two versions.
    import flashinfer
    import sglang.kernels.ops.sampling.topk as st
    if st._flashinfer_top_k is None or flashinfer.__version__ not in ("0.7.4", "0.7.5.post1"):
        raise RuntimeError(f"radix_topk is not FlashInfer 0.7.4 / 0.7.5.post1 (flashinfer {flashinfer.__version__}, "
                           f"handle {st._flashinfer_top_k is not None})")
    if os.environ.get("FLASHINFER_TOPK_ALGO", "default") not in ("", "default", "multi_cta"):
        raise RuntimeError("FLASHINFER_TOPK_ALGO forces another top-k backend")
    import torch
    _topk_module()
    z = torch.zeros(1, 1024, dtype=torch.bfloat16, device="cuda")
    topk16(z)
    torch.cuda.synchronize()
    _st["topk_on"] = True
    logger.warning("draft2: topk16 installed on dflash.radix_topk (zero_eq %d order %d; tp rank %d)",
                   int(_TOPK_ZEROEQ), _TOPK_ORDER, _rank())


# ------------------------------------------------------------------------------------------------ init / logging
def _draft_init_around(original, self, *args, **kwargs):
    original(self, *args, **kwargs)
    if _TOPK:
        try:
            _install_topk()
        except Exception as e:  # noqa: BLE001  (local op, no collective: a rank that fails stays stock)
            logger.warning("draft2: topk16 NOT installed (%s: %s) (tp rank %d)", type(e).__name__, str(e)[-300:],
                           _rank())
    if not _ON:
        return
    import torch
    import torch.distributed as dist
    ok, err = 1, ""
    try:
        _prebuild()
    except Exception as e:  # noqa: BLE001
        ok, err = 0, f"{type(e).__name__}: {str(e)[-600:]}"
    tp = _tp()
    if tp.world_size > 1:
        flag = torch.tensor([ok], dtype=torch.int32, device="cpu")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.cpu_group)
        ok_all = int(flag.item())
    else:
        ok_all = ok
    _st["ok"] = bool(ok_all)
    if ok_all:
        logger.warning("draft2: d2bnd ready (grid %d early %d conv_mode %d check %d span %s; tp rank %d)", _GRID,
                       int(_EARLY), _CONV_MODE, int(_CHECK), sorted(_SPAN_LAYERS) if _SPAN else "-", _rank())
    else:
        logger.warning("draft2: d2bnd DISABLED on every rank (this rank: %s) (tp rank %d)", err or "peer failed",
                       _rank())


def _maybe_log():
    now = time.time()
    if now - _st["t_log"] < _LOG_S:
        return
    _st["t_log"] = now
    if _st["n_cap"]:
        _log_once(("cap", _st["n_cap"]), "draft2: d2bnd captured sites=%d (tp rank %d)", _st["n_cap"], _rank())
    if _rank() != 0:
        return
    chk = ""
    if _CHECK and _st["chk"] is not None:
        c = [int(x) for x in _st["chk"].tolist()]
        chk = f" check elems={c[0]} out_diff={c[1]} res_diff={c[2]}"
    tk = f" topk16_calls={_st['n_topk']} topk16_fb={dict(sorted(_st['topk_fb'].items()))}" if _TOPK else ""
    logger.warning("draft2 stats fused_calls=%d captured_sites=%d fallbacks=%s%s%s", _st["n_fused"], _st["n_cap"],
                   dict(sorted(_st["fb"].items())), chk, tk)


def _fbg_around(original, *args, **kwargs):
    res = original(*args, **kwargs)
    try:
        _maybe_log()
    except Exception as e:  # noqa: BLE001
        _log_once("logerr", "draft2: stats log failed: %r", e)
    return res


def register():
    if not (_ON or _SPAN or _TOPK):
        logger.info("draft2: D2B, D2_SPAN and D2T != 1, plugin inert")
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    if _ON or _SPAN:
        HookRegistry.register("sglang.srt.models.dflash.DFlashDecoderLayer.forward", _layer_around, HookType.AROUND)
    if _TOPK:
        HookRegistry.register(_TOPK_TARGET, _radix_topk_around, HookType.AROUND)
        HookRegistry.register(_CAND_TARGET, _candidate_topk_around, HookType.AROUND)
    if _ON or _TOPK:
        HookRegistry.register("sglang.srt.models.dflash.DFlashDraftModel.__init__", _draft_init_around,
                              HookType.AROUND)
        HookRegistry.register("sglang.srt.speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
                              _fbg_around, HookType.AROUND)
    logger.warning("draft2: hooks registered (D2B=%d grid=%d early=%d conv_mode=%d check=%d span=%s D2T=%d)", int(_ON),
                   _GRID, int(_EARLY), _CONV_MODE, int(_CHECK), sorted(_SPAN_LAYERS) if _SPAN else "-", int(_TOPK))
