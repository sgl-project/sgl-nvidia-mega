"""FMHA-4 SGLang plugin: FA4 (CuTe DSL) tile_n 64 / q_stage 4 prefill FMHA for the full-attention layers, page 64.

PKERN-3 (tree fmha7py_s = PKERN-2 fmha7py_f + this): FMHA4_SWA=1 also serves the sliding-window layers (window_left >= 0)
on FA4 (the alt copy fmha7_fa4 when FMHA7_ALT=2, else fmha4_fa4) at the same q4 / n64 / kv28 pin plus the CLC
scheduler (PIN_SWA; PKERN-3 lab at TP1 32k @P135k qh 128 W2048: 1.725 ms vs trtllm-gen 2.086, bitwise vs the non-CLC
launch). Window semantics as trtllm-gen: keys j with i - window_left <= j <= i (FA4 window_size = (window_left, 0),
bottom-right causal). s1 only (no split / tail plans), compiled at warm, JIT-guarded like s1. FMHA4_SWA unset = this
tree behaves exactly as fmha7py_f.
FMHA-6 tree: adds a split-KV plan for small grids and a wave-exact tail plan for large single-request grids.

Loaded through the ``sglang.srt.plugins`` entry point ``fmha4`` (dist-info next to this package); put the parent dir
on PYTHONPATH. Inert unless FMHA4=1.

What it does. Every FlashInfer ``trtllm_batch_context_with_kv_cache`` call (SGLang TRTLLMHAAttnBackend.forward_extend,
the plain and mixed-prefill extend paths) that is a causal full-attention FP8 call at head_dim 64 on an NHD page-64
pool goes to FMHA-3's q_stage-4 FA4 build instead (private copy ``fmha4_fa4``, renamed so it never shadows another
FA4). Everything else (SWA layers, verify/decode kernels, sinks, scaled V, page 128, graph capture, unseen compile
keys) calls the original kernel unchanged.

Plans (FMHA-6, host-only, once per forward per call shape; prefill_fmha.md sec 12). One CTA = 64 tokens x 8 q heads
over its whole KV; the host knows each request's extend and prefix length from the backend's forward metadata (AFTER
hook on init_forward_metadata), so the plan prices the CTA grid with an LPT wave model (0.766 us per KV block per
CTA, measured) plus the split cost (0.02 ms + 0.23 ns per row per split, measured):
  s1     the FMHA-4 call, unchanged (bitwise == FMHA-5 build).
  split  num_splits s in {2,3,4,6,8,12,16}, static per call (kv_stage 14, fp32 partials + FA4 combine): small grids
         (one partial wave of full-length CTAs, e.g. a 1024-token append at P150k) that FMHA-4 had to leave on
         trtllm-gen. Q2 (each split has its own running max for the e4m3 P scale; FP32 partials, so Q7 does not
         apply).
  tail   one request with a whole number of waves plus a partial one: launch A = the later tokens covering
         floor(CTAs/SMs) whole waves (the s1 kernel, rows bitwise == s1), launch B = the first tokens (the partial
         wave) split sB ways, so every SM finishes within a fraction of one CTA job. Removes the wave-quantization
         loss (C32k TP4: 13.47 waves -> 3.5%) and the per-layer finish jitter that the head A2A absorbs.
  A plan other than s1 must beat s1 by FMHA4_PLAN_MARGIN (0.02), and the call's s1 estimate must be >=
  FMHA4_PLAN_MIN_MS (0.5 ms; below it the FA4 host cost, 0.19 ms split / 0.45 ms tail per call, beats the GPU gain).
  served a call whose s1 estimate is under FMHA4_S1_MIN_MS (0.12 ms) stays on trtllm-gen: the FA4 s1 call costs
         0.14 ms of host vs ~0.07 for trtllm-gen, so tiny calls are host-bound (TP8 4x1024@P4096: 0.08 ms served,
         0.14 ms FA4 eager, kernel tie).
  With no host metadata for a call (shape mismatch), the plan is s1 + the FMHA-4 grid gate.

  FMHA4=1               turn it on (registry env).
  FMHA4_SPLIT=0         disable the split plan (default on in this tree).
  FMHA4_TAIL=0          disable the tail plan (default on in this tree).
  FMHA4_SPLIT_MAXMB=<n> cap on fp32 partial bytes per call (default 512).
  FMHA4_MIN_EFF=<f>     s1 engage gate: the FA4 CTA grid must run >= 10 waves or fill its last wave to >= f (default
                        0.7); smaller grids keep trtllm-gen unless a split plan applies.
  FMHA4_FORCE=1         bypass the grid gate (numerics coverage runs only, e.g. GSM8k with short prompts).
  FMHA4_REGS=s,c,o      register split (default 96,56,40, FMHA-3's measured q4 build).
  FMHA4_CTL=<file>      dev A/B only: the file's first byte '0' turns the swap off, '1' (or anything else) on, 's'
                        on with plans forced to s1 (FMHA-5 behaviour); re-read at most every 0.25 s. Unset = on.
  FMHA4_WARM=0          skip the startup compile (it then happens at the first eligible call).
  FMHA7_ALT=1           FMHA-7 dev A/B only: also load the private FA4 copy ``fmha7_fa4`` (an fa4x_o7 build, e.g. R2
                        pooled-S + tensor-core row sum); FMHA4_CTL byte '7' = on, with every s1 launch (s1 plans and
                        the tail plan's launch A) on fmha7_fa4; split launches stay on fmha4_fa4. Warmed at startup.
  FMHA7_ALT=2           PKERN-1 (12-03): the same, but fmha7_fa4 is the DEFAULT s1 path (no FMHA4_CTL needed). With
                        FMHA4_CTL set, byte '7' = alt, '1' = base fmha4_fa4 (same-server A/B), '0' = off, 's' = s1 base.
                        fmha7_fa4 here = FMHA-7 exact R2 (qg+prel+pool2+rsmma+rsum+nosum+noinf: S pooled over 2 TMEM
                        buffers, softmax row sum by one N=16 tensor-core MMA of the FP8 P that PV uses; Q2).

Numerics: not bitwise vs trtllm-gen (FA4 and trtllm-gen quantize P to FP8 differently and reduce in a different
order); same FP8 Q/K/V operands, FP32 softmax, exact hardware ex2, BF16 output. Q2 (notes/numerics.md row).

Hooks (no file overlay; disjoint from pfk2's forward_extend / _fused_fp8_qkv_kv_cache AROUNDs):
  AROUND  flashinfer.prefill.trtllm_batch_context_with_kv_cache         the swap (+ propagation to from-imports)
  AFTER   sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.__init__   startup JIT (target only)
  AFTER   ...TRTLLMHAAttnBackend.init_forward_metadata                  host extend/prefix lengths for the plan

The FA4 tile configs are pinned (s1 key + split key + combine key, compiled at startup): after the startup compile
any call that would need a new compile falls back to trtllm-gen and logs the key once, so the server never JITs while
serving.
"""
from __future__ import annotations

import bisect
import logging
import math
import os
import time

logger = logging.getLogger("fmha4_plugin")

PIN = dict(tile_n=64, q_stage=4, kv_stage=28, num_splits=1, use_2cta_instrs=False, use_s_ping_pong=False,
           use_clc_scheduler=False, is_static_persistent=False, pack_gqa=True, ex2_emu_freq=0, ex2_emu_start_frg=0)
KV_SPLIT = 14  # split path stages fp32 O without the sO/sQ overlap: kv_stage 28 needs 283,648 B > 232,448 B (SM103)
PIN_SPLIT = dict(PIN, kv_stage=KV_SPLIT)
PIN_SWA = dict(PIN, use_clc_scheduler=True)  # PKERN-3: SWA launches (persistent CLC; bitwise vs PIN in the lab)
_SWA = os.environ.get("FMHA4_SWA", "0") not in ("", "0")
_CUR = [PIN]
SPLITS = (2, 3, 4, 6, 8, 12, 16)  # combine key log_max_splits = 4 for every s <= 16 (hd 64: tile_m 16)
C_BLK_MS = 0.766e-3   # ms per KV block (64 keys) per CTA, 32 fits over TP4/TP8, P 50k-563k (s4 sweeps, +-3%)
OVH_A_MS, OVH_ROW_MS = 0.02, 0.23e-6  # split cost: fixed + per (token x q head) row per split (fp32 partial + combine)
TAIL_LAUNCH_MS = 0.01
_ALT_DEFAULT = os.environ.get("FMHA7_ALT", "0") == "2"  # PKERN-1: alt (R2) copy is the default s1 path
_ST = {"calls": 0, "engaged": 0, "fb": {}, "warm_s": None, "ctl_t": 0.0, "ctl_on": True, "ctl_s1": False,
       "jit_after_warm": 0, "plans": {"s1": 0, "split": 0, "tail": 0, "swa": 0}, "nometa": 0, "nowarm": 0,
       "swa_warm": False}
_WARM_QH = set()  # q-head counts whose split/tail kernels (the FA4 combine key carries num_head) were warmed
_META = {"ext": None, "pre": None, "dec": {}}
_FA = {}
_FA7 = {}
_GUARD = [False]
ENGAGE_EVERY = int(os.environ.get("FMHA4_ENGAGE_EVERY", "20000"))


def _on(name, default="1"):
    return os.environ.get(name, default) not in ("", "0")


class _NoJit(RuntimeError):
    pass


def _load():
    if _FA:
        return _FA
    os.environ.setdefault("FMHA4_REGS", "96,56,40")
    import sgl_nvidia_mega.muse_spark.msfp.fmha6.fmha4_fa4.cute.interface as fi
    import sgl_nvidia_mega.muse_spark.msfp.fmha6.fmha4_fa4.cute.config as fc
    sel0 = fi.select_fwd_config

    def sel(inputs):
        return fc.derive_fwd_config(sel0(inputs), inputs, **_CUR[0])

    fi.select_fwd_config = sel
    nc0 = fi._needs_compile

    def nc(cache, key):  # module global: guards the fwd and the combine compile caches
        r = nc0(cache, key)
        if r and _GUARD[0]:
            raise _NoJit(str(key)[:300])
        return r

    fi._needs_compile = nc
    _FA.update(fi=fi, fc=fc, fwd=fi._flash_attn_fwd)
    return _FA


def _load7():
    """FMHA-7: the alternative FA4 copy (same pin and JIT guard as _load)."""
    if _FA7:
        return _FA7
    _load()
    import sgl_nvidia_mega.muse_spark.msfp.fmha6.fmha7_fa4.cute.interface as fi
    import sgl_nvidia_mega.muse_spark.msfp.fmha6.fmha7_fa4.cute.config as fc
    sel0 = fi.select_fwd_config

    def sel(inputs):
        return fc.derive_fwd_config(sel0(inputs), inputs, **_CUR[0])

    fi.select_fwd_config = sel
    nc0 = fi._needs_compile

    def nc(cache, key):
        r = nc0(cache, key)
        if r and _GUARD[0]:
            raise _NoJit("fmha7 " + str(key)[:300])
        return r

    fi._needs_compile = nc
    _FA7.update(fi=fi, fc=fc, fwd=fi._flash_attn_fwd)
    return _FA7


def ncompiled():
    if not _FA:
        return 0
    fi = _FA["fi"]
    n7 = len(_FA7["fi"]._flash_attn_fwd.compile_cache.cache) if _FA7 else 0
    return len(fi._flash_attn_fwd.compile_cache.cache) + len(fi._flash_attn_fwd_combine.compile_cache.cache) + n7


def _fb(why):
    d = _ST["fb"]
    d[why] = d.get(why, 0) + 1
    if d[why] == 1:
        logger.warning("FMHA-4 fmha4: fallback to trtllm-gen (%s)", why)


def _ctl_on():
    p = os.environ.get("FMHA4_CTL")
    if not p:
        _ST["ctl_alt"] = _ALT_DEFAULT
        return True
    t = time.monotonic()
    if t - _ST["ctl_t"] > 0.25:
        _ST["ctl_t"] = t
        try:
            with open(p, "rb") as f:
                b = f.read(1)
            _ST["ctl_on"] = b != b"0"
            _ST["ctl_s1"] = b == b"s"
            _ST["ctl_alt"] = (b == b"7" and _on("FMHA7_ALT", "0")) or (_ALT_DEFAULT and b not in (b"1", b"s", b"0"))
        except OSError:
            _ST["ctl_on"], _ST["ctl_s1"], _ST["ctl_alt"] = True, False, _ALT_DEFAULT
    return _ST["ctl_on"]


def _fwd_swa(query, k4, v4, cq, max_q, seq_lens, block_tables, softmax_scale, out, wl):
    """PKERN-3: windowed causal FA4 (keys i - wl .. i), PIN_SWA, alt copy when FMHA7_ALT=2."""
    fa = _load7() if _on("FMHA7_ALT", "0") else _load()
    _CUR[0] = PIN_SWA
    try:
        o, *_ = fa["fwd"](query, k4, v4, cu_seqlens_q=cq, max_seqlen_q=int(max_q), seqused_k=seq_lens,
                          page_table=block_tables, softmax_scale=float(softmax_scale), causal=True,
                          window_size_left=int(wl), window_size_right=0, out=out)
    finally:
        _CUR[0] = PIN
    return o


def _fwd(query, k4, v4, cq, max_q, seq_lens, block_tables, softmax_scale, out, s):
    fa = _load()
    if s == 1:
        if _ST.get("ctl_alt"):
            fa = _load7()
            _ST["alt_s1"] = _ST.get("alt_s1", 0) + 1
        _CUR[0] = PIN
        o, *_ = fa["fwd"](query, k4, v4, cu_seqlens_q=cq, max_seqlen_q=int(max_q), seqused_k=seq_lens,
                          page_table=block_tables, softmax_scale=float(softmax_scale), causal=True, out=out)
        return o
    _CUR[0] = dict(PIN_SPLIT, num_splits=int(s))
    try:
        o, *_ = fa["fwd"](query, k4, v4, cu_seqlens_q=cq, max_seqlen_q=int(max_q), seqused_k=seq_lens,
                          page_table=block_tables, softmax_scale=float(softmax_scale), causal=True, out=out,
                          disable_scheduler_metadata=True)  # static split count for every request
    finally:
        _CUR[0] = PIN
    return o


def fa4_context(query, kv_cache, block_tables, seq_lens, max_q_len, cum_seq_lens_q, softmax_scale, out=None,
                plan=("s1", None)):
    """FA4 q4 on the served layout: query [T, Hq, 64] FP8, kv_cache = HND views of an NHD slot-major pool.
    plan: ("s1", None) | ("split", s) | ("tail", (tB tokens, sB)) (tail: one request only)."""
    import torch
    k, v = kv_cache
    k4, v4 = k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
    kind, arg = plan
    if kind == "swa":
        return _fwd_swa(query, k4, v4, cum_seq_lens_q, max_q_len, seq_lens, block_tables, softmax_scale, out, arg)
    if kind == "s1":
        return _fwd(query, k4, v4, cum_seq_lens_q, max_q_len, seq_lens, block_tables, softmax_scale, out, 1)
    if kind == "split":
        return _fwd(query, k4, v4, cum_seq_lens_q, max_q_len, seq_lens, block_tables, softmax_scale, out, arg)
    tB, sB = arg
    T = int(query.shape[0])
    if out is None:
        out = torch.empty(query.shape, dtype=torch.bfloat16, device=query.device)
    # causal is bottom-right aligned in FA4, so a token range [a, b) of the chunk is the same attention as a call
    # with those queries and seqused_k = seq_len - (T - b): A = [tB, T) with the full KV, B = [0, tB).
    _fwd(query[tB:], k4, v4, torch.clamp(cum_seq_lens_q - tB, min=0), T - tB, seq_lens, block_tables, softmax_scale,
         out[tB:], 1)
    _fwd(query[:tB], k4, v4, torch.clamp(cum_seq_lens_q, max=tB), tB, seq_lens - (T - tB), block_tables,
         softmax_scale, out[:tB], sB)
    return out


# ---- plan (host only) ----------------------------------------------------------------------------------------------
_SMS = []


def _sms():
    if not _SMS:
        import torch
        _SMS.append(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    return _SMS[0]


def _makespan(groups, s, sms):
    """LPT list schedule of equal pieces: groups = [(KV blocks per CTA, CTAs)], each CTA cut into s pieces. Returns
    the max SM load in KV blocks. Levels = sorted [(load, SMs)], so the cost is ~waves x groups, not CTAs."""
    lv = [(0.0, sms)]
    for L, c in sorted(((L / s, c * s) for L, c in groups), reverse=True):
        while c > 0:
            load, k = lv.pop(0)
            take = min(k, c)
            if take < k:
                lv.insert(0, (load, k - take))
            nl = load + L
            i = bisect.bisect_left(lv, (nl, 0))
            if i < len(lv) and abs(lv[i][0] - nl) < 1e-6:
                lv[i] = (lv[i][0], lv[i][1] + take)
            else:
                lv.insert(i, (nl, take))
            c -= take
    return lv[-1][0]


def _groups(qs, ps, kvh, lo=0, hi=None, bins=8):
    """CTA groups [(KV blocks, count)] for requests (extend q_i, prefix p_i); tiles of 64 tokens, causal: tile j of a
    request reads p_i + 64 (j + 1) keys. Tiles are binned (<= bins per request) so cold-prefill triangles keep their
    spread. lo/hi: tile range (one request only; the tail plan)."""
    g = []
    for q, p in zip(qs, ps):
        m = -(-q // 64)
        a, b = (lo, m if hi is None else hi)
        if b <= a:
            continue
        nb = min(bins, b - a)
        for i in range(nb):
            j0 = a + (b - a) * i // nb
            j1 = a + (b - a) * (i + 1) // nb
            if j1 > j0:
                jc = (j0 + j1) / 2
                g.append(((p + min(q, 64 * (jc + 1))) / 64.0 + 1, (j1 - j0) * kvh))
    return g


def plan_for(qs, ps, qh, kvh, sms=None, split=True, tail=True, margin=None, maxmb=None):
    """Return (plan, est) with plan ("s1", None) | ("split", s) | ("tail", (tB, sB)), est = {name: ms}."""
    sms = sms or _sms()
    margin = float(os.environ.get("FMHA4_PLAN_MARGIN", "0.02")) if margin is None else margin
    maxb = float(os.environ.get("FMHA4_SPLIT_MAXMB", "512")) * 1e6 if maxmb is None else maxmb * 1e6
    # host floor: the FA4 split/tail call costs 0.19/0.45 ms of host per call (eager), so a call whose unsplit FA4
    # estimate is under FMHA4_PLAN_MIN_MS keeps the FMHA-5 behaviour (s1 + grid gate, i.e. mostly trtllm-gen)
    min_ms = float(os.environ.get("FMHA4_PLAN_MIN_MS", "0.5"))
    T = sum(qs)
    g = _groups(qs, ps, kvh)
    t1 = C_BLK_MS * _makespan(g, 1, sms)
    est = {"s1": t1}
    best = (t1, ("s1", None))
    if split:
        for s in SPLITS:
            if s * T * qh * 64 * 4 > maxb:
                break
            t = C_BLK_MS * _makespan(g, s, sms) + OVH_A_MS + OVH_ROW_MS * T * qh * s
            est[f"split{s}"] = t
            if t < best[0]:
                best = (t, ("split", s))
    if tail and len(qs) == 1 and sms % kvh == 0:
        q, p = qs[0], ps[0]
        m = -(-q // 64)
        n = m * kvh
        wa = n // sms
        if wa >= 1 and n % sms:
            tiles_b = m - wa * (sms // kvh)
            ga = _groups(qs, ps, kvh, lo=tiles_b)
            gb = _groups(qs, ps, kvh, lo=0, hi=tiles_b)
            ta = C_BLK_MS * _makespan(ga, 1, sms)
            tb_rows = tiles_b * 64 * qh
            for s in SPLITS:
                if s * tb_rows * 64 * 4 > maxb:
                    break
                t = ta + C_BLK_MS * _makespan(gb, s, sms) + OVH_A_MS + OVH_ROW_MS * tb_rows * s + TAIL_LAUNCH_MS
                est[f"tail{s}"] = t
                if t < best[0]:
                    best = (t, ("tail", (tiles_b * 64, s)))
    if best[1][0] != "s1" and (best[0] > t1 * (1 - margin) or t1 < min_ms):
        best = (t1, ("s1", None))
    if best[1][0] == "s1" and t1 < float(os.environ.get("FMHA4_S1_MIN_MS", "0.12")):
        best = (t1, ("served", None))
    return best[1], est


def _meta_after(result, self, forward_batch, *args, **kwargs):
    try:
        _META["dec"] = {}
        ext = getattr(forward_batch, "extend_seq_lens_cpu", None)
        pre = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if ext is not None and pre is not None and len(ext) == len(pre):
            _META["ext"], _META["pre"] = [int(x) for x in ext], [int(x) for x in pre]
        else:
            _META["ext"] = _META["pre"] = None
    except Exception:
        _META["ext"] = _META["pre"] = None
    return result


def set_meta(ext, pre):
    """Bench/test entry: what the init_forward_metadata hook records for one forward."""
    _META.update(ext=list(ext), pre=list(pre), dec={})


def _plan_call(T, B, qh, kvh):
    if _ST["ctl_s1"] or not (_on("FMHA4_SPLIT") or _on("FMHA4_TAIL")):
        return None
    key = (T, B, qh, kvh)
    d = _META["dec"]
    if key in d:
        return d[key]
    ext, pre = _META["ext"], _META["pre"]
    r = None
    if ext is not None and B <= len(ext) and sum(ext[:B]) == T:  # mixed prefill: extend rows come first
        r = plan_for(ext[:B], pre[:B], qh, kvh, split=_on("FMHA4_SPLIT"), tail=_on("FMHA4_TAIL"))[0]
    else:
        _ST["nometa"] += 1
    d[key] = r
    return r


def _eligible(kw):
    """Return (None, plan) when the call goes to FA4, else (reason, None)."""
    import torch
    q = kw.get("query")
    kv = kw.get("kv_cache")
    if q is None or not isinstance(kv, (tuple, list)) or len(kv) != 2:
        return "args", None
    if q.dtype != torch.float8_e4m3fn or q.dim() != 3 or q.shape[-1] != 64:
        return "q dtype/shape", None
    wl = kw.get("window_left", -1)
    swa = wl not in (-1, None)
    if swa and not (_SWA and _ST["swa_warm"]):  # SWA layers (46 of 62): cheapest reject first
        return "window", None
    k, v = kv
    if kw.get("cum_seq_lens_q") is None or kw.get("block_tables") is None or kw.get("seq_lens") is None:
        return "metadata", None
    T, B, qh, kvh = int(q.shape[0]), int(kw["cum_seq_lens_q"].shape[0]) - 1, int(q.shape[1]), int(k.shape[1])
    if swa:  # PKERN-3: s1-only windowed path (same grid gate and layout / dtype checks as s1)
        if int(wl) < 0:
            return "window", None
        plan = ("swa", int(wl))
        if not _FORCE and not _grid_ok(T, B, qh, kvh):
            return "small grid (swa)", None
    else:
        plan = _plan_call(T, B, qh, kvh)
    if plan is not None and plan[0] == "swa":
        pass
    elif plan is not None and plan[0] in ("split", "tail") and _GUARD[0] and qh not in _WARM_QH:
        # the combine kernel for this head count was not compiled at startup: a split/tail call would raise the JIT
        # guard after its forward launches already ran (then trtllm-gen reruns the call), so keep s1 + grid gate
        _ST["nowarm"] += 1
        if _ST["nowarm"] == 1:
            logger.warning("FMHA-4 fmha4: split/tail not warmed for %d q heads (warmed %s): plans fall back to s1",
                           qh, sorted(_WARM_QH))
        plan = None
    if plan is not None and plan[0] == "served" and not _FORCE:
        return "small call", None
    if plan is not None and plan[0] == "swa":
        pass
    elif plan is None or plan[0] in ("s1", "served"):
        if not _FORCE and not _grid_ok(T, B, qh, kvh):
            return "small grid", None
        plan = ("s1", None)
    if k.dtype != torch.float8_e4m3fn or v.dtype != torch.float8_e4m3fn or k.dim() != 4 or k.shape[2] != 64:
        return "kv dtype/page", None
    if not (k.permute(0, 2, 1, 3).is_contiguous() and v.permute(0, 2, 1, 3).is_contiguous()):
        return "kv layout (not NHD slot-major)", None
    if not kw.get("causal", True):
        return "non-causal", None
    if kw.get("sinks") is not None or kw.get("kv_cache_sf") is not None:
        return "sinks/kv_sf", None
    if kw.get("skip_softmax_threshold_scale_factor") not in (None, 0, 0.0):
        return "skip-softmax", None
    b1, b2 = kw.get("bmm1_scale"), kw.get("bmm2_scale", 1.0)
    if not isinstance(b1, (float, int)) or not isinstance(b2, (float, int)) or float(b2) != 1.0:
        return "scales", None
    od = kw.get("out_dtype")
    o = kw.get("out")
    if (od is not None and od != torch.bfloat16) or (o is not None and o.dtype != torch.bfloat16):
        return "out dtype", None
    if torch.cuda.is_current_stream_capturing():
        return "graph capture", None
    return None, plan


_FORCE = os.environ.get("FMHA4_FORCE", "0") not in ("", "0")


def _grid_ok(T, B, qh, kvh):
    """FA4 q4 s1: one CTA = 512 packed rows (64 tokens x 8 heads at GQA 8) over the whole KV, so a small grid runs
    one partial wave of full-length CTAs while trtllm-gen splits KV. Engage s1 only when the CTA grid fills the GPU:
    >= 10 waves, or last-wave efficiency >= FMHA4_MIN_EFF (0.7). Host-only (T tokens, B requests)."""
    sms = _sms()
    rows = 512 // max(1, qh // max(1, kvh))
    ctas = (-(-T // rows) if B <= 1 else T / rows + B / 2) * kvh
    waves = -(-int(ctas) // sms)
    return waves >= 10 or ctas / (waves * sms) >= float(os.environ.get("FMHA4_MIN_EFF", "0.7"))


_NAMES = ("query", "kv_cache", "workspace_buffer", "block_tables", "seq_lens", "max_q_len", "max_kv_len",
          "bmm1_scale", "bmm2_scale", "batch_size", "cum_seq_lens_q", "cum_seq_lens_kv")


def _around(original, *args, **kwargs):
    _ST["calls"] += 1
    kw = dict(zip(_NAMES, args))
    kw.update(kwargs)
    why, plan = _eligible(kw) if _ctl_on() else ("ctl off", None)
    if why is None:
        nc0 = ncompiled() if _GUARD[0] and plan[0] != "s1" else -1
        try:
            o = fa4_context(kw["query"], kw["kv_cache"], kw["block_tables"], kw["seq_lens"], kw["max_q_len"],
                            kw["cum_seq_lens_q"], kw["bmm1_scale"], out=kw.get("out"), plan=plan)
        except _NoJit as e:
            _ST["jit_after_warm"] += 1
            why = f"unseen compile key {e}"
        except Exception as e:  # validation errors raise before any launch
            why = f"{type(e).__name__}: {str(e)[:200]}"
        else:
            if nc0 >= 0 and ncompiled() != nc0:
                _ST["jit_after_warm"] += 1
                logger.warning("FMHA-4 fmha4: JIT after warm on plan %s (unguarded compile cache)", plan)
            _ST["engaged"] += 1
            _ST["plans"][plan[0]] += 1
            n = _ST["engaged"]
            if n == 1 or n % ENGAGE_EVERY == 0:
                q = kw["query"]
                logger.warning("FMHA-4 fmha4: engaged on %d of %d context calls (tokens %d, reqs %d, max_q %d, "
                               "heads %d/%d, page 64, warm %.1fs; plans %s, no-meta %d, no-warm %d, plan %s; alt_s1 %d)", n, _ST["calls"],
                               q.shape[0], int(kw["cum_seq_lens_q"].shape[0]) - 1, int(kw["max_q_len"]), q.shape[1],
                               kw["kv_cache"][0].shape[1], _ST["warm_s"] or -1.0, _ST["plans"], _ST["nometa"], _ST["nowarm"], plan,
                               _ST.get("alt_s1", 0))
            return o
    _fb(why)
    return original(*args, **kwargs)


def warm(device=None, heads=((8, 1),)):
    """Compile the pinned kernels once (tiny real calls per head ratio: s1, split, tail), then forbid further JIT."""
    import torch
    t0 = time.time()
    _load()
    dev = device or torch.device("cuda", torch.cuda.current_device())
    split = _on("FMHA4_SPLIT") or _on("FMHA4_TAIL")
    for qh, kvh in heads:
        P, C, page = 1024, 512, 64
        npg = (P + C) // page
        kb = torch.zeros((npg * page, kvh, 64), dtype=torch.float8_e4m3fn, device=dev)
        vb = torch.zeros_like(kb)
        k = kb.view(npg, page, kvh, 64).permute(0, 2, 1, 3)
        v = vb.view(npg, page, kvh, 64).permute(0, 2, 1, 3)
        q = torch.zeros((C, qh, 64), dtype=torch.float8_e4m3fn, device=dev)
        bt = torch.arange(npg, dtype=torch.int32, device=dev).view(1, npg)
        for nreq in (1, 2):  # nreq 2 exercises the multi-request varlen path; must hit the same key
            c1 = C // nreq
            cq = torch.arange(nreq + 1, dtype=torch.int32, device=dev) * c1
            sl = torch.full((nreq,), P + c1, dtype=torch.int32, device=dev)
            btn = bt.expand(nreq, npg).contiguous()
            fa4_context(q, (k, v), btn, sl, c1, cq, 0.125)
            if split:
                for s in (2, SPLITS[-1]):
                    fa4_context(q, (k, v), btn, sl, c1, cq, 0.125, plan=("split", s))
        if split:
            cq = torch.tensor([0, C], dtype=torch.int32, device=dev)
            sl = torch.full((1,), P + C, dtype=torch.int32, device=dev)
            fa4_context(q, (k, v), bt, sl, C, cq, 0.125, plan=("tail", (128, 2)))
            _WARM_QH.add(qh)
        torch.cuda.synchronize(dev)
        del kb, vb, q
    if _on("FMHA7_ALT", "0"):  # FMHA-7: compile the alternative copy's s1 key (both varlen paths)
        alt0 = _ST.get("ctl_alt", False)
        _ST["ctl_alt"] = True
        try:
            for qh, kvh in heads:
                P, C, page = 1024, 512, 64
                npg = (P + C) // page
                kb = torch.zeros((npg * page, kvh, 64), dtype=torch.float8_e4m3fn, device=dev)
                k = kb.view(npg, page, kvh, 64).permute(0, 2, 1, 3)
                q = torch.zeros((C, qh, 64), dtype=torch.float8_e4m3fn, device=dev)
                bt = torch.arange(npg, dtype=torch.int32, device=dev).view(1, npg)
                for nreq in (1, 2):
                    c1 = C // nreq
                    cq = torch.arange(nreq + 1, dtype=torch.int32, device=dev) * c1
                    sl = torch.full((nreq,), P + c1, dtype=torch.int32, device=dev)
                    fa4_context(q, (k, k), bt.expand(nreq, npg).contiguous(), sl, c1, cq, 0.125)
                torch.cuda.synchronize(dev)
                del kb, q
        finally:
            _ST["ctl_alt"] = alt0
        logger.warning("FMHA-7 fmha4: alt FA4 copy fmha7_fa4 warmed (%d alt kernels)",
                       len(_FA7["fi"]._flash_attn_fwd.compile_cache.cache) if _FA7 else -1)
    if _SWA:  # PKERN-3: compile the windowed PIN_SWA key (both varlen paths) on the copy that serves it
        for qh, kvh in heads:
            P, C, page = 1024, 512, 64
            npg = (P + C) // page
            kb = torch.zeros((npg * page, kvh, 64), dtype=torch.float8_e4m3fn, device=dev)
            k = kb.view(npg, page, kvh, 64).permute(0, 2, 1, 3)
            q = torch.zeros((C, qh, 64), dtype=torch.float8_e4m3fn, device=dev)
            bt = torch.arange(npg, dtype=torch.int32, device=dev).view(1, npg)
            for nreq in (1, 2):
                c1 = C // nreq
                cq = torch.arange(nreq + 1, dtype=torch.int32, device=dev) * c1
                sl = torch.full((nreq,), P + c1, dtype=torch.int32, device=dev)
                fa4_context(q, (k, k), bt.expand(nreq, npg).contiguous(), sl, c1, cq, 0.125, plan=("swa", 2047))
            torch.cuda.synchronize(dev)
            del kb, q
        _ST["swa_warm"] = True
        logger.warning("FMHA-PK3 fmha4: SWA FA4 warmed (%s copy, pin %s)",
                       "fmha7_fa4" if _on("FMHA7_ALT", "0") else "fmha4_fa4", PIN_SWA)
    _ST["warm_s"] = time.time() - t0
    _GUARD[0] = os.environ.get("FMHA4_JIT_GUARD", "1") != "0"
    logger.warning("FMHA-4 fmha4: startup JIT done in %.1fs (%d kernels; guard %s; pin %s; regs %s; split %s tail %s "
                   "kv_stage %d; heads %s)", _ST["warm_s"], ncompiled(), _GUARD[0], PIN, os.environ.get("FMHA4_REGS"),
                   _on("FMHA4_SPLIT"), _on("FMHA4_TAIL"), KV_SPLIT, list(heads))


def _backend_heads(be, model_runner):
    """Per-rank (q heads, kv heads) of this attention backend. The FA4 forward key depends only on the GQA ratio, but
    the split combine key carries num_head, so warming with the wrong head count leaves every split/tail call cold.
    Unknown -> warm every GQA-8 head count a TP 1..8 rank of Muse Spark can see."""
    qh = next((int(getattr(be, a)) for a in ("num_q_heads", "num_qo_heads", "num_heads", "num_attention_heads")
               if isinstance(getattr(be, a, None), int)), None)
    kvh = next((int(getattr(be, a)) for a in ("num_kv_heads", "num_key_value_heads")
                if isinstance(getattr(be, a, None), int)), None)
    if qh and kvh and qh % kvh == 0:
        return ((qh, kvh),)
    return ((64, 8), (32, 4), (16, 2), (8, 1))


def _backend_init_after(result, self, model_runner, *args, **kwargs):
    try:
        if _ST["warm_s"] is not None or os.environ.get("FMHA4_WARM", "1") == "0":
            return result
        if getattr(model_runner, "is_draft_worker", False):
            return result
        import torch
        if self.data_type != torch.float8_e4m3fn or self.page_size != 64:
            logger.warning("FMHA-4 fmha4: not warming (kv %s, page %s): every call keeps trtllm-gen",
                           self.data_type, self.page_size)
            return result
        warm(self.device, heads=_backend_heads(self, model_runner))
    except Exception as e:  # never break server start; calls then fall back or JIT at first use
        logger.warning("FMHA-4 fmha4: startup JIT failed (%s: %s)", type(e).__name__, str(e)[:300])
    return result


def register():
    if os.environ.get("FMHA4", "0") in ("", "0"):
        logger.warning("FMHA-4 fmha4 plugin loaded: off (FMHA4 unset)")
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    HookRegistry.register("flashinfer.prefill.trtllm_batch_context_with_kv_cache", _around, HookType.AROUND)
    HookRegistry.register("sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.__init__",
                          _backend_init_after, HookType.AFTER)
    if _on("FMHA4_SPLIT") or _on("FMHA4_TAIL"):
        HookRegistry.register("sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend."
                              "init_forward_metadata", _meta_after, HookType.AFTER)
    logger.warning("FMHA-4 fmha4 plugin loaded: FA4 q4 prefill FMHA (min_eff %s, force %s, ctl %s; FMHA-6 split %s "
                   "tail %s margin %s)", os.environ.get("FMHA4_MIN_EFF", "0.7"), _FORCE,
                   os.environ.get("FMHA4_CTL") or "none", _on("FMHA4_SPLIT"), _on("FMHA4_TAIL"),
                   os.environ.get("FMHA4_PLAN_MARGIN", "0.02"))
    if _SWA:
        logger.warning("FMHA-PK3 fmha4: SWA layers on FA4 requested (FMHA4_SWA=1; engages after warm)")
