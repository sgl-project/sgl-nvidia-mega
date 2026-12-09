# SPDX-License-Identifier: Apache-2.0
# Derived from sgl-nvidia-mega ops/full_attn_wide.py (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).
"""DATTN-4 fawxm v3e (v3d + merge v3 register-capped codes "v3r1m3" / "v3r1m4" (64 / 80 + rows: >= 3 / 4 blocks per
SM), the v3 round loop made warp-uniform (v3c hang fix), and the merge v3 / preKV engage lines once per (env, code, reqs,
capturing) and never from preload (per-twin, per-count mab proof)). v3d (v3c + preKV: FAWX_PREKV=1 / FAWX_PREKV_REQS (default 2,3,4) / FAWX_PRELOAD_PREKV; the PDL main
issues the page lists and the first ring stages of old-key K/V tiles before griddepcontrol.wait; skeleton bit 6; bitwise
equal outputs; engage lines "ATTN-1 fawx: preKV engaged (FAWX_PREKV=1) ..." / "... preKV skipped ..."). v3c (v3b + merge v3 lane-distributed (m, l), constant record stride at NG 1; same bits as v3a); v3b = v3a + merge v3w; v3a = v2d1 + merge v3 (P-split reduce, full_attn_wide_merge3_kernel; Q2 accumulation reorder of the merge
only, main kernel unchanged). Selected per call by FAWX_MERGE: "v3" (2 rows/block, 256 threads; code 18), "v3r1" / "v3r4"
(1 / 4 rows per block; 17 / 20), suffix "t" = 512 threads (e.g. "v3t" = 34), or "auto3" (= the FAWX_MERGE3 code, default
"v3", at <= FAWX_MERGE_MAXB requests; merge 0 above). FAWX_MERGE unset / "auto" / an integer: v2d1 behaviour bit for bit.
Engage lines (once per process, log only): "ATTN-1 fawx: merge v3 engaged (FAWX_MERGE=<v>) code <c> ..." at the first call
that runs a v3 merge, "ATTN-1 fawx: merge v3 skipped (FAWX_MERGE=<v>) ..." at the first call that asked for v3 and fell back
(capture of a module never built outside capture -> merge v2). Preload adds the FAWX_MERGE / FAWX_MERGE3 code(s) to the default
merge list (FAWX_PRELOAD_MERGES, when set, is used as given). v3b: + merge v3w ("v3w[r<rows>][q]", codes 48 + rows [+ 4 at
128 threads]; warp per subset, low registers so blocks co-reside with the main kernel) and a per-count FAWX_MERGE3 map
("2:v3,3:v3w,4:v3wr2"; counts not in it take the served auto merge).
DATTN-3 fawxm v2d1 = v2d + log only (VELOCITY-10 / lead 12-04 00:2x stackgate ask; fawxm.cuh byte-identical): one
logger.warning per process at the first gated call that takes L2f ("ATTN-1 fawx: L2f engaged (FAWX_L2F=<v>) ...") and one
at the first gated call with FAWX_L2F set where L2f is not taken ("ATTN-1 fawx: L2f skipped (FAWX_L2F=<v>) <reason> ...").
DATTN-3 fawxm v2d (L2f: FAWX_L2F / FAWX_L2F_REQS / FAWX_PRELOAD_L2F, gated calls only; unset = v2c bit for bit) on
DATTN-2 fawxm (v2c: + L2d gate slot arm_gate / take_gate, FAWX_PRELOAD_GATE) = ATTN-2 fawx2 (plugins/fawx2 fawx.py 1b9bb7bc / fawx.cuh 0267e31f) + merge v2 (namespace dattn2fm, JIT
dattn2_fawxm; see _merge_for).  ATTN-2 fawx (page 64 + 128; ATTN-1 served build = page 128 only, namespace attn1fx): full_attn_wide extended to any KV-head count that is a multiple of the kernel's head group.

Same kernel as sgl-nvidia-mega ``ops.full_attn_wide`` (persistent, one block per SM, summed key range split evenly,
tcgen05 kind::f8f6f4, e4m3 Q/K/V, e4m3 P x448, fp32 accumulation, bf16 out; page 128; <= 256 requests), plus head-group
lanes: with Hkv KV heads per rank and ``group`` heads per block (2 or 4), the grid is split into NG = Hkv / group lanes;
block b serves heads [grp*group, +group) of lane-block b // NG, grp = b % NG. Every lane splits the summed key range over
its blocks / NG blocks. At Hkv = group this is bit-identical to full_attn_wide (NG = 1).

usage: make_runner(batch) -> fn (crawl.Batch at page 128), or full_attn_wide(q, k_pool, v_pool, page_table, seq_lens, ...)
"""
from __future__ import annotations

import functools
import logging
import os
from pathlib import Path

import torch

_CSRC = Path(os.environ.get("FAWXM_CSRC", str(Path(__file__).resolve().parent / "fawxm.cuh")))
# DATTN-2 merge v2: FAWX_MERGE (read per call) = 0 earlier merge kernel, k in {1, 2, 4, 8} = merge v2 with k rows per
# block (every output bit equal to merge 0), "auto" (default) = merge v2 (2 rows per block) at <= FAWX_MERGE_MAXB (4)
# requests, merge 0 above (lab fm_test 12-03: v2 -3..-9 us/layer at B2-4 incl. skewed rows, +1.7..+7 us at B8-16, where
# its whole-range staging buffer costs a second wave of blocks).
def _v3_code(raw: str) -> int:
    """DATTN-4 merge v3 code: "v3[r<rows>][t]" -> 16 + rows (256 threads) or 32 + rows (512 threads; suffix t);
    "v3w[r<rows>][q]" (v3w: warp per subset, low registers) -> 48 + rows (1, 2; default 1) + 4 at 128 threads (suffix q)."""
    if raw.startswith("v3") and raw[-2:] in ("m3", "m4"):  # v3d: "v3[r<rows>]m3" / "m4": 256 threads, >= 3 / 4 blocks per SM
        body = raw[2:-2]
        rows = int(body[1:]) if body.startswith("r") else 2
        if rows not in (1, 2):
            raise ValueError(f"merge v3 capped rows per block {rows}: 1 or 2")
        return (64 if raw.endswith("m3") else 80) + rows
    if raw.startswith("v3w"):
        body = raw[3:]
        q = 4 if body.endswith("q") else 0
        body = body[:-1] if q else body
        rows = int(body[1:]) if body.startswith("r") else 1
        if rows not in (1, 2):
            raise ValueError(f"merge v3w rows per block {rows}: 1 or 2")
        return 48 + rows + q
    body = raw[2:]
    thr = 32 if body.endswith("t") else 16
    body = body[:-1] if body.endswith("t") else body
    rows = int(body[1:]) if body.startswith("r") else 2
    if rows not in (1, 2, 4):
        raise ValueError(f"merge v3 rows per block {rows}: 1, 2 or 4")
    return thr + rows


def _merge3_name(reqs: int) -> str:
    """auto3: FAWX_MERGE3 = one v3 name for every request count <= FAWX_MERGE_MAXB (default "v3"), or a per-count map
    "2:v3,3:v3w,4:v3wr2" (counts not in the map: the served auto merge). "" = served auto."""
    m3 = os.environ.get("FAWX_MERGE3", "v3").strip()
    if ":" in m3:
        for kv in m3.split(","):
            k, _, v = kv.partition(":")
            if k.strip() and int(k) == reqs:
                return v.strip()
        return ""
    return m3 if reqs <= int(os.environ.get("FAWX_MERGE_MAXB", "4")) else ""


def _merge_for(reqs: int, merge=None) -> int:
    if merge is not None:
        return int(merge)
    raw = os.environ.get("FAWX_MERGE", "auto").strip()
    if raw.startswith("v3"):
        return _v3_code(raw)
    if raw == "auto3":
        m3 = _merge3_name(reqs)
        if m3:
            return _v3_code(m3)
        raw = "auto"
    if raw.startswith("fused"):  # "fused" (bitwise chain) or "fused4" / "fused8" (segmented chain, Q2 reorder)
        return -int(raw[5:] or 1)
    if raw == "auto":
        return 2 if reqs <= int(os.environ.get("FAWX_MERGE_MAXB", "4")) else 0
    return int(raw)


MERGES_PRELOAD = (0, 2)


def _merge_eff(reqs: int, merge, use_gate: bool, hkv: int) -> int:
    """The merge variant actually built: the fused merge (-1) has no norm + gate and no parity (kvh 1) variant -> v2."""
    mg = _merge_for(reqs, merge)
    return 2 if mg < 0 and (use_gate or hkv == 1) else mg

TOKENS_PER_REQUEST = 8
HEAD_DIM = 64
Q_PER_KV = 8
PAGE = 128  # default page size (ATTN-2: 64 also supported)
PAGES = (64, 128)
REC_FLOATS = 68
ROWS = 64
MAX_REQUESTS = 256
COUNTERS = 16 * MAX_REQUESTS  # fused merge (merge -1): announce + done counters [8 * 256] each
TRACE_FLOATS = 3 * 16 * 256 * 2

STAGES = int(os.environ.get("FAWX_STAGES", "5"))
POLY = int(os.environ.get("FAWX_POLY", "0"))
PF = int(os.environ.get("FAWX_PF", "0"))
MODE = int(os.environ.get("FAWX_MODE", "0"))
SKEL = int(os.environ.get("FAWX_SKEL", "63"), 0)
GROUP = int(os.environ.get("FAWX_GROUP", "2"))  # heads per block (2: fastest at kvh2/4/16 in the microbench; 4 also valid)


def _group_for(hkv: int, group: int | None) -> int:
    if hkv == 1:
        return 2  # token-parity mode: the two kernel heads of a pair are the even / odd tokens of the one KV head
    gsz = group or GROUP or (4 if hkv % 4 == 0 else 2)
    if hkv % gsz:
        raise ValueError(f"Hkv {hkv} is not a multiple of the head group {gsz}")
    return gsz


def _tpr_for(pairs: int, tpr: int | None) -> int:
    if tpr:
        return tpr
    return int(os.environ.get("FAWX_TPR", "1")) if pairs == 2 else 2


def _skel_for(skel: int, pairs: int, tpr: int) -> int:
    if skel & 32 and pairs == 2 and tpr == 2:
        skel &= ~32  # tensor-memory probabilities need 64 keys per softmax thread
    return skel


@functools.lru_cache(maxsize=None)
def _module(pairs, stages, use_pdl, poly, pf, mode, tpr, ng, skel, par=0, page=128, merge=1, l2f=0):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(pairs, stages, use_pdl, poly, pf, mode, tpr, ng != 0, ng or 8, skel, par, page, merge, l2f)
    return load_jit(
        "dattn4_fawxm8",  # v3e: + capped merge v3 codes 64 / 80 + rows; new name = no stale JIT cache (notes: python only)
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[("full_attn_wide", f"dattn2fm::FullAttnWideKernel<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _sm_count(idx: int) -> int:
    return torch.cuda.get_device_properties(idx).multi_processor_count


def num_blocks(device, hkv: int, group: int | None = None) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ng = max(1, hkv // _group_for(hkv, group))
    raw = os.environ.get("FAWX_BLOCKS", "")
    n = int(raw) if raw else _sm_count(idx)
    return max(ng, n // ng * ng)


_workspace: dict = {}


def workspace(device, group: int, blocks: int):
    key = (device.type, device.index if device.index is not None else torch.cuda.current_device())
    need = blocks * 2 * group * ROWS * REC_FLOATS + TRACE_FLOATS
    ws = _workspace.get(key)
    if ws is None or ws[0].numel() < need:
        counters = ws[1] if ws is not None else torch.zeros(COUNTERS, dtype=torch.int32, device=device)
        ws = (torch.empty(need, dtype=torch.float32, device=device), counters)
        _workspace[key] = ws
    return ws


_NO_GATE: dict = {}


def _no_gate(device):
    key = (device.type, device.index)
    if key not in _NO_GATE:
        _NO_GATE[key] = torch.zeros(1, dtype=torch.bfloat16, device=device)
    return _NO_GATE[key]


def supported(num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int) -> bool:
    return (head_dim == HEAD_DIM and num_kv_heads * Q_PER_KV == num_q_heads
            and (num_kv_heads == 1 or num_kv_heads % 2 == 0) and page_size in PAGES)


def _pdl_env(reqs):
    """DATTN-2 L2e: FAWX_PDL (read per call) = 0 / unset (no PDL), 1 or all (PDL launch + early release at every B),
    or a list of request counts separated by '/' or ',' (e.g. 2/3/4: PDL only where merge v2 dispatches; mab twin
    env values cannot hold commas)."""
    v = os.environ.get("FAWX_PDL", "0").strip()
    if v in ("", "0"):
        return False
    if v in ("1", "all"):
        return True
    return reqs in {int(x) for x in v.replace("/", ",").split(",") if x.strip()}


def _l2f_env(reqs, main_pdl: bool, use_gate: bool, merge_eff: int, l2f=None) -> int:
    """DATTN-3 L2f (v2d) mask for a gated call (kGate merge; 0 otherwise). FAWX_L2F (read per call; default 0 = v2c):
    1 = merge-only PDL (main a plain launch; the gated merge is PDL-launched, waits for the main kernel, then releases
    the PDL-launched o GEMM / MK-A at its start), 2 = pre-wait merge prologue (gate + seq_lens loads and the tile range
    before griddepcontrol.wait; needs a PDL merge: bit 1, or the main kernel's L2e PDL), 4 = main late trigger (the
    plain main releases the merge after its last record store; needs bit 1). FAWX_L2F_REQS: request counts separated
    by '/' or ',' where it applies (default every count). With main PDL (FAWX_PDL at this count) only bit 2 remains."""
    if not use_gate or merge_eff < 0:
        return 0
    v = int(os.environ.get("FAWX_L2F", "0") or 0) if l2f is None else int(l2f)
    if not v:
        return 0
    rq = os.environ.get("FAWX_L2F_REQS", "").strip()
    if l2f is None and rq and reqs not in {int(x) for x in rq.replace("/", ",").split(",") if x.strip()}:
        return 0
    if main_pdl:
        return v & 2
    return v & 7 if v & 1 else 0


# DATTN-2 L2d (v2c): gate slot = norm_gate into the merge on Full layers (MEGA-12 ng0 contract: o_proj / MK-A reads gated
# y bf16 [M, Hq*64]). The Full-layer hook (dswa plugin v0.4, DFULL_GATE) arms the layer's o_gate slice + eps right before
# its attention call; the next full_attn_wide call that can take it (rows match, gate layout ok, the kGate module built
# outside any capture) runs the kGate merge (output norm + sigmoid gate, SGLang norm_gate arithmetic) and marks the slot
# consumed; the hook then skips FusedRMSNormGate. A call that does not take it (tgen16 path, fawx ineligible) leaves it
# unconsumed and the hook runs the stock norm_gate. FAWX_GATE_VEC (8 | 16, default 8): kNgVec, the norm_gate thread width.
_GATE = {"armed": None, "consumed": False, "last": None}
_BUILT: set = set()  # _module arg tuples built / called outside capture (a capture may only reuse these)


def gate_vec() -> int:
    return int(os.environ.get("FAWX_GATE_VEC", "8"))


def arm_gate(gate, eps: float, ng_vec=None, record: bool = False) -> None:
    """Arm the slot for the next full_attn_wide call (record: keep that call's arguments in _GATE['last'])."""
    _GATE["armed"] = (gate, float(eps), int(ng_vec or gate_vec()), bool(record))
    _GATE["consumed"] = False


def take_gate() -> bool:
    """True iff the call since arm_gate applied the gate (its output is gated y); clears the slot."""
    c = _GATE["consumed"]
    _GATE["armed"] = None
    _GATE["consumed"] = False
    return c


def _gate_ok(g, m: int, hq: int) -> bool:
    return (g is not None and g.dtype == torch.bfloat16 and g.dim() == 2 and g.shape[0] == m
            and g.shape[1] >= hq * HEAD_DIM and g.stride(1) == 1 and g.stride(0) % 4 == 0 and g.data_ptr() % 8 == 0)


_LOG = logging.getLogger("attn1_fawx")
_L2F_NOTE = {"engaged": False, "skipped": False}
_M3_NOTE = set()
_PRELOADING = [0]  # v3e: preload's warm-up calls never write engage / skip lines (they are not served calls)
_NOTE_CAP = 64


def _m3_note(code: int, asked: bool, reqs: int, gated: bool, capturing: bool) -> None:
    """v3e: merge v3 engage / skip lines, once per process per (FAWX_MERGE, FAWX_MERGE3, code, reqs, gated, capturing)
    (so a mab twin's captures at B2 / 3 / 4 each leave a line: the per-arm, per-count engage proof); never from preload;
    log only."""
    if _PRELOADING[0]:
        return
    req = os.environ.get("FAWX_MERGE", "").strip()
    m3 = os.environ.get("FAWX_MERGE3", "").strip()
    key = (req, m3, code, reqs, bool(gated), bool(capturing), asked)
    if key in _M3_NOTE or len(_M3_NOTE) >= _NOTE_CAP:
        return
    _M3_NOTE.add(key)
    tail = (f"reqs {reqs} gated {int(bool(gated))} capturing {bool(capturing)} map {m3 or '-'} pid {os.getpid()} "
            f"dev {torch.cuda.current_device()}")
    if code >= 16:
        _LOG.warning("ATTN-1 fawx: merge v3 engaged (FAWX_MERGE=%s) code %d %s", req, code, tail)
    elif asked:
        _LOG.warning("ATTN-1 fawx: merge v3 skipped (FAWX_MERGE=%s) capture fallback (module not built outside capture) %s",
                     req, tail)


_PK_NOTE = set()


def _prekv_want(reqs: int, prekv=None) -> bool:
    """DATTN-4 preKV (fawxm.cuh skeleton bit 6): FAWX_PREKV=1 (read per call) at the request counts of FAWX_PREKV_REQS
    (default 2,3,4; '/' or ','); applies only to a PDL main (FAWX_PDL at this count) on the page-128 tile path."""
    if prekv is not None:
        return bool(prekv)
    if os.environ.get("FAWX_PREKV", "0").strip() != "1":
        return False
    rq = os.environ.get("FAWX_PREKV_REQS", "2,3,4").strip()
    return not rq or reqs in {int(x) for x in rq.replace("/", ",").split(",") if x.strip()}


def _pk_note(on: bool, asked: bool, reqs: int, capturing: bool) -> None:
    """preKV engage / skip lines, once per process per (FAWX_PREKV, on, reqs, capturing); never from preload; log only."""
    if _PRELOADING[0]:
        return
    req = os.environ.get("FAWX_PREKV", "").strip()
    key = (req, bool(on), reqs, bool(capturing), asked)
    if key in _PK_NOTE or len(_PK_NOTE) >= _NOTE_CAP:
        return
    _PK_NOTE.add(key)
    tail = f"reqs {reqs} capturing {bool(capturing)} pid {os.getpid()} dev {torch.cuda.current_device()}"
    if on:
        _LOG.warning("ATTN-1 fawx: preKV engaged (FAWX_PREKV=%s) %s", req, tail)
    elif asked:
        _LOG.warning("ATTN-1 fawx: preKV skipped (FAWX_PREKV=%s) not PDL main / page / capture fallback %s", req, tail)


def _l2f_note(lf: int, want: int, reqs: int, mpdl: bool, capturing: bool) -> None:
    """v2d1: the stackgate's L2f engage / skip lines (once per process each; gated calls only; log only)."""
    req = os.environ.get("FAWX_L2F", "").strip()
    if not req or req == "0":
        return
    tail = f"reqs {reqs} main_pdl {int(bool(mpdl))} capturing {bool(capturing)} pid {os.getpid()} dev {torch.cuda.current_device()}"
    if lf and not _L2F_NOTE["engaged"]:
        _L2F_NOTE["engaged"] = True
        _LOG.warning("ATTN-1 fawx: L2f engaged (FAWX_L2F=%s) mask %d %s", req, lf, tail)
    elif not lf and not _L2F_NOTE["skipped"]:
        _L2F_NOTE["skipped"] = True
        why = "capture fallback (module not built outside capture)" if want else "mask 0 at this call (FAWX_L2F_REQS / merge / mode)"
        _LOG.warning("ATTN-1 fawx: L2f skipped (FAWX_L2F=%s) %s %s", req, why, tail)


def full_attn_wide(q, k_pool, v_pool, page_table, seq_lens, bmm1_scale, bmm2_scale, out=None, use_pdl=False,
                   blocks=None, stages=None, poly=None, gate=None, norm_eps=0.0, ng_vec=8, skel=None, group=None,
                   tpr=None, pf=None, mode=None, page=PAGE, merge=None, l2f=None, prekv=None):
    hkv = k_pool.shape[1] // HEAD_DIM
    m, hq = q.shape[0], q.shape[1]
    armed, from_slot = None, False
    if gate is None and _GATE["armed"] is not None:
        armed, _GATE["armed"] = _GATE["armed"], None
        if _gate_ok(armed[0], m, hq):
            gate, norm_eps, ng_vec, from_slot = armed[0], armed[1], armed[2], True
    if out is None:
        out = torch.empty(m, hq, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    gsz = _group_for(hkv, group)
    pairs = gsz // 2
    g = blocks or num_blocks(q.device, hkv, gsz)
    ws, counters = workspace(q.device, gsz, g)
    t = _tpr_for(pairs, tpr)
    sk = _skel_for(SKEL if skel is None else int(skel), pairs, t)
    if page not in PAGES:
        raise ValueError(f"page {page}: fawx supports {PAGES}")
    reqs = m // TOKENS_PER_REQUEST
    capturing = torch.cuda.is_current_stream_capturing()

    want_pk = _prekv_want(reqs, prekv)

    def margs(use_gate, with_l2f=True, with_pk=True):
        mpdl = bool(use_pdl) or _pdl_env(reqs)
        me = _merge_eff(reqs, merge, use_gate, hkv)
        md = MODE if mode is None else mode
        lf = _l2f_env(reqs, mpdl, use_gate, me, l2f) if with_l2f and md in (0, 4, 6) else 0
        pfx = PF if pf is None else pf
        pk = with_pk and want_pk and mpdl and hkv != 1 and int(page) == 128 and me >= 0 and pfx <= 1 and md in (0, 4)
        return (pairs, stages or STAGES, mpdl, POLY if poly is None else int(poly),
                pfx, md, t, int(ng_vec) if use_gate else 0, sk | (64 if pk else 0),
                1 if hkv == 1 else 0, int(page), me, lf)

    a = margs(gate is not None)
    if capturing and a not in _BUILT and a[8] & 64:  # DATTN-4: the preKV module was never built outside capture: off
        a = a[:8] + (a[8] & ~64,) + a[9:]
    want_l2f = a[-1]
    want_m3 = a[11] >= 16
    if capturing and a not in _BUILT and want_m3:  # v3a: the merge v3 module was never built outside capture: merge v2
        a = a[:11] + (2,) + a[12:]
    if capturing and a not in _BUILT and a[-1]:  # v2d: the L2f module was never built outside capture: L2f off
        a = margs(gate is not None, with_l2f=False, with_pk=bool(a[8] & 64))
        if want_m3 and a not in _BUILT:
            a = a[:11] + (2,) + a[12:]
    if from_slot and capturing and a not in _BUILT:  # the kGate module was never built outside capture: stock gate
        gate, from_slot = None, False
        a = margs(False)
    if capturing and a not in _BUILT and a[8] & 64:  # preKV after the fallbacks above: never an unbuilt module in a capture
        a = a[:8] + (a[8] & ~64,) + a[9:]
    if not capturing:
        _BUILT.add(a)
    _module(*a).full_attn_wide(
        q, k_pool, v_pool, page_table, seq_lens, out, ws, counters, int(g), float(bmm1_scale), float(bmm2_scale),
        gate if gate is not None else _no_gate(q.device), float(norm_eps))
    if want_m3 or a[11] >= 16:
        _m3_note(a[11], want_m3, reqs, gate is not None, capturing)
    if want_pk:
        _pk_note(bool(a[8] & 64), want_pk, reqs, capturing)
    if from_slot:
        _l2f_note(a[-1], want_l2f, reqs, a[2], capturing)
        _GATE["consumed"] = True
        if armed[3]:
            _GATE["last"] = dict(q=q, k_pool=k_pool, v_pool=v_pool, page_table=page_table, seq_lens=seq_lens,
                                 bmm1_scale=bmm1_scale, bmm2_scale=bmm2_scale, use_pdl=use_pdl, blocks=blocks,
                                 group=group, page=page, merge=merge)
    return out


def make_runner(b, **kw):
    """Runner over a crawl.Batch (page must be 128): returns a no-arg fn writing a preallocated output."""
    if b.page not in PAGES:
        raise ValueError(f"fawx needs page in {PAGES}")
    kw.setdefault("page", b.page)
    out = torch.empty(len(b.lens) * TOKENS_PER_REQUEST, 8 * b.kvh, HEAD_DIM, dtype=torch.bfloat16, device=b.k.device)
    full_attn_wide(b.q8, b.k, b.v, b.bt, b.sl, 0.125, 1.0, out=out, **kw)  # build + workspace outside capture

    def fn():
        return full_attn_wide(b.q8, b.k, b.v, b.bt, b.sl, 0.125, 1.0, out=out, **kw)
    return fn


_preloaded: set = set()


def preload(num_q_heads: int, num_kv_heads: int, device, use_pdl: bool = False, gate: int = 0, blocks=None,
            group=None, page: int = PAGE) -> None:
    """Build/load the module and size the workspace before CUDA-graph capture (no build, attribute call or allocation
    inside a capture). gate: 0, or the norm_gate vector width 8 / 16 of the gated variant."""
    key = (device.type, device.index, num_q_heads, num_kv_heads, bool(use_pdl), int(gate), blocks, group, int(page))
    if key in _preloaded:
        return
    q = torch.zeros(TOKENS_PER_REQUEST, num_q_heads, HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    pool = torch.zeros(4 * PAGE, num_kv_heads * HEAD_DIM, dtype=torch.float8_e4m3fn, device=device)
    table = torch.zeros(1, 4, dtype=torch.int32, device=device)
    lens = torch.full((1,), TOKENS_PER_REQUEST, dtype=torch.int32, device=device)
    # DATTN-2: every merge variant the per-call dispatch (and any mab twin env) can pick, outside any capture:
    # FAWX_PRELOAD_MERGES (default 0,2; add -1 / -4 for the fused merge), FAWX_PRELOAD_PDL (default 0; 0,1 = both),
    # FAWX_PRELOAD_GATE (v2c, default = the gate argument; e.g. 0,8 = plain + the L2d kGate width 8; 0,8,16 for CHECK)
    # FAWX_PRELOAD_L2F (v2d, default 0): L2f masks for the gated variants (e.g. 0,1,7; with PDL only bit 2 is built)
    raw_pm = os.environ.get("FAWX_PRELOAD_MERGES", "")
    if raw_pm.strip():
        merges = [int(x) for x in raw_pm.split(",")]
    else:
        merges = list(MERGES_PRELOAD)
        fm = os.environ.get("FAWX_MERGE", "").strip()
        v3s = [fm] if fm.startswith("v3") else []
        if fm == "auto3":  # every name of FAWX_MERGE3 (single name or per-count map)
            v3s = [kv.partition(":")[2].strip() if ":" in kv else kv.strip()
                   for kv in os.environ.get("FAWX_MERGE3", "v3").split(",") if kv.strip()]
        for v3 in v3s:
            if v3 and _v3_code(v3) not in merges:
                merges.append(_v3_code(v3))
    pdls = [x == "1" for x in os.environ.get("FAWX_PRELOAD_PDL", "0").split(",")]
    gates = [int(x) for x in os.environ.get("FAWX_PRELOAD_GATE", str(int(gate))).split(",") if x.strip()]
    l2fs = [int(x) for x in os.environ.get("FAWX_PRELOAD_L2F", "0").split(",") if x.strip()]
    # DATTN-4 FAWX_PRELOAD_PREKV (default 0; "0,1" = also the preKV main for the PDL gated variants)
    pks = [int(x) for x in os.environ.get("FAWX_PRELOAD_PREKV", "0").split(",") if x.strip()]
    saved = os.environ.pop("FAWX_PDL", None)
    armed, _GATE["armed"] = _GATE["armed"], None
    _PRELOADING[0] += 1
    try:
        for gw in gates:
            g = (torch.zeros(TOKENS_PER_REQUEST, num_q_heads * HEAD_DIM, dtype=torch.bfloat16, device=device)
                 if gw else None)
            for pdl in pdls:
                for mg in merges:
                    for lf in (l2fs if gw else [0]):
                        if lf and mg < 0:
                            continue
                        # DATTN-4: merge v3 codes are dispatched at B2-4 only, where the served calls are gated (L2d) and
                        # PDL (FAWX_PDL=2/3/4): preload only those (FAWX_PRELOAD_M3_ALL=1: every combination)
                        if (mg >= 16 and os.environ.get("FAWX_PRELOAD_M3_ALL", "0") != "1"
                                and (not gw or not (bool(use_pdl) or pdl))):
                            continue
                        for pk in pks:
                            if pk and (not gw or not (bool(use_pdl) or pdl) or mg < 0):
                                continue
                            full_attn_wide(q, pool, pool, table, lens, 1.0, 1.0, use_pdl=bool(use_pdl) or pdl, gate=g,
                                           norm_eps=1e-6, ng_vec=gw or 8, blocks=blocks, group=group, page=page,
                                           merge=mg, l2f=lf, prekv=pk)
    finally:
        _PRELOADING[0] -= 1
        if saved is not None:
            os.environ["FAWX_PDL"] = saved
        _GATE["armed"] = armed
    torch.cuda.synchronize(device)
    _preloaded.add(key)
