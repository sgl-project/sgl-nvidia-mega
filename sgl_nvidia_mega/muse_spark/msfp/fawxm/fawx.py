# SPDX-License-Identifier: Apache-2.0
# Derived from sgl-nvidia-mega ops/full_attn_wide.py (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES).
"""fawxm: fawx2's full_attn_wide (page 64 + 128, head-group lanes) with the merge variants and the gate slot.

Same kernel as sgl-nvidia-mega ``ops.full_attn_wide`` (persistent, one block per SM, summed key range split evenly,
tcgen05 kind::f8f6f4, e4m3 Q/K/V, e4m3 P x448, fp32 accumulation, bf16 out; <= 256 requests), plus head-group lanes:
with Hkv KV heads per rank and GROUP heads per block, the grid is split into NG = Hkv / GROUP lanes; block b serves
heads [grp*GROUP, +GROUP) of lane-block b // NG, grp = b % NG. Every lane splits the summed key range over its
blocks / NG blocks. At Hkv = GROUP this is bit-identical to full_attn_wide (NG = 1). On top of fawx2 (namespace
dattn2fm, JIT name dattn4_fawxm8):

* Merge (template argument kMerge, chosen per call by ``_merge_for``): 0 = the earlier merge kernel, 2 = merge v2
  (2 rows per block, every output bit equal to merge 0), >= 16 = merge v3 (P-split reduce; accumulation reorder of
  the merge only, main kernel unchanged), codes from ``_v3_code``. ``FAWX_MERGE``: ``auto`` (default) = merge v2 at
  <= MERGE_MAXB requests, merge 0 above; ``auto3`` = the merge v3 named by ``FAWX_MERGE3`` (default ``v3``: one name
  for every count <= MERGE_MAXB, or a per-count map ``2:v3r1,3:v3r1m3``; counts not in the map take ``auto``).
* PDL: the main kernel is a PDL launch with early release at PDL_REQS request counts (plain launch elsewhere).
* Gate slot (L2d): the Full-layer hook of dswa (through ``sys.modules["attn1_fawx"]``) arms the layer's o_gate slice
  + eps with ``arm_gate`` right before its attention call; the next full_attn_wide call that can take it (rows match,
  gate layout ok, the kGate module built outside any capture) runs the kGate merge (output norm + sigmoid gate,
  SGLang norm_gate arithmetic) and marks the slot consumed (``take_gate``); a call that does not take it leaves it
  unconsumed and the hook runs the stock norm_gate. GATE_VEC is kNgVec, the norm_gate thread width.
* L2f (gated calls only, kL2f mask L2F): 1 = merge-only PDL (main a plain launch; the gated merge is PDL-launched,
  waits for the main kernel, then releases the PDL-launched o GEMM at its start), 2 = pre-wait merge prologue (gate +
  seq_lens loads and the tile range before griddepcontrol.wait), 4 = main late trigger (the plain main releases the
  merge after its last record store). With a PDL main only bit 2 remains.
* ``preload`` builds every variant the per-call dispatch can pick outside any capture: merges (``FAWX_PRELOAD_MERGES``
  when set, else 0, 2 and the ``FAWX_MERGE3`` codes under ``auto3``) x plain / PDL x PRELOAD_GATES x PRELOAD_L2F (gated
  only); merge v3 codes are dispatched at PDL counts on gated calls only, so only those are built. A capture that
  would need a module never built outside capture falls back (merge v3 -> merge v2, L2f off, slot gate -> stock
  norm_gate) and logs it once.

Loaded by ``msfp/overlays.py`` as ``sys.modules["attn1_fawx"]``: ``supported`` / ``preload`` / ``full_attn_wide`` /
``MAX_REQUESTS``; dswa uses ``arm_gate`` / ``take_gate`` / ``gate_vec`` / ``_GATE`` / ``full_attn_wide``.
"""

from __future__ import annotations

import functools
import logging
import os
from pathlib import Path

import torch

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "load_jit",
        "make_cpp_args",
    ),
}


_CSRC = Path(__file__).resolve().parent / "fawxm.cuh"
MERGE_MAXB = 4  # merge v2 / v3 at <= this many requests, merge 0 above (merge v2 costs a second wave at B8-16)
MERGES_PRELOAD = (0, 2)


def _v3_code(raw: str) -> int:
    """Merge v3 code: "v3[r<rows>]" -> 16 + rows (256 threads; rows 1, 2 or 4, default 2), "v3[r<rows>]m3" / "m4" ->
    64 / 80 + rows (256 threads, register-capped for >= 3 / 4 blocks per SM; rows 1 or 2)."""
    if not raw.startswith("v3"):
        raise ValueError(f"merge v3 name {raw!r}")
    if raw[-2:] in ("m3", "m4"):
        body = raw[2:-2]
        rows = int(body[1:]) if body.startswith("r") else 2
        if rows not in (1, 2):
            raise ValueError(f"merge v3 capped rows per block {rows}: 1 or 2")
        return (64 if raw.endswith("m3") else 80) + rows
    body = raw[2:]
    rows = int(body[1:]) if body.startswith("r") else 2
    if rows not in (1, 2, 4):
        raise ValueError(f"merge v3 rows per block {rows}: 1, 2 or 4")
    return 16 + rows


def _merge3_name(reqs: int) -> str:
    """auto3: FAWX_MERGE3 = one v3 name for every request count <= MERGE_MAXB (default "v3"), or a per-count map
    "2:v3r1,3:v3r1m3" (counts not in the map: the auto merge). "" = auto."""
    m3 = os.environ.get("FAWX_MERGE3", "v3").strip()
    if ":" in m3:
        for kv in m3.split(","):
            k, _, v = kv.partition(":")
            if k.strip() and int(k) == reqs:
                return v.strip()
        return ""
    return m3 if reqs <= MERGE_MAXB else ""


def _merge_for(reqs: int, merge=None) -> int:
    if merge is not None:
        return int(merge)
    raw = os.environ.get("FAWX_MERGE", "auto").strip()
    if raw == "auto3":
        m3 = _merge3_name(reqs)
        if m3:
            return _v3_code(m3)
        raw = "auto"
    if raw != "auto":
        raise ValueError(f"FAWX_MERGE={raw!r}: auto or auto3")
    return 2 if reqs <= MERGE_MAXB else 0


TOKENS_PER_REQUEST = 8
HEAD_DIM = 64
Q_PER_KV = 8
PAGE = 128  # default page size
PAGES = (64, 128)
REC_FLOATS = 68
ROWS = 64
MAX_REQUESTS = 256
COUNTERS = (
    16 * MAX_REQUESTS
)  # announce + done counters [8 * 256] each (the kernel's fused-merge layout)
TRACE_FLOATS = 3 * 16 * 256 * 2

# Kernel build (template arguments of dattn2fm::FullAttnWideKernel).
GROUP = 2  # heads per block (fastest at kvh 2/4/16 in the microbench)
PAIRS = GROUP // 2
STAGES = 5
POLY = 0
PF = 0
MODE = 0
TPR = 2  # tokens per softmax row group at one head pair per block
SKEL = 63
PDL_REQS = frozenset(
    (2, 3, 4)
)  # request counts whose main kernel is a PDL launch (where merge v2 dispatches)
L2F = 7  # L2f mask of gated calls (bits 1 | 2 | 4)
GATE_VEC = 8  # kNgVec of the gated merge
PRELOAD_GATES = (0, 8)  # plain + the kGate width GATE_VEC
PRELOAD_PDL = (False, True)
PRELOAD_L2F = (0, L2F)


def _group_for(hkv: int) -> int:
    # hkv 1: token-parity mode, the two kernel heads of a pair are the even / odd tokens of the one KV head
    if hkv != 1 and hkv % GROUP:
        raise ValueError(f"Hkv {hkv} is not a multiple of the head group {GROUP}")
    return GROUP


@functools.lru_cache(maxsize=None)
def _module(
    pairs,
    stages,
    use_pdl,
    poly,
    pf,
    mode,
    tpr,
    ng,
    skel,
    par=0,
    page=128,
    merge=1,
    l2f=0,
):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(
        pairs,
        stages,
        use_pdl,
        poly,
        pf,
        mode,
        tpr,
        ng != 0,
        ng or 8,
        skel,
        par,
        page,
        merge,
        l2f,
    )
    return load_jit(
        "dattn4_fawxm8",
        *args,
        cuda_files=[str(_CSRC)],
        cuda_wrappers=[
            ("full_attn_wide", f"dattn2fm::FullAttnWideKernel<{args}>::run")
        ],
    )


@functools.lru_cache(maxsize=None)
def _sm_count(idx: int) -> int:
    return torch.cuda.get_device_properties(idx).multi_processor_count


def num_blocks(device, hkv: int) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ng = max(1, hkv // _group_for(hkv))
    n = _sm_count(idx)
    return max(ng, n // ng * ng)


_workspace: dict = {}


def workspace(device, group: int, blocks: int):
    key = (
        device.type,
        device.index if device.index is not None else torch.cuda.current_device(),
    )
    need = blocks * 2 * group * ROWS * REC_FLOATS + TRACE_FLOATS
    ws = _workspace.get(key)
    if ws is None or ws[0].numel() < need:
        counters = (
            ws[1]
            if ws is not None
            else torch.zeros(COUNTERS, dtype=torch.int32, device=device)
        )
        ws = (torch.empty(need, dtype=torch.float32, device=device), counters)
        _workspace[key] = ws
    return ws


_NO_GATE: dict = {}


def _no_gate(device):
    key = (device.type, device.index)
    if key not in _NO_GATE:
        _NO_GATE[key] = torch.zeros(1, dtype=torch.bfloat16, device=device)
    return _NO_GATE[key]


def supported(
    num_q_heads: int, num_kv_heads: int, head_dim: int, page_size: int
) -> bool:
    return (
        head_dim == HEAD_DIM
        and num_kv_heads * Q_PER_KV == num_q_heads
        and (num_kv_heads == 1 or num_kv_heads % 2 == 0)
        and page_size in PAGES
    )


def _pdl_env(reqs: int) -> bool:
    """PDL launch + early release of the main kernel at this request count (never for preload's own variants)."""
    return not _PRELOADING[0] and reqs in PDL_REQS


def _l2f_mask(main_pdl: bool, use_gate: bool, l2f=None) -> int:
    """L2f mask of a gated call (kGate merge; 0 otherwise): L2F, or l2f when given (preload)."""
    if not use_gate:
        return 0
    v = L2F if l2f is None else int(l2f)
    if not v:
        return 0
    if main_pdl:
        return v & 2
    return v & 7 if v & 1 else 0


# Gate slot: the Full-layer hook of dswa arms the layer's o_gate slice + eps right before its attention call; the next
# full_attn_wide call that can take it runs the kGate merge and marks the slot consumed (see the module docstring).
_GATE = {"armed": None, "consumed": False, "last": None}
_BUILT: set = (
    set()
)  # _module arg tuples built / called outside capture (a capture may only reuse these)


def gate_vec() -> int:
    return GATE_VEC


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
    return (
        g is not None
        and g.dtype == torch.bfloat16
        and g.dim() == 2
        and g.shape[0] == m
        and g.shape[1] >= hq * HEAD_DIM
        and g.stride(1) == 1
        and g.stride(0) % 4 == 0
        and g.data_ptr() % 8 == 0
    )


_LOG = logging.getLogger("attn1_fawx")
_L2F_NOTE = {"engaged": False, "skipped": False}
_M3_NOTE = set()
_PRELOADING = [
    0
]  # preload's warm-up calls: no PDL from PDL_REQS, no engage / skip lines (not served calls)
_NOTE_CAP = 64


def _m3_note(code: int, asked: bool, reqs: int, gated: bool, capturing: bool) -> None:
    """Merge v3 engage / skip lines, once per process per (FAWX_MERGE, FAWX_MERGE3, code, reqs, gated, capturing);
    never from preload; log only."""
    if _PRELOADING[0]:
        return
    req = os.environ.get("FAWX_MERGE", "").strip()
    m3 = os.environ.get("FAWX_MERGE3", "").strip()
    key = (req, m3, code, reqs, bool(gated), bool(capturing), asked)
    if key in _M3_NOTE or len(_M3_NOTE) >= _NOTE_CAP:
        return
    _M3_NOTE.add(key)
    tail = (
        f"reqs {reqs} gated {int(bool(gated))} capturing {bool(capturing)} map {m3 or '-'} pid {os.getpid()} "
        f"dev {torch.cuda.current_device()}"
    )
    if code >= 16:
        _LOG.warning(
            "ATTN-1 fawx: merge v3 engaged (FAWX_MERGE=%s) code %d %s", req, code, tail
        )
    elif asked:
        _LOG.warning(
            "ATTN-1 fawx: merge v3 skipped (FAWX_MERGE=%s) capture fallback (module not built outside capture) %s",
            req,
            tail,
        )


def _l2f_note(lf: int, want: int, reqs: int, mpdl: bool, capturing: bool) -> None:
    """L2f engage / skip lines (once per process each; gated calls only; log only). The text keeps the
    "(FAWX_L2F=7)" form that the serving recipes' engage checks match."""
    req = L2F
    tail = f"reqs {reqs} main_pdl {int(bool(mpdl))} capturing {bool(capturing)} pid {os.getpid()} dev {torch.cuda.current_device()}"
    if lf and not _L2F_NOTE["engaged"]:
        _L2F_NOTE["engaged"] = True
        _LOG.warning("ATTN-1 fawx: L2f engaged (FAWX_L2F=%s) mask %d %s", req, lf, tail)
    elif not lf and not _L2F_NOTE["skipped"]:
        _L2F_NOTE["skipped"] = True
        why = (
            "capture fallback (module not built outside capture)"
            if want
            else "mask 0 at this call"
        )
        _LOG.warning("ATTN-1 fawx: L2f skipped (FAWX_L2F=%s) %s %s", req, why, tail)


def full_attn_wide(
    q,
    k_pool,
    v_pool,
    page_table,
    seq_lens,
    bmm1_scale,
    bmm2_scale,
    out=None,
    use_pdl=False,
    gate=None,
    norm_eps=0.0,
    ng_vec=8,
    page=PAGE,
    merge=None,
    l2f=None,
):
    hkv = k_pool.shape[1] // HEAD_DIM
    m, hq = q.shape[0], q.shape[1]
    armed, from_slot = None, False
    if gate is None and _GATE["armed"] is not None:
        armed, _GATE["armed"] = _GATE["armed"], None
        if _gate_ok(armed[0], m, hq):
            gate, norm_eps, ng_vec, from_slot = armed[0], armed[1], armed[2], True
    if out is None:
        out = torch.empty(m, hq, HEAD_DIM, dtype=torch.bfloat16, device=q.device)
    gsz = _group_for(hkv)
    g = num_blocks(q.device, hkv)
    ws, counters = workspace(q.device, gsz, g)
    if page not in PAGES:
        raise ValueError(f"page {page}: fawx supports {PAGES}")
    reqs = m // TOKENS_PER_REQUEST
    capturing = torch.cuda.is_current_stream_capturing()

    def margs(use_gate, with_l2f=True):
        mpdl = bool(use_pdl) or _pdl_env(reqs)
        me = _merge_for(reqs, merge)
        lf = _l2f_mask(mpdl, use_gate, l2f) if with_l2f else 0
        return (
            PAIRS,
            STAGES,
            mpdl,
            POLY,
            PF,
            MODE,
            TPR,
            int(ng_vec) if use_gate else 0,
            SKEL,
            1 if hkv == 1 else 0,
            int(page),
            me,
            lf,
        )

    a = margs(gate is not None)
    want_l2f = a[-1]
    want_m3 = a[11] >= 16
    if (
        capturing and a not in _BUILT and want_m3
    ):  # the merge v3 module was never built outside capture: merge v2
        a = a[:11] + (2,) + a[12:]
    if (
        capturing and a not in _BUILT and a[-1]
    ):  # the L2f module was never built outside capture: L2f off
        a = margs(gate is not None, with_l2f=False)
        if want_m3 and a not in _BUILT:
            a = a[:11] + (2,) + a[12:]
    if (
        from_slot and capturing and a not in _BUILT
    ):  # the kGate module was never built outside capture: stock gate
        gate, from_slot = None, False
        a = margs(False)
    if not capturing:
        _BUILT.add(a)
    _module(*a).full_attn_wide(
        q,
        k_pool,
        v_pool,
        page_table,
        seq_lens,
        out,
        ws,
        counters,
        int(g),
        float(bmm1_scale),
        float(bmm2_scale),
        gate if gate is not None else _no_gate(q.device),
        float(norm_eps),
    )
    if want_m3 or a[11] >= 16:
        _m3_note(a[11], want_m3, reqs, gate is not None, capturing)
    if from_slot:
        _l2f_note(a[-1], want_l2f, reqs, a[2], capturing)
        _GATE["consumed"] = True
        if armed[3]:
            _GATE["last"] = dict(
                q=q,
                k_pool=k_pool,
                v_pool=v_pool,
                page_table=page_table,
                seq_lens=seq_lens,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                use_pdl=use_pdl,
                page=page,
                merge=merge,
            )
    return out


_preloaded: set = set()


def preload(num_q_heads: int, num_kv_heads: int, device, page: int = PAGE) -> None:
    """Build/load every module variant the per-call dispatch can pick and size the workspace, before CUDA-graph
    capture (no build, attribute call or allocation inside a capture)."""
    key = (device.type, device.index, num_q_heads, num_kv_heads, int(page))
    if key in _preloaded:
        return
    q = torch.zeros(
        TOKENS_PER_REQUEST,
        num_q_heads,
        HEAD_DIM,
        dtype=torch.float8_e4m3fn,
        device=device,
    )
    pool = torch.zeros(
        4 * PAGE, num_kv_heads * HEAD_DIM, dtype=torch.float8_e4m3fn, device=device
    )
    table = torch.zeros(1, 4, dtype=torch.int32, device=device)
    lens = torch.full((1,), TOKENS_PER_REQUEST, dtype=torch.int32, device=device)
    raw_pm = os.environ.get("FAWX_PRELOAD_MERGES", "")
    if raw_pm.strip():
        merges = [int(x) for x in raw_pm.split(",")]
    else:
        merges = list(MERGES_PRELOAD)
        if (
            os.environ.get("FAWX_MERGE", "").strip() == "auto3"
        ):  # every name of FAWX_MERGE3 (name or per-count map)
            for kv in os.environ.get("FAWX_MERGE3", "v3").split(","):
                v3 = kv.partition(":")[2].strip() if ":" in kv else kv.strip()
                if v3 and _v3_code(v3) not in merges:
                    merges.append(_v3_code(v3))
    armed, _GATE["armed"] = _GATE["armed"], None
    _PRELOADING[0] += 1
    try:
        for gw in PRELOAD_GATES:
            g = (
                torch.zeros(
                    TOKENS_PER_REQUEST,
                    num_q_heads * HEAD_DIM,
                    dtype=torch.bfloat16,
                    device=device,
                )
                if gw
                else None
            )
            for pdl in PRELOAD_PDL:
                for mg in merges:
                    for lf in PRELOAD_L2F if gw else (0,):
                        # merge v3 codes are dispatched at PDL counts on gated calls only: preload only those
                        if mg >= 16 and (not gw or not pdl):
                            continue
                        full_attn_wide(
                            q,
                            pool,
                            pool,
                            table,
                            lens,
                            1.0,
                            1.0,
                            use_pdl=pdl,
                            gate=g,
                            norm_eps=1e-6,
                            ng_vec=gw or 8,
                            page=page,
                            merge=mg,
                            l2f=lf,
                        )
    finally:
        _PRELOADING[0] -= 1
        _GATE["armed"] = armed
    torch.cuda.synchronize(device)
    _preloaded.add(key)
