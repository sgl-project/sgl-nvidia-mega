# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dswa: the Muse Spark SWA-layer target-verify attention segment as ONE kernel launch, and the kGate merge on
full-attention layers; one AROUND hook on ``MuseSpark1xAttention.gated_attention``.

Served TP8 D verify per sliding-window layer, between the qkv GEMM and o_proj: FusedQKNorm Triton
`_qk_rms_norm_fwd_kernel` (per-head q/k RMS norm + rope + e4m3 Q + FP8 K/V store) -> trtllm-gen FMHA (window 2047,
q_len 8) -> norm_gate JIT. Here the three kernels run as the vendored mega `swa_verify_attn` (``ops/``, JIT name
dswa3n_swa_verify_attn) with its qkv= prologue (bitwise = the Triton kernel for the row count under Triton 3.8.0
fused) and gate= epilogue (bitwise = SGLang norm_gate, weightless); attention arithmetic = e4m3 P like trtllm-gen, fp32
accumulation order differs. KV rows stored by the prologue == Triton's (bitwise). Engages only on: SWA rope layer with
qk-norm + o-norm + o-gate, target-verify, non-ragged q_len 8, TRTLLMHAAttnBackend FP8 pool (the verify view's read
buffers == the store buffers), MIN_REQUESTS <= requests <= MAX_REQUESTS, modules built at load (``build``). Anything
else runs SGLang's ``gated_attention``. The qkv_proj / o_proj calls around it are SGLang's (m11's dense dispatch hook
still applies to both). Launch knobs per request count (outputs bitwise equal either way): programmatic dependent
launch + staging at PDL_REQUESTS; early trigger at EARLY_TRIGGER_PDL (under PDL) and EARLY_TRIGGER_PLAIN (plain
launch: the kernel triggers griddepcontrol.launch_dependents where the dependency wait would be, so the PDL-launched
o_proj streams its weights under the attention); side K/V warps at KV_SIDE_REQUESTS.

Full-attention layers (target-verify, MIN_REQUESTS..MAX_REQUESTS requests): SGLang's steps ``qk_norm_store``,
``attend``, ``o_norm_gate``, with the fawx module's gate slot (``overlays.fawx_module().arm_gate``: the o_gate slice
of qkv + the layer's norm eps) armed around ``attend``; when fawx took it (``take_gate``) the attention output is
already y = norm_gate(x, g) (kGate merge, bitwise) and ``o_norm_gate`` is skipped, otherwise (tgen16 path / fawx
ineligible / kGate not built before capture) the stock ``o_norm_gate`` runs. Needs fawx's gate kernels preloaded (fawx
PRELOAD_GATES).

Slot ``dswa`` (``msfp.slot_on``): the hook registers on every GB300 and passes through unless the slot runs (its rule:
``runtime/slots.py``). It registers ahead of the components' hooks on ``gated_attention`` (``verify_attn``'s swa_t),
so it is the inner hook there.

Logs: "dswa v0.4: engaged ..." / "full-gate engaged ..." (first engaged call per process + every 20000).
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/muse_spark.py": (
        "gated_attention",
        "gated_attention(rows)",
        "qk_norm_store",
        "attend",
        "attend(kv_stored)",
        "o_norm_gate",
        "fused_kv_store",
        "use_qk_norm",
        "use_o_norm",
        "use_o_gate",
        "norm_eps",
        "rotary_emb",
        "self_attn",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}
# gated_attention's rows argument lands with S08 (the H group's gated_attention merge)
SGLANG_REQUIRES = {
    "srt/models/muse_spark.py:gated_attention(rows)": "sglang S08",
}

TARGET = "sglang.srt.models.muse_spark.MuseSpark1xAttention.gated_attention"

logger = logging.getLogger("dswa")
_VER = "0.4"
TOK = 8


# request counts (launch knobs)
MIN_REQUESTS, MAX_REQUESTS = 2, 8
PDL_REQUESTS = frozenset({1, 2, 3, 4, 5})  # PDL + staging; plain launch above
EARLY_TRIGGER_PDL = frozenset({3, 4, 5, 6, 7})  # early trigger under PDL
EARLY_TRIGGER_PLAIN = frozenset({7, 8})  # early trigger at plain-launch counts
KV_SIDE_REQUESTS = frozenset({1, 2})


_st = {"calls": 0, "skip": {}, "preloaded": set()}
# Why the hook did not register at plugin load ("" once it did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("dswa")


def _fawx():
    """The loaded fawx module (its gate slot), or None."""
    from sgl_nvidia_mega.muse_spark.sm103.msfp import overlays

    return overlays.fawx_module()


def _skip(why):
    _st["skip"][why] = _st["skip"].get(why, 0) + 1
    if _st["skip"][why] == 1:
        logger.info("dswa v%s: call kept on the served path (%s)", _VER, why)


def _knobs(reqs):
    pdl = reqs in PDL_REQUESTS
    et = (reqs in EARLY_TRIGGER_PDL and pdl) or (
        not pdl and reqs in EARLY_TRIGGER_PLAIN
    )
    return dict(
        stage=pdl,
        use_pdl=pdl,
        early_trigger=et,
        kv_side=reqs in KV_SIDE_REQUESTS,
        config=None,
    )


def _keys(op, reqs, wl, hq, hkv):
    k = _knobs(reqs)
    qk = op.qk_class(reqs * TOK, hq, hkv)
    c, ks, r = op.cfg(reqs)
    return (
        c,
        ks,
        r,
        op.cluster_size(wl, c),
        k["use_pdl"],
        False,
        True,
        qk,
        True,
        bool(k["stage"]),
        bool(k["early_trigger"]),
        op.qk_unfused(qk),
        bool(qk) and bool(k["kv_side"]),
    )


def _shape_keys(op, wl, hq, hkv):
    return tuple(
        _keys(op, n, wl, hq, hkv) for n in range(MIN_REQUESTS, MAX_REQUESTS + 1)
    )


def _built(op, wl, hq, hkv) -> bool:
    key0 = _shape_keys(op, wl, hq, hkv)
    return key0 in _st["preloaded"] or all(k in op._loaded for k in key0)


def _preload(op, wl, hq, hkv, device):
    """Build + launch once every module MIN_REQUESTS..MAX_REQUESTS uses (at load, outside any capture)."""
    import torch

    if _built(op, wl, hq, hkv):
        return
    page = 64
    for reqs in range(MIN_REQUESTS, MAX_REQUESTS + 1):
        m = reqs * TOK
        pool = torch.zeros(2 * page, hkv * 64, dtype=torch.float8_e4m3fn, device=device)
        table = torch.zeros(reqs, 2, dtype=torch.int32, device=device)
        lens = torch.full((reqs,), TOK, dtype=torch.int32, device=device)
        out = torch.empty(m, hq, 64, dtype=torch.bfloat16, device=device)
        qkv = torch.zeros(
            m, (2 * hq + 2 * hkv) * 64, dtype=torch.bfloat16, device=device
        )
        gate = qkv[:, (hq + 2 * hkv) * 64 :]
        pos = torch.zeros(m, dtype=torch.int64, device=device)
        cos_sin = torch.zeros(1, 64, dtype=torch.float32, device=device)
        loc = torch.zeros(m, dtype=torch.int64, device=device)  # 0: no store
        op.swa_verify_attn(
            None,
            pool,
            pool,
            table,
            lens,
            wl,
            page,
            1.0,
            1.0,
            out=out,
            gate=gate,
            norm_eps=1e-6,
            qkv=qkv,
            positions=pos,
            cos_sin=cos_sin,
            cache_loc=loc,
            qk_eps=1e-6,
            num_q_heads=hq,
            **_knobs(reqs),
        )
    torch.cuda.current_stream(device).synchronize()
    _st["preloaded"].add(_shape_keys(op, wl, hq, hkv))
    logger.info(
        "dswa v%s: preloaded requests %d..%d (wl %d, hq %d, hkv %d)",
        _VER,
        MIN_REQUESTS,
        MAX_REQUESTS,
        wl,
        hq,
        hkv,
    )


def build(model) -> None:
    """Build every module the sliding-window layers' shapes use, at load (before the KV cache is sized and before any
    graph capture)."""
    import torch

    from sgl_nvidia_mega.muse_spark.components import attn_bindings

    from .ops import swa_verify_attn as op

    if op.qk_arith() is None:
        return  # _eligible keeps every call on SGLang's path
    text = attn_bindings.text_model(model)
    device = torch.device("cuda", torch.cuda.current_device())
    shapes = set()
    for layer in text.layers:
        attn = layer.self_attn
        ra = attn.attn
        if ra.sliding_window_size is None or ra.sliding_window_size < 0:
            continue
        wl = int(ra.sliding_window_size)
        if attn.rotary_emb is None or not op.supported(
            ra.tp_q_head_num, ra.tp_k_head_num, 64, wl
        ):
            continue
        shapes.add((wl, ra.tp_q_head_num, ra.tp_k_head_num))
    for wl, hq, hkv in sorted(shapes):
        _preload(op, wl, hq, hkv, device)


_fg = {"calls": 0, "stock": 0, "skip": {}}


def _fg_skip(why):
    _fg["skip"][why] = _fg["skip"].get(why, 0) + 1
    if _fg["skip"][why] == 1:
        logger.info("dswa v%s: full-gate kept the stock norm_gate (%s)", _VER, why)


def _is_full_layer(layer) -> bool:
    return layer.sliding_window_size is None or layer.sliding_window_size < 0


def _full_gate_takes(attn, qkv, forward_batch):
    """The fawx module when a full-attention layer's call runs with its gate slot armed, else None."""
    m = qkv.shape[0]
    if m == 0 or not forward_batch.forward_mode.is_target_verify():
        return None
    reqs = m // TOK
    if m % TOK or reqs < MIN_REQUESTS or reqs > MAX_REQUESTS:
        return None
    mod = _fawx()
    if mod is None:
        _fg_skip("fawx module absent")
        return None
    if not attn.use_o_gate:
        _fg_skip("no o-gate")
        return None
    if not attn.use_o_norm:
        _fg_skip("o-norm absent")
        return None
    return mod


def _full_gate(attn, positions, qkv, forward_batch, mod):
    """A full-attention layer: SGLang's steps of ``gated_attention`` with the fawx gate slot armed around ``attend``."""
    import torch

    q, k, v, o_gate, kv_stored = attn.qk_norm_store(positions, qkv, forward_batch)
    mod.arm_gate(o_gate, float(attn.norm_eps))
    try:
        output = attn.attend(q, k, v, forward_batch, kv_stored=kv_stored)
    finally:
        gated = mod.take_gate()
    if gated:
        _fg["calls"] += 1
        if _fg["calls"] == 1 or _fg["calls"] % 20000 == 0:
            logger.info(
                "dswa v%s: full-gate engaged %d calls (reqs=%d layer=%d capturing=%s width %d), stock %d, "
                "skips %s",
                _VER,
                _fg["calls"],
                qkv.shape[0] // TOK,
                attn.attn.layer_id,
                torch.cuda.is_current_stream_capturing(),
                mod.gate_vec(),
                _fg["stock"],
                _fg["skip"],
            )
        return output
    _fg["stock"] += 1
    return attn.o_norm_gate(output, o_gate)


def _gated_attention_around(
    original, attn, positions, qkv, forward_batch, *args, **kwargs
):
    # rows (the Hopper prefill tail's row subset) and any other argument: SGLang's gated_attention
    rows = args[0] if args else kwargs.get("rows")
    if rows is not None or len(args) > 1 or set(kwargs) - {"rows"} or not _on():
        return original(attn, positions, qkv, forward_batch, *args, **kwargs)
    if _is_full_layer(attn.attn):
        mod = _full_gate_takes(attn, qkv, forward_batch)
        if mod is None:
            return original(attn, positions, qkv, forward_batch)
        return _full_gate(attn, positions, qkv, forward_batch, mod)
    return _swa(original, attn, positions, qkv, forward_batch)


def _swa(original, attn, positions, qkv, forward_batch):
    """A sliding-window layer: the fused segment, or SGLang's gated_attention."""
    import torch

    try:
        ok = _eligible(attn, positions, qkv, forward_batch)
    except Exception as e:  # noqa: BLE001 - any surprise keeps the served path
        _skip(f"eligibility error {type(e).__name__}: {str(e)[:120]}")
        ok = None
    if ok is None:
        return original(attn, positions, qkv, forward_batch)
    view, kv_store, reqs = ok
    from .ops import swa_verify_attn as op

    layer = attn.attn
    hq, d = layer.tp_q_head_num, layer.head_dim
    hkv = kv_store[0].shape[1] // 64
    wl = int(layer.sliding_window_size)
    if not _built(op, wl, hq, hkv):
        _skip("not built at load")
        return original(attn, positions, qkv, forward_batch)
    m = qkv.shape[0]
    if (
        op.qk_class(m, hq, hkv) is None
        or qkv.stride(-1) != 1
        or qkv.data_ptr() % 16 != 0
        or qkv.stride(0) % 8 != 0
    ):
        _skip("qkv layout / row count")
        return original(attn, positions, qkv, forward_batch)
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=qkv.device)
    loc = kv_store[2][:m]
    if not loc.is_contiguous():
        loc = loc.contiguous()
    gate = qkv[:, (hq + 2 * hkv) * d :]
    eps = float(attn.norm_eps)
    op.swa_verify_attn(
        None,
        kv_store[0],
        kv_store[1],
        view.page_table,
        view.cache_seqlens[:reqs],
        wl,
        view.page_size,
        view.bmm1_scale,
        view.bmm2_scale,
        out=out.view(m, hq, d),
        gate=gate,
        norm_eps=eps,
        qkv=qkv,
        positions=positions,
        cos_sin=attn.rotary_emb.cos_sin_cache,
        cache_loc=loc,
        qk_eps=eps,
        num_q_heads=hq,
        **_knobs(reqs),
    )
    _st["calls"] += 1
    if _st["calls"] == 1 or _st["calls"] % 20000 == 0:
        logger.info(
            "dswa v%s: engaged %d calls (reqs=%d layer=%d capturing=%s knobs=%s), skips %s",
            _VER,
            _st["calls"],
            reqs,
            layer.layer_id,
            torch.cuda.is_current_stream_capturing(),
            _knobs(reqs),
            _st["skip"],
        )
    return out


def _eligible(attn, positions, qkv, forward_batch):
    """(verify view, kv_store, reqs) when the fused segment takes this call, else None."""
    import torch

    from sgl_nvidia_mega.muse_spark.components import attn_bindings

    layer = attn.attn
    if not forward_batch.forward_mode.is_target_verify():
        return None
    m = qkv.shape[0]
    if m == 0 or m % TOK:
        _skip("rows not a multiple of 8")
        return None
    reqs = m // TOK
    if reqs < MIN_REQUESTS or reqs > MAX_REQUESTS:
        if reqs > MAX_REQUESTS:
            _skip(f"requests {reqs} above MAX_REQUESTS {MAX_REQUESTS}")
        return None
    if attn.rotary_emb is None or not attn.use_qk_norm or not attn.use_o_gate:
        _skip("layer without rope / qk-norm / o-gate")
        return None
    if not attn.use_o_norm:
        _skip("o-norm absent")
        return None
    backend = attn_bindings.trtllm_mha_backend(exact=False)
    if backend is None:
        _skip("backend")
        return None
    view = attn_bindings.verify_view(backend, layer, forward_batch)
    if view is None or view.is_ragged_verify or view.max_seq_len_q != TOK:
        _skip("ragged / q_len != 8 verify")
        return None
    kv_store = attn.fused_kv_store(forward_batch)
    if kv_store is None or kv_store[0].dtype != torch.float8_e4m3fn:
        _skip("no fused FP8 kv store")
        return None
    if (
        view.k_cache is None
        or view.k_cache.data_ptr() != kv_store[0].data_ptr()
        or view.v_cache.data_ptr() != kv_store[1].data_ptr()
    ):
        _skip("read buffers != store buffers")
        return None
    if not (
        kv_store[0].is_contiguous()
        and kv_store[1].is_contiguous()
        and kv_store[2].dtype == torch.int64
        and kv_store[2].shape[0] >= m
    ):
        _skip("pool / cache_loc layout")
        return None
    cs = attn.rotary_emb.cos_sin_cache
    if not (
        positions is not None
        and positions.dtype == torch.int64
        and positions.is_contiguous()
        and positions.shape[0] == m
        and cs.dtype == torch.float32
        and cs.is_contiguous()
        and cs.shape[-1] == 64
        and cs.data_ptr() % 16 == 0
    ):
        _skip("positions / cos_sin")
        return None
    if layer.head_dim != 64 or layer.tp_q_head_num != 8 * (kv_store[0].shape[1] // 64):
        _skip("head shape")
        return None
    from .ops import swa_verify_attn as op

    if op.qk_arith() is None:
        _skip("Triton release not validated for the bitwise prologue")
        return None
    if not op.supported(
        layer.tp_q_head_num,
        kv_store[0].shape[1] // 64,
        64,
        int(layer.sliding_window_size),
    ):
        _skip("op unsupported shape")
        return None
    if view.kv_dtype != torch.float8_e4m3fn:
        _skip("backend dtype")
        return None
    return view, kv_store, reqs


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(TARGET, _gated_attention_around, HookType.AROUND)
    HOOK_REFUSAL = ""
    logger.info(
        "dswa plugin v%s: hooks registered (requests %d..%d; full-gate on)",
        _VER,
        MIN_REQUESTS,
        MAX_REQUESTS,
    )
