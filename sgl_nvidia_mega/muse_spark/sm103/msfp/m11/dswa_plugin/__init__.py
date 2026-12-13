# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""dswa: the Muse Spark SWA-layer target-verify attention segment as ONE kernel launch, and the kGate merge on
full-attention layers.

Served TP8 D verify per sliding-window layer: qkv GEMM -> FusedQKNorm Triton `_qk_rms_norm_fwd_kernel` (per-head q/k
RMS norm + rope + e4m3 Q + FP8 K/V store) -> trtllm-gen FMHA (window 2047, q_len 8) -> norm_gate JIT -> o_proj. Here
the three middle kernels run as the vendored mega `swa_verify_attn` (``ops/``, JIT name dswa3n_swa_verify_attn) with
its qkv= prologue (bitwise = the Triton kernel for the row count under Triton 3.8.0 fused) and gate= epilogue (bitwise
= SGLang norm_gate, weightless); attention arithmetic = e4m3 P like trtllm-gen, fp32 accumulation order differs.
KV rows stored by the prologue == Triton's (bitwise). Engages only on: SWA rope layer with qk-norm + weightless o-norm
+ o-gate, target-verify, non-ragged q_len 8, TRTLLMHAAttnBackend FP8 pool (read buffers == store buffers),
MIN_REQUESTS <= requests <= MAX_REQUESTS, module preloaded before any graph capture. Anything else runs the original
forward. qkv_proj / o_proj calls are the original modules (m11's dense dispatch hook still applies to both).
Launch knobs per request count (outputs bitwise equal either way): programmatic dependent launch + staging at
PDL_REQUESTS; early trigger at EARLY_TRIGGER_PDL (under PDL) and EARLY_TRIGGER_PLAIN (plain launch: the kernel
triggers griddepcontrol.launch_dependents where the dependency wait would be, so the PDL-launched o_proj streams its
weights under the attention); side K/V warps at KV_SIDE_REQUESTS.

Full-attention layers (target-verify, MIN_REQUESTS..MAX_REQUESTS requests): MuseSpark1xAttention.forward statement
for statement, arming the fawx module's gate slot (``overlays.fawx_module().arm_gate``: o_gate slice of qkv + the
layer's norm_gate eps) right before self.attn; when fawx took it (``take_gate``) the attention output is already
y = norm_gate(x, g) (kGate merge, bitwise) and FusedRMSNormGate is skipped, otherwise (tgen16 path / fawx ineligible /
kGate not built before capture) the stock norm_gate runs. Needs fawx's gate kernels preloaded (fawx PRELOAD_GATES).

Slot ``dswa`` (``msfp.slot_on``): the hook registers on every GB300 and passes through unless the slot runs (its rule:
``runtime/slots.py``).

Logs: "dswa v0.4: engaged ..." / "full-gate engaged ..." (first engaged call per process + every 20000).
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/layers/attention/trtllm_mha_backend.py": ("TRTLLMHAAttnBackend",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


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


def _preload(op, wl, hq, hkv, device):
    """Build + launch once every module MIN_REQUESTS..MAX_REQUESTS uses (outside any capture)."""
    import torch

    key0 = tuple(
        _keys(op, n, wl, hq, hkv) for n in range(MIN_REQUESTS, MAX_REQUESTS + 1)
    )
    if key0 in _st["preloaded"] or all(k in op._loaded for k in key0):
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    page = 64
    for reqs in range(MIN_REQUESTS, MAX_REQUESTS + 1):
        m = reqs * TOK
        q = torch.zeros(m, hq, 64, dtype=torch.float8_e4m3fn, device=device)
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
    _st["preloaded"].add(key0)
    logger.info(
        "dswa v%s: preloaded requests %d..%d (wl %d, hq %d, hkv %d)",
        _VER,
        MIN_REQUESTS,
        MAX_REQUESTS,
        wl,
        hq,
        hkv,
    )
    return True


_fg = {"calls": 0, "stock": 0, "skip": {}}


def _fg_skip(why):
    _fg["skip"][why] = _fg["skip"].get(why, 0) + 1
    if _fg["skip"][why] == 1:
        logger.info("dswa v%s: full-gate kept the stock norm_gate (%s)", _VER, why)


def _fg_fwd(orig, self, positions, hidden_states, forward_batch):
    """A full-attention layer: the stock forward with the fawx gate slot armed; None = not ours (caller runs on)."""
    import torch

    layer = getattr(self, "attn", None)
    if layer is None or not (
        getattr(layer, "sliding_window_size", -1) is None
        or layer.sliding_window_size < 0
    ):
        return None  # SWA layer: DSWA's (or the served path)
    m = hidden_states.shape[0]
    if m == 0 or not forward_batch.forward_mode.is_target_verify():
        return None
    reqs = m // TOK
    if m % TOK or reqs < MIN_REQUESTS or reqs > MAX_REQUESTS:
        return None
    mod = _fawx()
    if mod is None or not hasattr(mod, "arm_gate"):
        _fg_skip("fawx module absent or without the gate slot")
        return None
    if not self.use_o_gate:
        _fg_skip("no o-gate")
        return None
    on = self._o_norm_module
    if on is None or getattr(on, "has_weight", True):
        _fg_skip("o-norm absent or weighted")
        return None
    eps = float(self._fused_o_norm_gate._eps)
    # MuseSpark1xAttention.forward (muse_spark.py, pinned revisions), statement for statement, gate slot armed
    qkv, _ = self.qkv_proj(hidden_states)
    split_sizes = [self.q_size, self.kv_size, self.kv_size]
    q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
    fuse_rope = self._fused_qk_norm is not None and self.rotary_emb is not None
    kv_store = (
        self._fused_kv_store(forward_batch)
        if self._fused_qk_norm is not None and (self.rotary_emb is None or fuse_rope)
        else None
    )
    if fuse_rope:
        q, k = self._fused_qk_norm(
            qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store
        )
    elif self._fused_qk_norm is not None:
        q, k = self._fused_qk_norm(qkv, kv_store=kv_store)
    if self.rotary_emb is not None and not fuse_rope:
        q, k = self.rotary_emb(positions, q, k)
    mod.arm_gate(o_gate, eps)
    output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
    gated = mod.take_gate()
    if gated:
        _fg["calls"] += 1
        if _fg["calls"] == 1 or _fg["calls"] % 20000 == 0:
            logger.info(
                "dswa v%s: full-gate engaged %d calls (reqs=%d layer=%d capturing=%s width %d), stock %d, "
                "skips %s",
                _VER,
                _fg["calls"],
                reqs,
                layer.layer_id,
                torch.cuda.is_current_stream_capturing(),
                mod.gate_vec(),
                _fg["stock"],
                _fg["skip"],
            )
    else:
        _fg["stock"] += 1
        output = self._fused_o_norm_gate(output, o_gate)
    output, _ = self.o_proj(output)
    return output


def _fwd_around(orig, self, positions, hidden_states, forward_batch, *args, **kwargs):
    # MuseSpark1xAttention.forward(positions, hidden_states, forward_batch, rows=None) (rows: last-layer row select)
    # runs glue.run_attention (the Hopper FA3 path; None on the TRT-LLM MHA backend these hooks require) ahead of the
    # body below. rows None and no other argument: the body below; anything else runs the stock forward.
    rows = args[0] if args else kwargs.get("rows")
    if rows is not None or len(args) > 1 or set(kwargs) - {"rows"} or not _on():
        return orig(self, positions, hidden_states, forward_batch, *args, **kwargs)
    return _fwd_body(orig, self, positions, hidden_states, forward_batch)


def _fwd_body(orig, self, positions, hidden_states, forward_batch):
    import torch

    try:
        r = _fg_fwd(orig, self, positions, hidden_states, forward_batch)
    except Exception as e:  # noqa: BLE001
        mod = _fawx()
        if mod is not None and hasattr(mod, "take_gate"):
            mod.take_gate()
        _fg_skip(f"error {type(e).__name__}: {str(e)[:120]}")
        r = None
    if r is not None:
        return r
    try:
        ok = _eligible(self, positions, hidden_states, forward_batch)
    except Exception as e:  # noqa: BLE001 - any surprise keeps the served path
        _skip(f"eligibility error {type(e).__name__}: {str(e)[:120]}")
        ok = None
    if ok is None:
        return orig(self, positions, hidden_states, forward_batch)
    backend, kv_store, reqs, eps, qk_eps = ok
    from .ops import swa_verify_attn as op

    layer = self.attn
    hq, d = layer.tp_q_head_num, layer.head_dim
    hkv = kv_store[0].shape[1] // 64
    wl = int(layer.sliding_window_size)
    if not _preload(op, wl, hq, hkv, hidden_states.device):
        _skip("not preloaded before capture")
        return orig(self, positions, hidden_states, forward_batch)
    qkv, _ = self.qkv_proj(hidden_states)
    m = qkv.shape[0]
    if (
        op.qk_class(m, hq, hkv) is None
        or qkv.stride(-1) != 1
        or qkv.data_ptr() % 16 != 0
        or qkv.stride(0) % 8 != 0
    ):
        _skip("qkv layout / row count")
        o = qkv  # recompute nothing: fall back by finishing the stock way on this qkv
        return _stock_tail(self, positions, o, forward_batch)
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    md = backend.forward_metadata
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=qkv.device)
    loc = kv_store[2][:m]
    if not loc.is_contiguous():
        loc = loc.contiguous()
    gate = qkv[:, (hq + 2 * hkv) * d :]
    op.swa_verify_attn(
        None,
        kv_store[0],
        kv_store[1],
        backend._get_layer_page_table(layer, forward_batch),
        md.cache_seqlens_int32[:reqs],
        wl,
        backend.page_size,
        bmm1,
        bmm2,
        out=out.view(m, hq, d),
        gate=gate,
        norm_eps=eps,
        qkv=qkv,
        positions=positions,
        cos_sin=self.rotary_emb.cos_sin_cache,
        cache_loc=loc,
        qk_eps=qk_eps,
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
    output, _ = self.o_proj(out)
    return output


def _stock_tail(self, positions, qkv, forward_batch):
    """The original forward from the qkv projection output on (same calls as MuseSpark1xAttention.forward)."""
    split_sizes = [self.q_size, self.kv_size, self.kv_size]
    q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
    kv_store = self._fused_kv_store(forward_batch)
    q, k = self._fused_qk_norm(
        qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store
    )
    output = self.attn(q, k, v, forward_batch, save_kv_cache=kv_store is None)
    output = self._fused_o_norm_gate(output, o_gate)
    output, _ = self.o_proj(output)
    return output


def _eligible(self, positions, hidden_states, forward_batch):
    """(backend, kv_store, reqs, norm_gate eps, qk eps) when the fused segment takes this call, else None."""
    import torch
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    layer = getattr(self, "attn", None)
    if (
        layer is None
        or getattr(layer, "sliding_window_size", -1) is None
        or layer.sliding_window_size < 0
    ):
        return None  # full-attention layer: not ours (silently)
    fm = forward_batch.forward_mode
    if not fm.is_target_verify():
        return None
    m = hidden_states.shape[0]
    if m == 0 or m % TOK:
        _skip("rows not a multiple of 8")
        return None
    reqs = m // TOK
    if reqs < MIN_REQUESTS or reqs > MAX_REQUESTS:
        if reqs > MAX_REQUESTS:
            _skip(f"requests {reqs} above MAX_REQUESTS {MAX_REQUESTS}")
        return None
    if self.rotary_emb is None or self._fused_qk_norm is None or not self.use_o_gate:
        _skip("layer without rope / qk-norm / o-gate")
        return None
    on = self._o_norm_module
    if on is None or getattr(on, "has_weight", True):
        _skip("o-norm absent or weighted")
        return None
    backend = get_attn_backend()
    if not isinstance(backend, TRTLLMHAAttnBackend):
        _skip("backend")
        return None
    md = backend.forward_metadata
    if (
        getattr(md, "is_ragged_verify", False)
        or getattr(md, "max_seq_len_q", TOK) != TOK
    ):
        _skip("ragged / q_len != 8 verify")
        return None
    kv_store = self._fused_kv_store(forward_batch)
    if kv_store is None or kv_store[0].dtype != torch.float8_e4m3fn:
        _skip("no fused FP8 kv store")
        return None
    k_read, v_read = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    if (
        k_read.data_ptr() != kv_store[0].data_ptr()
        or v_read.data_ptr() != kv_store[1].data_ptr()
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
    cs = self.rotary_emb.cos_sin_cache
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
    if backend.data_type != torch.float8_e4m3fn:
        _skip("backend dtype")
        return None
    eps = float(self._fused_o_norm_gate._eps)
    qk_eps = float(self._fused_qk_norm._eps)
    return backend, kv_store, reqs, eps, qk_eps


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xAttention.forward",
        _fwd_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.info(
        "dswa plugin v%s: hooks registered (requests %d..%d; full-gate on)",
        _VER,
        MIN_REQUESTS,
        MAX_REQUESTS,
    )
