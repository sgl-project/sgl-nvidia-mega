"""dcl8q (DATTN-9 (a), msfp 12-04): TRT-LLM t48 swa_cl8q, the fused SWA verify block, on the fx-T TP8 D at B<=18.

Served TP8 D verify per sliding-window layer (46 of 62): qkv GEMM -> FusedQKNorm Triton qk_norm (q/k RMS norm + RoPE
+ FP8 Q + FP8 K/V store) -> trtllm-gen FMHA (window 2047, q_len 8) -> FusedRMSNormGate (JIT) -> o_proj.  With the hook
engaged the three middle kernels run as ONE launch of swa_cl8q (kernel.py: TRT's CUDA source vendored unmodified plus
layout glue G1-G5). Appended K/V bytes are bitwise those of the Triton qk_norm (lab d9lab); the attention arithmetic is
TRT's (FP8 QK, BF16 P / BF16 V into P.V, fp32 partials, 8 x 288-key partitions merged in fixed order: Q2, numerics.md
"DATTN-9 (a) CL8Q adoption"); the norm-gate rounds once at SGLang's point (SGL_EPI 1).
Engages only when: DCL8Q=1 (registers the hook), DCL8Q_ON (read per call, default 1; 0 = served path, the mab A twin),
SWA rope layer with qk-norm + weightless o-norm + o-gate, target-verify, non-ragged q_len 8, TRTLLMHAAttnBackend FP8
pool (read buffers == store buffers), k_scale / v_scale None, bmm2 == 1, DCL8Q_MIN <= requests <= DCL8Q_MAX
(defaults 12 / 18: one wave of 4-CTA clusters on 148 SMs; stock wins from B24, dattn8.md s3), kernel built before any
graph capture (built at the first eligible eager call: the warmup forward of the first captured size).
Anything else runs the original forward.  qkv_proj / o_proj are the original modules.
Env: DCL8Q=1; DCL8Q_ON (1); DCL8Q_MIN (12); DCL8Q_MAX (18); DCL8Q_EPI (1; 0 = TRT's epilogue, numerics arm only);
     DCL8Q_PDL (1). Stock-side qk_norm knobs on every layer (qkn_stock.py, Q1 bitwise, read per call):
     DCL8Q_QKBM=<block_m>[x<warps>] (Triton config override), DCL8Q_RD1A=1 (R-D1a: graph-input loads above gdc_wait).
Logs: "dcl8q plugin v0.1 loaded (md5 ..): hooks registered ..." (register), "dcl8q v0.1: kernel built ..." (once per process),
      "dcl8q v0.1: engaged reqs <n> (capture)" once per (process, request count) captured with the hook on,
      "dcl8q v0.1: engaged <calls> calls ..." (first engaged call + every 20000), "dcl8q v0.1: call kept on the served
      path (<why>)" once per reason, "dcl8q v0.1: not built before capture" (refusal: served path).
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("dcl8q")
_VER = "0.1"
TOK = 8
_st = {"calls": 0, "skip": {}, "cap": set(), "ker": None, "err": None}


def _env(k, d):
    return os.environ.get(k, d).strip()


def _cfg():
    """Read at every (eager / capture-time) call: mab twins switch os.environ around each capture."""
    return dict(on=_env("DCL8Q_ON", "1") not in ("", "0", "false", "False"), mn=int(_env("DCL8Q_MIN", "12")),
                mx=int(_env("DCL8Q_MAX", "18")), epi=int(_env("DCL8Q_EPI", "1")),
                pdl=_env("DCL8Q_PDL", "1") not in ("", "0", "false", "False"))


def _skip(why):
    _st["skip"][why] = _st["skip"].get(why, 0) + 1
    if _st["skip"][why] == 1:
        logger.warning("dcl8q v%s: call kept on the served path (%s)", _VER, why)


def _kernel(hkv, epi, capturing):
    k = _st["ker"]
    if k is not None and k[0] == (hkv, epi):
        return k[1]
    if capturing:
        _skip("not built before capture")
        return None
    if _st["err"]:
        return None
    from .kernel import CL8Q

    try:
        ker = CL8Q(hkv=hkv, sgl_epi=epi)
    except Exception as e:  # noqa: BLE001
        _st["err"] = f"{type(e).__name__}: {str(e)[:300]}"
        logger.warning("dcl8q v%s: kernel build failed, served path (%s)", _VER, _st["err"])
        return None
    _st["ker"] = ((hkv, epi), ker)
    logger.warning("dcl8q v%s: kernel built (hkv %d epi %d regs %d local %d smem %d src %s cubin %s)", _VER, hkv, epi,
                ker.regs, ker.lmem, ker.smem, ker.src_md5, ker.cubin_md5)
    return ker


def _eligible(self, positions, hidden_states, forward_batch, c):
    """(backend, kv_store, reqs, norm_gate eps, qk eps, bmm1) when the fused block takes this call, else None."""
    import torch
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.model_executor.forward_context import get_attn_backend

    layer = getattr(self, "attn", None)
    if layer is None or getattr(layer, "sliding_window_size", -1) is None or layer.sliding_window_size < 0:
        return None  # full-attention layer: not ours (silently)
    fm = forward_batch.forward_mode
    if not fm.is_target_verify():
        return None
    m = hidden_states.shape[0]
    if m == 0 or m % TOK:
        _skip("rows not a multiple of 8"); return None
    reqs = m // TOK
    if reqs < c["mn"] or reqs > c["mx"]:
        return None  # outside the dispatch range (silently: the stock path is the B > 18 / B < 12 dispatch)
    if self.rotary_emb is None or self._fused_qk_norm is None or not self.use_o_gate:
        _skip("layer without rope / qk-norm / o-gate"); return None
    on = self._o_norm_module
    if on is None or getattr(on, "has_weight", True):
        _skip("o-norm absent or weighted"); return None
    if int(layer.sliding_window_size) != 2047:
        _skip("window != 2047"); return None
    backend = get_attn_backend()
    if not isinstance(backend, TRTLLMHAAttnBackend):
        _skip("backend"); return None
    if backend.data_type != torch.float8_e4m3fn or getattr(backend, "page_size", 0) != 64:
        _skip("backend dtype / page size"); return None
    md = backend.forward_metadata
    if getattr(md, "is_ragged_verify", False) or getattr(md, "max_seq_len_q", TOK) != TOK:
        _skip("ragged / q_len != 8 verify"); return None
    if getattr(self.attn, "k_scale", None) is not None or getattr(self.attn, "v_scale", None) is not None:
        _skip("k/v scales"); return None
    kv_store = self._fused_kv_store(forward_batch)
    if kv_store is None or kv_store[0].dtype != torch.float8_e4m3fn:
        _skip("no fused FP8 kv store"); return None
    kvl = getattr(backend, "kv_layers", None)  # the FMHA's own read path (trtllm_mha_backend forward_extend)
    k_read, v_read = (kvl.read(layer.layer_id).kv() if kvl is not None
                      else backend.token_to_kv_pool.get_kv_buffer(layer.layer_id))
    if k_read.data_ptr() != kv_store[0].data_ptr() or v_read.data_ptr() != kv_store[1].data_ptr():
        _skip("read buffers != store buffers"); return None
    if not (kv_store[0].is_contiguous() and kv_store[1].is_contiguous() and kv_store[2].dtype == torch.int64
            and kv_store[2].shape[0] >= m):
        _skip("pool / cache_loc layout"); return None
    hkv = kv_store[0].shape[1] // 64
    if layer.head_dim != 64 or layer.tp_q_head_num != 8 * hkv or hkv not in (2, 4):
        _skip("head shape"); return None
    cs = self.rotary_emb.cos_sin_cache
    if not (positions is not None and positions.dtype == torch.int64 and positions.is_contiguous()
            and positions.shape[0] == m and cs.dtype == torch.float32 and cs.is_contiguous() and cs.shape[-1] == 64):
        _skip("positions / cos_sin"); return None
    bmm1, bmm2 = backend._get_bmm_scales(layer)
    if float(bmm2) != 1.0:
        _skip("bmm2 != 1"); return None
    pt = backend._get_layer_page_table(layer, forward_batch)
    sl = md.cache_seqlens_int32
    if pt is None or pt.dtype != torch.int32 or pt.stride(-1) != 1 or sl is None or sl.dtype != torch.int32 \
            or sl.shape[0] < reqs or pt.shape[0] < reqs:
        _skip("page table / seq lens"); return None
    eps = float(self._fused_o_norm_gate._eps)
    qk_eps = float(self._fused_qk_norm._eps)
    return backend, kv_store, reqs, eps, qk_eps, float(bmm1), pt, sl, hkv


def _fwd_around(orig, self, positions, hidden_states, forward_batch, *args, **kwargs):
    # 1207: MuseSpark1xDecoderLayer calls self_attn(positions, x, forward_batch, rows) (rows = the Hopper prefill
    # tail's logits rows, None elsewhere). rows None and no other argument = the 1119 call: the 1119 body unchanged;
    # anything else -> the stock 1207 forward (as the p1 1207 port).
    rows = args[0] if args else kwargs.get("rows")
    if rows is not None or len(args) > 1 or set(kwargs) - {"rows"}:
        return orig(self, positions, hidden_states, forward_batch, *args, **kwargs)
    return _fwd_around_1119(orig, self, positions, hidden_states, forward_batch)


def _fwd_around_1119(orig, self, positions, hidden_states, forward_batch):
    import torch

    c = _cfg()
    if not c["on"]:
        return orig(self, positions, hidden_states, forward_batch)
    try:
        ok = _eligible(self, positions, hidden_states, forward_batch, c)
    except Exception as e:  # noqa: BLE001 - any surprise keeps the served path
        _skip(f"eligibility error {type(e).__name__}: {str(e)[:120]}")
        ok = None
    if ok is None:
        return orig(self, positions, hidden_states, forward_batch)
    backend, kv_store, reqs, eps, qk_eps, bmm1, pt, sl, hkv = ok
    capturing = bool(torch.cuda.is_current_stream_capturing())
    ker = _kernel(hkv, c["epi"], capturing)
    if ker is None:
        return orig(self, positions, hidden_states, forward_batch)
    qkv, _ = self.qkv_proj(hidden_states)
    m = qkv.shape[0]
    layer = self.attn
    hq, d = layer.tp_q_head_num, layer.head_dim
    if qkv.dtype != torch.bfloat16 or qkv.stride(-1) != 1 or qkv.data_ptr() % 16 or qkv.stride(0) % 8 \
            or qkv.shape[1] != (2 * hq + 2 * hkv) * d:
        _skip("qkv layout")
        split_sizes = [self.q_size, self.kv_size, self.kv_size]
        q, k, v, o_gate = qkv.split(split_sizes + [self.q_size], dim=-1)
        q, k = self._fused_qk_norm(qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store)
        output = self.attn(q, k, v, forward_batch, save_kv_cache=False)
        output = self._fused_o_norm_gate(output, o_gate)
        output, _ = self.o_proj(output)
        return output
    out = torch.empty(m, hq * d, dtype=torch.bfloat16, device=qkv.device)
    loc = kv_store[2][:m]
    if not loc.is_contiguous():
        loc = loc.contiguous()
    ker.launch(qkv, kv_store[0], kv_store[1], pt, sl, self.rotary_emb.cos_sin_cache, positions, loc, out, reqs=reqs,
               num_q_heads=hq, sm_scale=bmm1, prep_eps=qk_eps, gate_eps=eps, pdl=c["pdl"])
    _st["calls"] += 1
    if capturing and reqs not in _st["cap"]:
        _st["cap"].add(reqs)
        logger.warning("dcl8q v%s: engaged reqs %d (capture) layer %d", _VER, reqs, layer.layer_id)
    if _st["calls"] == 1 or _st["calls"] % 20000 == 0:
        logger.info("dcl8q v%s: engaged %d calls (reqs=%d layer=%d capturing=%s cfg=%s), skips %s", _VER, _st["calls"],
                    reqs, layer.layer_id, capturing, c, _st["skip"])
    output, _ = self.o_proj(out)
    return output


def _pkg_md5():
    import hashlib

    h = hashlib.md5()
    d = os.path.dirname(os.path.abspath(__file__))
    for f in ("__init__.py", "kernel.py", "qkn_stock.py", "trt_swa_cl8q.cu"):
        h.update(open(os.path.join(d, f), "rb").read())
    return h.hexdigest()[:8]


def register():
    # WARNING level: register() runs before SGLang configures logging (INFO lines are dropped there, dswa class)
    if _env("DCL8Q", "0") in ("", "0", "false", "False"):
        logger.warning("dcl8q plugin v%s loaded (md5 %s): DCL8Q=0, inert", _VER, _pkg_md5())
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import qkn_stock

    qkn_stock.install()
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xAttention.forward", _fwd_around, HookType.AROUND)
    logger.warning("dcl8q plugin v%s loaded (md5 %s): hooks registered (%s; qk_norm knobs DCL8Q_QKBM=%r "
                   "DCL8Q_RD1A=%r at load)", _VER, _pkg_md5(), _cfg(), _env("DCL8Q_QKBM", ""), _env("DCL8Q_RD1A", "0"))
