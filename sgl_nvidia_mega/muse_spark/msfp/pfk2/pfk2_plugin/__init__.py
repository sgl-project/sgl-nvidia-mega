"""PFKERN-2 SGLang plugin: head all-to-all (Ulysses) o_proj for the Muse Spark SP prefill.

Loaded through the ``sglang.srt.plugins`` entry point (dist-info next to this package); put the parent dir on
PYTHONPATH. Default off: loading the plugin alone changes nothing.

  PFK2_HEAD_A2A_OPROJ=1   In an SP prefill (TP4 SP + MegaMoE) attention runs head-parallel on all M rows, and the stock
                          o_proj is a K-split GEMM whose [M, 8192] partials are reduce-scattered back to the SP row
                          shard (fused CuTe DSL GEMM-RS, 402 MB NVLink egress per rank per layer, ~845 us/L at M=32k).
                          With this switch:
                            1. norm_gate writes its [M, 2048] output straight into a symmetric buffer S (double-
                               buffered by layer parity) and flags "ready" to every peer (cuStreamWriteValue32, fenced);
                            2. main stream: Y = S[my rows] @ W_r^T (my own heads, K=2048: no wait, no transfer);
                            3. copy stream: wait each peer's flag, copy-engine 2D pull of my row block of the peer's
                               heads (101 MB per rank, 4x less than the RS) into A_rem [ms, 3*2048];
                            4. main stream: Y += A_rem @ W_rem^T (K=6144, beta=1) once the pulls land.
                          W_rem = this rank's remote o_proj blocks [8192, 6144] (see PFK2_OPROJ_WREM for where they
                          live); the stock shard is used unchanged by step 2 and by the stock path.
                          Numerics: same products, fp32 accumulation, output rounded to bf16 twice (after step 2 and 4)
                          instead of 4 bf16 partials summed by the multimem RS: rounding/accumulation order only (Q2).
  PFK2_OPROJ_WREM=prefetch|replica   prefetch (default): the o_proj shards move into one symmetric buffer at load (no
                          copy kept) and each layer's W_rem is pulled from the peers by the copy engine during the
                          previous layer's o_proj (100 MB/layer, queued behind the activation pulls, joined inside the
                          call); +0.2 GB/GPU of W_rem slots, measured KV -1.9% (8.78M -> 8.61M tokens at TP4; the rest
                          is caching-allocator segments the freed shards leave pinned). About +1.2 ms per 32k chunk vs
                          replica (keeps ~92% of the saving). replica: W_rem replicated per layer (+6.24 GB/GPU at TP4,
                          KV -6.9%). Same GEMM operands, so the two modes are bit-identical (exact-stack A/B 0.0000).
  PFK2_OPROJ_MIN_TOKENS=4096  passes with fewer tokens keep the stock GEMM-RS.
  PFK2_OPROJ_MAX_TOKENS=32768 largest pass (buffer size; larger passes keep the stock path).
  PFK2_CHECK=N            on the first N eligible EAGER passes with non-zero input (warmup excluded) also run the stock GEMM-RS on the same input and an fp32
                          reference on 256 rows; log max/mean |diff| of both vs the reference. Validation only.

  PFK2_QK_FOLD=1          Prefill (EXTEND / MIXED, TRT-LLM MHA backend, FP8 KV, unit KV scales): the per-head q/k RMS norm
                          (+ rope) leaves the captured graph segment; FusedQKNorm returns the raw q/k slices of qkv and the
                          eager attention break runs one kernel (qkfold.py) that norms, ropes, quantizes q to FP8 and writes
                          the FP8 K/V cache rows, replacing the stock norm kernel + fused_fp8_qkv_kv_cache. Real rows only
                          (the stock norm ran on the padded bucket). Raw slices are recognised by their qkv row stride (a
                          normed k is contiguous), so no per-capture state is kept. Same rounding steps as the stock pair;
                          only fp32 reduction order / contraction can differ (Q2).
  PFK2_QK_MIN_TOKENS=2048  smaller passes (bucket rows) keep the stock pair: the fold launches from Python in the eager
                          break (Triton launcher, ~20 us host per layer), which only hides behind large passes.
  PFK2_QK_BT / PFK2_QK_WARPS   kernel tile (tokens per program, default 1) and warps (default: 4 rope, 2 NoPE).

Hooks (no file overlay):
  AFTER   sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.post_load_weights   build W_rem + symmetric buffers
  AROUND  sglang.srt.models.muse_spark.MuseSpark1xAttention.forward                arm the path for this layer
  AROUND  sglang.kernels.ops.layernorm.muse_spark_norm_gate.FusedRMSNormGate.forward_jit   write into S
  AROUND  sglang.srt.layers.layernorm_sp.row_parallel_gbar_matmul                  head-A2A o_proj when input is S
QK fold hooks (PFK2_QK_FOLD=1):
  AROUND  ...muse_spark_qk_norm_rope_store.FusedQKNorm.forward_triton                defer: return raw q / k views
  AROUND  ...trtllm_mha_backend.TRTLLMHAAttnBackend._fused_fp8_qkv_kv_cache          fused norm/rope/FP8/cache store
  AROUND  ...trtllm_mha_backend.TRTLLMHAAttnBackend.forward_extend                   safety net: materialize the norm if
                                                                                     the fused FP8 store will not run
Every eligibility test depends only on shapes and static state, identical on all TP ranks (a split decision would
deadlock: the stock path syncs with a symm-mem barrier, this one with per-peer flags). CUDA-graph safe: buffers are
allocated at load; the side stream forks and joins inside one call; memops/memcpys capture as graph nodes.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("pfk2_plugin")

_RT = None              # runtime state (buffers, peers), built after weight load
_ARM = None             # (attention module, M) for the attention forward in flight
_QK = None              # (attention module, positions, forward_batch) for the attention forward in flight (QK fold)
_QKL = {}               # id(RadixAttention) -> (attention module, q size, kv size, qkv row stride) for Muse Spark layers
_STATE = {"applied": 0, "checked": 0, "armed": 0, "fallback_ng": 0, "qk_defer": 0, "qk_fold": 0, "qk_mat": 0}


def _on(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    return int(v) if v else default


def _ok(res):
    st = res[0] if isinstance(res, tuple) else res
    if int(st) != 0:
        raise RuntimeError(f"pfk2: CUDA call failed: {res}")


class _Runtime:
    def __init__(self, layers):
        import torch
        import torch.distributed as dist
        import torch.distributed._symmetric_memory as symm_mem

        from sglang.srt.runtime_context import get_parallel

        tp = get_parallel().tp_group
        self.group = tp.device_group
        self.R = dist.get_world_size(self.group)
        self.r = dist.get_rank(self.group)
        a0 = layers[0].self_attn
        self.KL = int(a0.num_heads * a0.head_dim)
        self.N = int(a0.hidden_size)
        dev = a0.o_proj.weight.device
        self.dev = dev
        mx = _env_int("PFK2_OPROJ_MAX_TOKENS", 32768)
        self.ms_max = (mx + self.R - 1) // self.R
        self.Mmax = self.ms_max * self.R
        bf = torch.bfloat16
        self.S = symm_mem.empty((2, self.Mmax, self.KL), dtype=bf, device=dev)
        self.hS = symm_mem.rendezvous(self.S, self.group)
        self.nslot = max(int(l.self_attn.layer_idx) for l in layers) + 1
        self.F = symm_mem.empty((self.nslot * self.R,), dtype=torch.int32, device=dev)
        self.F.zero_()
        self.hF = symm_mem.rendezvous(self.F, self.group)
        self.peerS = [int(p) for p in self.hS.buffer_ptrs]
        self.peerF = [int(p) for p in self.hF.buffer_ptrs]
        self.slot_bytes = self.Mmax * self.KL * 2
        self.Arem = torch.empty((self.ms_max, (self.R - 1) * self.KL), dtype=bf, device=dev)
        self.cs = torch.cuda.Stream(device=dev)
        self.wmode = os.environ.get("PFK2_OPROJ_WREM", "prefetch")
        assert self.wmode in ("replica", "prefetch"), self.wmode
        nbytes = 0
        if self.wmode == "prefetch":
            # o_proj shards move into one symmetric buffer (the stock path keeps using them through .data, same
            # values); peers' shards are pulled per layer into a 2-slot W_rem buffer one layer ahead. Net memory
            # +2 x 100 MB instead of +6.2 GB.
            self.W = symm_mem.empty((self.nslot, self.N, self.KL), dtype=bf, device=dev)
            self.hW = symm_mem.rendezvous(self.W, self.group)
            self.peerW = [int(p) for p in self.hW.buffer_ptrs]
            self.wl_bytes = self.N * self.KL * 2
            for layer in layers:
                a = layer.self_attn
                w = a.o_proj.weight
                assert tuple(w.shape) == (self.N, self.KL) and w.dtype == bf, (tuple(w.shape), w.dtype)
                self.W[int(a.layer_idx)].copy_(w.data)
                w.data = self.W[int(a.layer_idx)]
                a._pfk2_wrem = None
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.Wbuf = torch.empty((2, self.N, (self.R - 1) * self.KL), dtype=bf, device=dev)
            self.wbuf_layer = [-1, -1]
            self.last_idx = 1 << 30
            self.idx_set = {int(l.self_attn.layer_idx) for l in layers}
            nbytes = self.Wbuf.numel() * 2
        else:
            for layer in layers:
                a = layer.self_attn
                w = a.o_proj.weight.data
                assert tuple(w.shape) == (self.N, self.KL) and w.dtype == bf, (tuple(w.shape), w.dtype)
                full = torch.empty((self.R, self.N, self.KL), dtype=bf, device=dev)
                dist.all_gather_into_tensor(full, w.contiguous(), group=self.group)
                a._pfk2_wrem = torch.cat([full[(self.r + j) % self.R] for j in range(1, self.R)], dim=1).contiguous()
                nbytes += a._pfk2_wrem.numel() * 2
                del full
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        logger.warning("pfk2: head-A2A o_proj ready: R=%d r=%d layers=%d KL=%d N=%d Mmax=%d; W_rem mode %s, extra "
                       "%.2f GB/GPU, S %.2f GB symm, A_rem %.2f GB", self.R, self.r, len(layers), self.KL, self.N,
                       self.Mmax, self.wmode, nbytes / 1e9, self.S.numel() * 2 / 1e9, self.Arem.numel() * 2 / 1e9)

    def pull_w(self, css_stream: int, idx: int):
        """Copy-engine pull of the peers' o_proj shards of layer idx into W_rem slot idx % 2 (prefetch mode)."""
        from cuda.bindings import runtime as cudart
        d2d = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice
        R, r, KL, N = self.R, self.r, self.KL, self.N
        dst = self.Wbuf[idx % 2]
        dpitch = (R - 1) * KL * 2
        for j in range(1, R):
            q = (r + j) % R
            _ok(cudart.cudaMemcpy2DAsync(dst.data_ptr() + (j - 1) * KL * 2, dpitch, self.peerW[q] + idx * self.wl_bytes,
                                         KL * 2, KL * 2, N, d2d, css_stream))
        self.wbuf_layer[idx % 2] = idx

    def s_view(self, slot: int, m: int):
        return self.S[slot % 2][:m]


def _post_load_after(result, self, *args, **kwargs):
    global _RT
    if _RT is not None:
        return None
    try:
        from sglang.srt.layers import layernorm_sp
        from sglang.srt.runtime_context import get_parallel
        if not layernorm_sp.layernorm_sp_enabled() or get_parallel().tp_group.world_size not in (2, 4, 8):
            logger.warning("pfk2: head-A2A o_proj not built (SP off or tp not in 2/4/8)")
            return None
        layers = [l for l in self.model.language_model.layers if hasattr(l, "self_attn")]
        _RT = _Runtime(layers)
    except Exception:
        logger.exception("pfk2: head-A2A o_proj setup failed; stock path stays")
        _RT = None
    return None


def _eligible_attn(attn, m: int) -> bool:
    if _RT is None or not hasattr(attn, "_pfk2_wrem"):
        return False
    from sglang.srt.runtime_context import get_forward
    if not get_forward().sp_active:
        return False
    return _env_int("PFK2_OPROJ_MIN_TOKENS", 4096) <= m <= _RT.Mmax


def _attn_forward_around(original, self, positions, hidden_states, forward_batch, *args, **kwargs):
    global _ARM, _QK
    # p1207: 1207 passes rows (4th positional; last-layer row select, Hopper / glue paths only) -> stock forward
    if (args and args[0] is not None) or kwargs.get("rows") is not None:
        return original(self, positions, hidden_states, forward_batch, *args, **kwargs)
    if _ARM is not None or _QK is not None or hidden_states.shape[0] == 0:
        return original(self, positions, hidden_states, forward_batch, *args, **kwargs)
    arm = None
    if _on("PFK2_HEAD_A2A_OPROJ"):
        from sglang.srt.layers.layernorm_sp import sp_num_tokens
        from sglang.srt.runtime_context import get_forward
        m = int(sp_num_tokens()) if get_forward().sp_active else 0
        if _eligible_attn(self, m):
            arm = (self, m)
    qk = (self, positions, forward_batch) if _on("PFK2_QK_FOLD") else None
    if arm is None and qk is None:
        return original(self, positions, hidden_states, forward_batch, *args, **kwargs)
    _ARM, _QK = arm, qk
    try:
        return original(self, positions, hidden_states, forward_batch, *args, **kwargs)
    finally:
        _ARM = None
        _QK = None


# ---------------------------------------------------------------- QK fold (item 2)
def _pow2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


def _qk_defer_ok(attn, op, fb, qkv, positions, cos_sin) -> bool:
    import torch
    from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_memory
    if fb is None or fb.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return False
    if (qkv.dim() != 2 or qkv.dtype != torch.bfloat16 or qkv.stride(-1) != 1
            or qkv.shape[0] < _env_int("PFK2_QK_MIN_TOKENS", 2048)):
        return False
    nq, nkv, d = op._num_q_heads, op._num_kv_heads, op._head_dim
    if not (_pow2(nq) and _pow2(nkv) and _pow2(d)) or qkv.stride(0) <= (nq + 2 * nkv) * d:
        return False
    if positions is not None:
        if (cos_sin is None or cos_sin.dtype != torch.float32 or not cos_sin.is_contiguous()
                or cos_sin.shape[-1] != d or positions.dim() != 1
                or fb.positions is None or positions.data_ptr() != fb.positions.data_ptr()):
            return False
    backend = get_attn_backend()
    if (not isinstance(backend, TRTLLMHAAttnBackend) or backend.data_type != torch.float8_e4m3fn
            or backend.is_xqa_impl or backend._forward_extend_uses_native_fp4(fb)):
        return False
    ra = attn.attn
    if ra.k_scale is not None or ra.v_scale is not None or is_cp_active(fb):
        return False
    if getattr(fb, "dcp_kv_mask", None) is not None or get_memory().enable_unified_memory:
        return False
    return True


def _qknorm_triton_around(original, self, qkv, positions=None, cos_sin_cache=None, kv_store=None):
    ctx = _QK
    if (ctx is None or ctx[0]._fused_qk_norm is not self or kv_store is not None
            or not _qk_defer_ok(ctx[0], self, ctx[2], qkv, positions, cos_sin_cache)):
        return original(self, qkv, positions, cos_sin_cache, kv_store)
    attn = ctx[0]
    qs, ks = self._num_q_heads * self._head_dim, self._num_kv_heads * self._head_dim
    _QKL[id(attn.attn)] = (attn, qs, ks, int(qkv.stride(0)))
    _STATE["qk_defer"] += 1
    if _STATE["qk_defer"] == 1:
        logger.warning("pfk2: qk fold: deferring q/k norm to the attention break (layer %d, rows %d, stride %d, rope %s)",
                       attn.layer_idx, qkv.shape[0], qkv.stride(0), positions is not None)
    return qkv[:, :qs], qkv[:, qs:qs + ks]


def _qk_raw(layer, q, k):
    """(attention module, q size, kv size, stride) if q / k are the raw qkv slices a deferral returned, else None."""
    e = _QKL.get(id(layer)) if _QKL and k is not None else None
    if e is None or k.stride(0) != e[3]:
        return None
    if q is not None and (q.stride(0) != e[3] or q.data_ptr() != k.data_ptr() - e[1] * q.element_size()):
        return None
    return e


def _qk_materialize(e, q, k, forward_batch):
    attn, qs, ks, stride = e
    n = k.shape[0]
    qkv = q.as_strided((n, qs + 2 * ks), (stride, 1))
    op = attn._fused_qk_norm
    if attn.rotary_emb is not None:
        qn, kn = op._forward_triton(qkv, forward_batch.positions[:n], attn.rotary_emb.cos_sin_cache)
    else:
        qn, kn = op._forward_triton(qkv)
    return qn, kn.view(k.shape)


def _fp8_store_around(original, self, q, k, v, layer, forward_batch):
    e = _qk_raw(layer, q, k)
    if e is None:
        return original(self, q, k, v, layer, forward_batch)
    if q is None or layer.k_scale is not None or layer.v_scale is not None:
        raise RuntimeError("pfk2 qk fold: deferred q/k reached the FP8 store without q or with KV scales")
    from sglang.kernels.jit.utils import is_arch_support_pdl
    from .qkfold import qk_fold
    attn, qs, ks, stride = e
    op = attn._fused_qk_norm
    n = k.shape[0]
    cache_loc = self._get_layer_cache_loc(layer, forward_batch)
    assert cache_loc.shape[0] >= n, (cache_loc.shape, n)
    k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
    rope = attn.rotary_emb is not None
    out = qk_fold(q, stride, n, op._num_q_heads, op._num_kv_heads, op._head_dim, op._eps,
                  k_cache.view(-1, ks), v_cache.view(-1, ks), cache_loc,
                  forward_batch.positions[:n] if rope else None, attn.rotary_emb.cos_sin_cache if rope else None,
                  bt=_env_int("PFK2_QK_BT", 1), num_warps=_env_int("PFK2_QK_WARPS", 0) or None,
                  pdl=is_arch_support_pdl())
    _STATE["qk_fold"] += 1
    if _STATE["qk_fold"] == 1 or _STATE["qk_fold"] % 50000 == 0:
        logger.warning("pfk2: qk fold applied (n=%d, layer %d, rows %d, rope %s)", _STATE["qk_fold"], layer.layer_id,
                       n, rope)
    return out


def _extend_around(original, self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
    e = _qk_raw(layer, q, k)
    if e is not None:
        fused = (self._should_use_fused_fp8_path(save_kv_cache, k, forward_batch) and not self.is_xqa_impl
                 and not self._forward_extend_uses_native_fp4(forward_batch)
                 and layer.k_scale is None and layer.v_scale is None)
        if not fused:
            q, k = _qk_materialize(e, q, k, forward_batch)
            _STATE["qk_mat"] += 1
            if _STATE["qk_mat"] == 1:
                logger.warning("pfk2: qk fold: materialized the deferred norm (fused FP8 store not taken), layer %d",
                               layer.layer_id)
    return original(self, q, k, v, layer, forward_batch, save_kv_cache, **kwargs)


def _norm_gate_jit_around(original, self, x, g=None, *args, **kwargs):
    arm = _ARM
    if (arm is None or arm[0]._fused_o_norm_gate is not self or x.ndim != 2 or int(x.shape[0]) != arm[1]
            or int(x.shape[1]) != _RT.KL or x.numel() == 0 or args or kwargs):
        if arm is not None and arm[0]._fused_o_norm_gate is self:
            _STATE["fallback_ng"] += 1
        return original(self, x, g, *args, **kwargs)
    from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
    self._ensure_cached_weight()
    m = arm[1]
    out = _RT.s_view(arm[0].layer_idx, m)
    rms_norm_gate(x, g if self._use_o_gate else None, self._effective_weight, head_dim=self._head_dim,
                  eps=self._eps, has_norm=self._use_o_norm, out=out)
    _STATE["armed"] += 1
    return out


def _check(stock, linear, x_s, y, m, ms, wrem):
    """Eager validation: stock GEMM-RS on the same input + fp32 reference on 256 rows of this rank's block."""
    import torch
    import torch.distributed as dist
    R, r, KL = _RT.R, _RT.r, _RT.KL
    torch.cuda.synchronize()
    dist.barrier(group=_RT.group)
    x = x_s.contiguous().clone()
    y_stock = stock(linear, x, None)
    torch.cuda.synchronize()
    n = min(256, ms)
    loc = _RT.S[linear._pfk2_attn_layer % 2][r * ms:r * ms + n].float()
    ref = loc @ linear.weight.float().t() + _RT.Arem[:n].float() @ wrem.float().t()
    em = (y[:n].float() - ref).abs()
    es = (y_stock[:n].float() - ref).abs()
    d = (y.float() - y_stock.float()).abs()
    live = torch.tensor([1 if float(ref.abs().mean()) > 0 else 0], device=y.device)
    dist.all_reduce(live, op=dist.ReduceOp.MIN, group=_RT.group)
    if not int(live):                   # capture warmup runs on zero inputs: not evidence, do not count
        return
    logger.warning("pfk2-check rank %d pass %d: M %d rows %d | head-A2A vs fp32ref max %.4g mean %.4g | stock GEMM-RS vs "
                   "fp32ref max %.4g mean %.4g | A2A vs stock max %.4g mean %.4g n_diff %d/%d | |y| mean %.4g",
                   r, _STATE["checked"] + 1, m, ms, float(em.max()), float(em.mean()), float(es.max()),
                   float(es.mean()), float(d.max()), float(d.mean()), int((d > 0).sum()), d.numel(),
                   float(ref.abs().mean()))
    _STATE["checked"] += 1


def _gbar_around(original, linear, input_, bias, *args, **kwargs):
    arm = _ARM
    if (arm is None or arm[0].o_proj is not linear or bias is not None or args or kwargs or input_.ndim != 2
            or int(input_.shape[0]) != arm[1]):
        return original(linear, input_, bias, *args, **kwargs)
    attn, m = arm
    sv = _RT.s_view(attn.layer_idx, m)
    if input_.data_ptr() != sv.data_ptr():
        return original(linear, input_, bias, *args, **kwargs)
    import torch
    from cuda.bindings import driver as cu
    from cuda.bindings import runtime as cudart

    R, r, KL = _RT.R, _RT.r, _RT.KL
    slot = int(attn.layer_idx)
    ms = (m + R - 1) // R
    mp = ms * R
    S_slot = _RT.S[slot % 2]
    main = torch.cuda.current_stream()
    if mp != m:
        S_slot[m:mp].zero_()            # padding rows (last rank's block), as the stock pad-to-tp
    st = cu.CUstream(main.cuda_stream)
    for q in range(R):
        if q != r:
            _ok(cu.cuStreamWriteValue32(st, cu.CUdeviceptr(_RT.peerF[q] + (slot * R + r) * 4), 1, 0))
    cs = _RT.cs
    cs.wait_stream(main)
    css = cu.CUstream(cs.cuda_stream)
    pref = _RT.wmode == "prefetch"
    if pref:
        if slot <= _RT.last_idx:        # first eligible layer of a forward pass: nothing prefetched yet
            _RT.wbuf_layer = [-1, -1]
        _RT.last_idx = slot
        if _RT.wbuf_layer[slot % 2] != slot:
            _RT.pull_w(cs.cuda_stream, slot)     # exposed once per pass (~0.2 ms); ahead of the flag waits
    eq = cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_EQ
    d2d = cudart.cudaMemcpyKind.cudaMemcpyDeviceToDevice
    peers = [(r + j) % R for j in range(1, R)]
    floc = _RT.F.data_ptr()
    arem = _RT.Arem
    dpitch = (R - 1) * KL * 2
    for q in peers:
        _ok(cu.cuStreamWaitValue32(css, cu.CUdeviceptr(floc + (slot * R + q) * 4), 1, eq))
    for j, q in enumerate(peers):
        sp = _RT.peerS[q] + (slot % 2) * _RT.slot_bytes + r * ms * KL * 2
        dp = arem.data_ptr() + j * KL * 2
        _ok(cudart.cudaMemcpy2DAsync(dp, dpitch, sp, KL * 2, KL * 2, ms, d2d, cs.cuda_stream))
    for q in peers:
        _ok(cu.cuStreamWriteValue32(css, cu.CUdeviceptr(floc + (slot * R + q) * 4), 0, 0))
    ev = torch.cuda.Event()
    ev.record(cs)
    evw = None
    if pref:
        nxt = slot + 1
        if nxt in _RT.idx_set:          # next layer's W_rem, behind this layer's pulls (slot of layer slot-1: its
            _RT.pull_w(cs.cuda_stream, nxt)   # GEMM2 was enqueued on main before cs.wait_stream above)
            evw = torch.cuda.Event()
            evw.record(cs)
    y = torch.mm(S_slot[r * ms:(r + 1) * ms], linear.weight.t())
    main.wait_event(ev)
    wrem = _RT.Wbuf[slot % 2] if pref else attn._pfk2_wrem
    y.addmm_(arem[:ms], wrem.t())
    if evw is not None:
        main.wait_event(evw)            # join inside this call (graph segments must not leave a fork open)
    _STATE["applied"] += 1
    if _STATE["applied"] == 1 or _STATE["applied"] % 20000 == 0:
        logger.warning("pfk2: head-A2A o_proj applied (n=%d, layer %d, M %d, rows/rank %d, capturing %s)",
                       _STATE["applied"], slot, m, ms, torch.cuda.is_current_stream_capturing())
    nchk = _env_int("PFK2_CHECK", 0)
    if nchk and _STATE["checked"] < nchk and not torch.cuda.is_current_stream_capturing():
        linear._pfk2_attn_layer = slot
        _check(original, linear, sv if mp == m else S_slot[:mp], y, m, ms, wrem)
    return y


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    on = []
    attn_hook = False
    if _on("PFK2_HEAD_A2A_OPROJ"):
        HookRegistry.register("sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.post_load_weights",
                              _post_load_after, HookType.AFTER)
        HookRegistry.register("sglang.kernels.ops.layernorm.muse_spark_norm_gate.FusedRMSNormGate.forward_jit",
                              _norm_gate_jit_around, HookType.AROUND)
        HookRegistry.register("sglang.srt.layers.layernorm_sp.row_parallel_gbar_matmul", _gbar_around,
                              HookType.AROUND)
        attn_hook = True
        on.append(f"head_a2a_oproj(min_tokens={_env_int('PFK2_OPROJ_MIN_TOKENS', 4096)}, "
                  f"max_tokens={_env_int('PFK2_OPROJ_MAX_TOKENS', 32768)}, check={_env_int('PFK2_CHECK', 0)})")
    if _on("PFK2_QK_FOLD"):
        HookRegistry.register(
            "sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store.FusedQKNorm.forward_triton",
            _qknorm_triton_around, HookType.AROUND)
        HookRegistry.register(
            "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend._fused_fp8_qkv_kv_cache",
            _fp8_store_around, HookType.AROUND)
        HookRegistry.register("sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.forward_extend",
                              _extend_around, HookType.AROUND)
        attn_hook = True
        on.append(f"qk_fold(min_tokens={_env_int('PFK2_QK_MIN_TOKENS', 2048)}, bt={_env_int('PFK2_QK_BT', 1)}, "
                  f"warps={_env_int('PFK2_QK_WARPS', 0) or 'auto'})")
    if attn_hook:
        HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xAttention.forward", _attn_forward_around,
                              HookType.AROUND)
    logger.warning("pfk2 plugin loaded: %s", on or "nothing")
