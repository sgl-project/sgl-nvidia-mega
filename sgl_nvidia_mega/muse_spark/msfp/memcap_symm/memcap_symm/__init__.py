"""MEMCAP-2 SGLang plugin "shared MegaMoE symmetric buffer" (lever S1, memcap.md 4c; Q1 memory placement only).

The Muse checkpoint mixes BF16 and NVFP4 expert layers, so stock `muse_spark_megamoe._get_symm_buffer` allocates two
MegaMoE symmetric buffers per EP group (keys differ in mma_type): at TP4 / capacity 8192 tokens/rank (32k chunk)
bf16xbf16 5.617 GiB + nvfp4xnvfp4 4.334 GiB per rank; at capacity 4096 (16k chunk, agg) 2.006 + 1.579 GiB.
Only one MegaMoE kernel runs at a time on a rank, so one allocation sized to the largest config can back all of them:
`deep_gemm.mega.SymmBuffer(..., base=largest)` re-slices the same bytes with the other config's layout.

Why it is safe (DeepGEMM 0.2.9 sm100_bf16_mega_moe.cuh / sm100_fp8_fp4_mega_moe.cuh, read 12-03 MEMCAP-2):
  * the MegaMoESignals workspace sits at offset 0 and its size depends only on (ranks, experts, capacity, top-k), so
    both configs see the same barrier counters / grid-sync counters / readiness words at the same addresses, and every
    call cleans the counters it dirtied before its closing NVLink barrier (kAfterWorkspaceCleanBarrierTag);
  * before the kernel's kBeforeDispatchPullBarrierTag NVLink barrier a rank writes only peers' workspace (source
    indices, expert counts, grid index), never their data regions; peer data (x pull, combine push) is touched only
    after every rank has entered the same call, i.e. finished its previous call (stream order, PDL off);
  * every remote access to a rank's data regions in call N (pull of its x / weights, combine push into it) completes
    before that rank's call N returns (closing barrier waits for all pulls; combine waits for every routed peer's
    readiness), so the next call's pre-dispatch may overwrite them with the other config's layout.
  The kernel-level fuzz (cluster/memcap2/symmfuzz.py, adversarial rank skew) and the forward-pass bit-equality gate
  check this empirically; MEMCAP_SYMM_SWITCH_BARRIER=1 adds a group barrier before every config switch as a fallback.

Gate: SGLANG_MSFP_MEGAMOE_SHARED_SYMM=1 (else a no-op). Scheduler processes only. Wraps (module attributes resolved at
call time by the callers' function-local imports / module-global lookups):
  * muse_spark_megamoe.bind_megamoe_shared_weights(layer, mma_type): records each MegaMoE layer config
    (experts, top_k, hidden, intermediate, mma_type) at weight post-processing, before any forward;
  * muse_spark_megamoe._get_symm_buffer(layer, group, capacity, device): on the first miss for an EP group (startup
    warmup forward, before graph capture) sizes every recorded config with the same (experts, top_k) via
    deep_gemm._C.get_symm_buffer_size_for_mega_moe, allocates the largest through the stock
    deep_gemm.get_symm_buffer_for_mega_moe, builds the others with base=largest, and seeds _MEGAMOE_SYMM_BUFFERS
    under each config's stock key (the stock function then finds them). An unrecorded config that fits is derived
    too; one that does not fit falls back to the stock separate allocation (logged).
Engage line: "memcap_symm: shared MegaMoE symm buffer". Records -> $MEMCAP_DIR/<host>.symm.<pid>.jsonl if set.
"""
from __future__ import annotations

import importlib
import json
import logging
import os
import socket
import sys
import time

logger = logging.getLogger("memcap_symm")
_DIR = os.environ.get("MEMCAP_DIR", "")
_SWITCH_BARRIER = os.environ.get("MEMCAP_SYMM_SWITCH_BARRIER", "0") == "1"
CONFIGS: dict = {}  # (experts, top_k, hidden, intermediate, mma_type) -> number of layers bound
SHARED: dict = {}  # group key -> {"base": SymmBuffer, "bytes": int, "configs": {cfg: SymmBuffer}}
_st = {"last_buf": None, "switch": 0}


def _note(**kv):
    kv.update(t=time.time(), pid=os.getpid())
    if _DIR:
        try:
            os.makedirs(_DIR, exist_ok=True)
            with open(os.path.join(_DIR, f"{socket.gethostname()}.symm.{os.getpid()}.jsonl"), "a") as f:
                f.write(json.dumps(kv, default=str) + "\n")
        except OSError:
            pass


def config_bytes(group_size, experts, capacity, top_k, hidden, inter, mma_type):
    """Bytes deep_gemm.mega.SymmBuffer needs for this config (same arithmetic as SymmBuffer.__init__, no gather)."""
    import deep_gemm

    C = deep_gemm._C
    al = C.get_token_alignment_for_mega_moe()
    cap = -(-capacity // al) * al
    n = C.get_symm_buffer_size_for_mega_moe(group_size, experts, cap, top_k, hidden, inter, mma_type, "swiglu", 0)
    return -(-n // 128) * 128


def stock_key(group, device, mma_type, experts, capacity, top_k, hidden, inter):
    # must match muse_spark_megamoe._get_symm_buffer's key exactly
    return (id(group), group.size(), group.rank(), device, mma_type, experts, capacity, top_k, hidden, inter)


def build_shared(group, capacity, device, configs):
    """Allocate one symmetric buffer for the largest of `configs` [(experts, top_k, hidden, inter, mma)] and derive
    the others from it. Returns (base SymmBuffer, {cfg: SymmBuffer}, {cfg: bytes}). All ranks must call it with the
    same configs (the base allocation is a collective rendezvous)."""
    import deep_gemm

    sizes = {c: config_bytes(group.size(), c[0], capacity, c[1], c[2], c[3], c[4]) for c in configs}
    big = max(sorted(sizes), key=lambda c: sizes[c])  # sorted: identical choice on every rank
    e, k, h, i, m = big
    base = deep_gemm.get_symm_buffer_for_mega_moe(group, e, capacity, k, h, i, mma_type=m, activation="swiglu")
    bufs = {big: base}
    for c in sorted(sizes):
        if c == big:
            continue
        bufs[c] = deep_gemm.mega.SymmBuffer(group, c[0], capacity, c[1], c[2], c[3], mma_type=c[4],
                                            activation="swiglu", base=base)
    return base, bufs, sizes


_MOD = "sglang.srt.layers.muse_spark.muse_spark_megamoe"
_BIND_TARGET = f"{_MOD}.bind_megamoe_shared_weights"
_GET_TARGET = f"{_MOD}._get_symm_buffer"


def _M():
    return importlib.import_module(_MOD)


def _bind_around(orig_bind, layer, mma_type):
    """AROUND muse_spark_megamoe.bind_megamoe_shared_weights: record the layer's MegaMoE config."""
    M = _M()
    out = orig_bind(layer, mma_type)
    try:
        e, h, i = M._dimensions(layer)
        c = (int(e), int(layer.top_k), int(h), int(i), str(mma_type))
        CONFIGS[c] = CONFIGS.get(c, 0) + 1
    except Exception as ex:  # recording is best-effort; an unrecorded config is handled at the first miss
        logger.warning("memcap_symm: record failed: %r", ex)
    return out


def _get_around(orig_get, layer, group, capacity, device):
    """AROUND muse_spark_megamoe._get_symm_buffer: one shared symmetric buffer per EP group (see module doc)."""
    M = _M()
    experts, hidden, inter = M._dimensions(layer)
    mma = layer._megamoe_mma_type
    key = stock_key(group, device, mma, experts, capacity, layer.top_k, hidden, inter)
    buf = M._MEGAMOE_SYMM_BUFFERS.get(key)
    if buf is None and not M._is_capturing():
        if layer.num_local_experts * group.size() != experts or \
                layer.local_expert_offset != group.rank() * layer.num_local_experts:
            return orig_get(layer, group, capacity, device)  # stock raises the ownership error
        gk = (id(group), group.size(), group.rank(), device, capacity, int(experts), int(layer.top_k))
        me = (int(experts), int(layer.top_k), int(hidden), int(inter), str(mma))
        sh = SHARED.get(gk)
        if sh is None:
            cfgs = sorted({c for c in CONFIGS if c[:2] == me[:2]} | {me})
            import torch

            f0 = torch.cuda.mem_get_info()[0]
            base, bufs, sizes = build_shared(group, capacity, device, cfgs)
            f1 = torch.cuda.mem_get_info()[0]
            SHARED[gk] = sh = {"base": base, "bytes": base.buffer.nbytes, "configs": bufs, "sizes": sizes}
            for c, b in bufs.items():
                M._MEGAMOE_SYMM_BUFFERS[stock_key(group, device, c[4], c[0], capacity, c[1], c[2], c[3])] = b
            saved = sum(sizes.values()) - base.buffer.nbytes
            logger.warning(
                "memcap_symm: shared MegaMoE symm buffer group=%d rank=%d cap=%d: %d configs %s -> one %.3f GiB "
                "allocation (stock would allocate %.3f GiB; saves %.3f GiB/rank; device free -%.3f GiB)",
                group.size(), group.rank(), capacity, len(bufs),
                [f"{c[4]}:{sizes[c] / 2**30:.3f}" for c in sorted(sizes)], base.buffer.nbytes / 2**30,
                sum(sizes.values()) / 2**30, saved / 2**30, (f0 - f1) / 2**30)
            _note(k="shared", group=group.size(), rank=group.rank(), capacity=capacity,
                  configs=[list(c) for c in sorted(sizes)], sizes=[sizes[c] for c in sorted(sizes)],
                  base_bytes=base.buffer.nbytes, saved_bytes=saved, dfree=f0 - f1, recorded=len(CONFIGS))
        else:
            need = config_bytes(group.size(), experts, capacity, layer.top_k, hidden, inter, mma)
            if need <= sh["bytes"]:
                import deep_gemm

                b = deep_gemm.mega.SymmBuffer(group, experts, capacity, layer.top_k, hidden, inter,
                                              mma_type=mma, activation="swiglu", base=sh["base"])
                sh["configs"][me] = b
                M._MEGAMOE_SYMM_BUFFERS[key] = b
                logger.warning("memcap_symm: late config %s derived from the shared buffer", me)
                _note(k="late_derived", cfg=list(me), need=need)
            else:  # cannot grow a buffer graphs may already reference: stock separate allocation
                logger.warning("memcap_symm: late config %s (%d B) exceeds the shared %d B: separate buffer",
                               me, need, sh["bytes"])
                _note(k="late_separate", cfg=list(me), need=need)
        buf = M._MEGAMOE_SYMM_BUFFERS.get(key)
    buf = buf if buf is not None else orig_get(layer, group, capacity, device)
    if _SWITCH_BARRIER and not M._is_capturing() and _st["last_buf"] is not None and _st["last_buf"] is not buf \
            and _st["last_buf"].buffer is not None and _st["last_buf"].buffer.data_ptr() == buf.buffer.data_ptr():
        # fallback only (not needed by the analysis above): order every rank's previous call before this one
        import torch.distributed as dist

        _st["switch"] += 1
        dist.barrier(group=group, device_ids=[buf.buffer.device.index])
    _st["last_buf"] = buf
    return buf


def _arm():
    # Import the module now (as the former direct patch did) so a missing module still reports "arm failed" here;
    # HookRegistry.apply_hooks() wraps both functions after every plugin registered (before any weight load), and
    # propagates the wrappers to any module that bound them with ``from ... import``.
    _M()
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_BIND_TARGET, _bind_around, HookType.AROUND)
    HookRegistry.register(_GET_TARGET, _get_around, HookType.AROUND)
    logger.warning("memcap_symm: armed (pid %d, switch_barrier=%d)", os.getpid(), int(_SWITCH_BARRIER))
    _note(k="armed", switch_barrier=_SWITCH_BARRIER)


def register():
    if os.environ.get("SGLANG_MSFP_MEGAMOE_SHARED_SYMM", "0") != "1":
        return
    if "sglang.srt.managers.scheduler" not in sys.modules:  # scheduler processes only
        return
    try:
        _arm()
    except Exception as e:  # never break the server: stock separate buffers
        logger.warning("memcap_symm: arm failed: %r", e)
        _note(k="arm_failed", err=repr(e)[:300])
