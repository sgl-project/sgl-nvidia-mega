# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The attention chain at 1-48 rows: the stock step with the megakernel's kernels in
place of single ops, each launched as a programmatic dependent (PDL) of the last.

- q-LoRA RMSNorm + MXFP8 quant (1-48 rows), then wq_b on the low-latency MXFP8 GEMM
  (past 8 rows on Rubin TP4, on its wide tile: ``wq_b_wide``);
- at 1-24 rows the query keeps the 16 local heads (8 at attention TP8, slot
  swapab_h8), unroped, and the swap-AB sparse attention ropes it as it loads it; its
  narrow combine triggers wo_a at entry;
- the fused inverse RoPE + wo_a + MXFP8, which triggers wo_b at entry (1-48 rows; on
  TP8's one local group with slot wo_a_g1); past 8 rows where hop A does not publish,
  wo_b on the low-latency GEMM's wide tile on Rubin TP4 (``wo_b``).
At 25-48 rows the attention itself is SGLang's, on the 64-head query."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from sgl_nvidia_mega.deepseek_v41 import arch
from sgl_nvidia_mega.deepseek_v41 import plan as slot_plan
from sgl_nvidia_mega.deepseek_v41.attention import attnE, ops

mxfp8_ll = arch.kernels("mxfp8_ll")
core_lean_kernel = arch.kernels("attention.core_lean")
q_cluster_kernel = arch.kernels("attention.q_cluster")
q_norm_gemm = arch.kernels("attention.q_norm_gemm")
swapab = arch.kernels("attention.swapab")
wo_a_kernel = arch.kernels("attention.wo_a")
q_norm_quant = arch.kernels("attention.q_norm_quant")
qnorm_defer_kernel = arch.kernels("attention.qnorm_defer")  # sm107 only
qkv_norm_store_kernel = arch.kernels("attention.qkv_norm_store")  # sm107 only

logger = logging.getLogger(__name__)

NORM_QUANT_MAX_ROWS = 48
SWAPAB_MAX_ROWS = 24  # swap-AB served slower than FlashMLA at 48 rows (GB300)
WO_A_MAX_ROWS = wo_a_kernel.MAX_ROWS

# The SGLang names this module reads (test/unit/test_contract.py pins them)
SGLANG_READS = {
    "srt/layers/quantization/fp8.py": (
        "Fp8LinearMethod",
        "use_mxfp8",
        "block_fp8_as_mxfp8",
        "block_fp8_mxfp8_ready",
        "mxfp8_dense_backend",
        "weight_scale_inv_swizzled",
    ),
    "srt/models/deepseek_v4.py": (
        "wq_b",
        "q_norm",
        "wo_a",
        "wo_b",
        "attn_tp_size",
        # the module alias SGLang's DSV4 model imports too
        "mhc",
        "freqs_cis",
        "n_local_heads",
        "n_local_groups",
        "o_lora_rank",
        "head_dim",
        "q_lora_rank",
        "layer_id",
        "compress_ratio",
        "use_fused_wo_a",
        "use_flashinfer_mxfp8_wo_b",
        "_fused_wo_a_arch_supported",
        "is_dsv41",
        "wo_a_fp8",
        "use_npu_arch35_mxfp8_wo_a",
        "_local_attn_sink",
        "q_head_norm",
        "softmax_scale",
        "wqkv_a",
        "fuse_wqa_wkv",
        "indexer",
        "alt_streams",
    ),
    "srt/layers/layernorm.py": ("weight", "variance_epsilon"),
    "srt/layers/linear.py": ("bias",),
    "kernels/ops/attention/dsv4/__init__.py": ("fused_q_norm_rope",),
    "srt/layers/quantization/mxfp8_input.py": ("Mxfp8SwizzledInput",),
    "srt/layers/attention/deepseek_v4_backend.py": (
        "DSV4AttnMetadata",
        "core_attn_metadata",
        "swa_page_indices",
        "swa_topk_lengths",
        "sparse_page_indices",
        "sparse_topk_lengths",
        "_pad_tensor_to_size",
    ),
    "srt/layers/attention/dsv4/dsv41_sparse.py": ("wq_b",),
    "srt/kernel_plugins/nvidia/binding.py|srt/megakernels/binding.py": (
        "ForwardView",
        "metadata",
        "kv_pool",
        "swa_out_cache_loc",
        "uniform_fp8",
    ),
    "srt/mem_cache/deepseek_v4_memory_pool.py": (
        "request_window",
        "get_swa_key_buffer_radix",
        "get_swa_key_page_size",
        "get_swa_key_bytes_per_token",
        "get_extra_key_buffer",
        "get_extra_key_page_size",
        "get_extra_key_bytes_per_token",
    ),
    "srt/runtime_context.py": ("get_forward", '"sp_active"'),
    "srt/models/deepseek_v4_mhc.py": ("AttnOutput",),
    "srt/layers/moe/utils.py": ("should_skip_mlp_all_reduce",),
    # SGLANG_DSV41_FUSED_WO_A is read only where SGLang still defines it
    "srt/environ.py": ("envs", "SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE"),
}


def _ll_linear_applies(linear) -> bool:
    return (
        mxfp8_ll.supported()
        and getattr(linear, "weight_scale_inv_swizzled", None) is not None
        and linear.weight.dtype == torch.float8_e4m3fn
        and linear.weight.is_contiguous()
    )


def swapab_applies(attn, heads8: bool = False) -> bool:
    """The layer's query fits the swap-AB kernel: 16 local heads of 512 (or, with
    ``heads8``, attention TP8's 8), no head norm."""
    heads = (8, swapab.NUM_HEADS) if heads8 else (swapab.NUM_HEADS,)
    return (
        not attn.q_head_norm
        and attn.n_local_heads in heads
        and attn.head_dim == swapab.HEAD_DIM
        and attn.softmax_scale == swapab.SOFTMAX_SCALE
    )


def fused_wo_a_applies(attn, one_group: bool = False) -> bool:
    """The layer's wo_a runs the fused kernel: where SGLang's step fuses it (2 local
    groups) or, with ``one_group``, on attention TP8's 1 local group under SGLang's
    other conditions (SGLang's kernel takes 2 or 4 groups only and runs the einsum)."""
    if attn.use_fused_wo_a or not one_group:
        return attn.use_fused_wo_a
    from sglang.srt.environ import envs
    from sglang.srt.models.deepseek_v4 import _fused_wo_a_arch_supported

    # SGLang's switch for its own fused wo_a; SGLang after 2026-11-06 dropped it and
    # fuses wherever the shape allows, so a missing switch reads as on
    switch = getattr(envs, "SGLANG_DSV41_FUSED_WO_A", None)
    return (
        attn.is_dsv41
        and (switch is None or switch.get())
        and _fused_wo_a_arch_supported()
        and not attn.wo_a_fp8
        and not attn.use_npu_arch35_mxfp8_wo_a
        and attn.wo_a.weight.dtype == torch.bfloat16
        and attn.n_local_groups == 1
        and attn.o_lora_rank == wo_a_kernel.RANK
        and tuple(attn.wo_a.weight.shape) == (wo_a_kernel.RANK, wo_a_kernel.GROUP_K)
    )


# KV layouts swap-AB declined for, by bytes per window token; each logged once
_swapab_layout_declines: set[int] = set()


def swapab_takes(rows: int, fb, view, max_rows: int = SWAPAB_MAX_ROWS) -> bool:
    """This step's swap-AB conditions, from host state every rank shares: a decode or
    verify step of 1-``max_rows`` rows on the paged V4-layout window cache. Another layout
    (``SGLANG_DSV4_KV_LAYOUT=v41_new``) declines, logged once: SGLang's attention runs."""
    return 0 < rows <= max_rows and _v4_step(fb, view)


def swapab_max_rows(attn) -> int:
    """The target step's swap-AB row cap: the arch's value for 16 local heads (attention
    TP4) where its swap-AB module sets one, else SWAPAB_MAX_ROWS."""
    if attn.n_local_heads != 16:
        return SWAPAB_MAX_ROWS
    return min(
        NORM_QUANT_MAX_ROWS, getattr(swapab, "TARGET_MAX_ROWS_16H", SWAPAB_MAX_ROWS)
    )


def _v4_step(fb, view) -> bool:
    """A decode or verify step on the paged V4-layout window cache (swap-AB's and
    attnE's step conditions but the row count)."""
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

    mode = fb.forward_mode
    pool = view.kv_pool
    takes = (
        (mode.is_decode() or mode.is_target_verify())
        and isinstance(view.metadata.core_attn_metadata, DSV4AttnMetadata)
        and pool.request_window is None
    )
    if not takes:
        return False
    width = pool.get_swa_key_bytes_per_token()
    if width != swapab.LAYOUT.bytes_per_token:
        if width not in _swapab_layout_declines:
            _swapab_layout_declines.add(width)
            logger.info(
                "NVIDIA megakernel: swap-AB declines: the window KV cache holds %d bytes "
                "per token (swap-AB reads the V4 layout's %d); SGLang's attention runs "
                "where slot attn_core_lean does not",
                width,
                swapab.LAYOUT.bytes_per_token,
            )
        return False
    return True


def core_lean_takes(rows: int, fb, view) -> bool:
    """Slot attn_core_lean's step conditions (host state every rank shares): a decode
    or verify step of 1-8 rows on SGLang's v41_new window cache."""
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

    mode = fb.forward_mode
    pool = view.kv_pool
    return (
        0 < rows <= core_lean_kernel.MAX_ROWS
        and (mode.is_decode() or mode.is_target_verify())
        and isinstance(view.metadata.core_attn_metadata, DSV4AttnMetadata)
        and pool.request_window is None
        and not pool.uniform_fp8
        and pool.get_swa_key_bytes_per_token() == core_lean_kernel.WINDOW_ROW_BYTES
    )


def core_lean_skips_rope() -> bool:
    """Slot attn_core_lean's fused wo_a after the core: sm103's kernel skips the RoPE
    pass on the already inverse-roped output (``skip_rope``); sm107's has no such
    variant and rotates by the core's identity (``core_lean.identity_rope``)."""
    return arch.directory() == "sm103"


def core_lean_wo_a_rope(rows: int, device) -> dict:
    """``wo_a``'s RoPE keywords after slot attn_core_lean's core (core_lean_skips_rope)."""
    if core_lean_skips_rope():
        return {"skip_rope": True}
    return {"rope": core_lean_kernel.identity_rope(rows, device)}


# Slot attn_e (attnE): vLLM's SparseMlaDecodeCute (sm107/attention/vllm_sparse_mla) on
# the build's uniform-E4M3 shadow of the V4 KV pools (attention/attnE.py), on attention
# TP4's 16 heads of a ratio-1/2 layer, at attnE.MIN_ROWS-MAX_ROWS rows; its declines by
# reason (logged once each) and engaged calls by rows (the first logged)
ATTNE_HEADS = 16
_attnE_declines: set[str] = set()
attnE_captures: dict[int, int] = {}


def attnE_applies(attn) -> bool:
    """attnE's layer conditions (slot attn_e; sm107 holds the kernels)."""
    from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS

    return (
        "attn_e" in SLOTS
        and arch.directory() == "sm107"
        and attn.compress_ratio in (1, 2)
        and attn.n_local_heads == ATTNE_HEADS
    )


def attnE_takes(rows: int, fb, view) -> bool:
    """attnE's step conditions: swap-AB's but the row count, at a row count attnE
    serves (``attnE.span``: None where the build keeps no shadow)."""
    span = attnE.span()
    return span is not None and span[0] <= rows <= span[1] and _v4_step(fb, view)


def _attnE_decline(why: str, layer_id: int) -> None:
    if why not in _attnE_declines:
        _attnE_declines.add(why)
        logger.info(
            "NVIDIA megakernel: attnE declines %s (layer %d); swap-AB runs",
            why,
            layer_id,
        )


def attnE_decode(attn, view, q, positions, fb):
    """attnE on ``q`` (wq_b's unroped BF16 query, [rows, 16, 512]): vLLM's kernel ropes
    and quantizes it as it loads it and attends on the shadow rows of vLLM's index
    table. None where the shadow or the kernel declines this call (the caller then runs
    swap-AB on the same query)."""
    rows = q.shape[0]
    inputs = attnE.inputs(attn, rows, fb, view)
    if inputs is None:
        _attnE_decline(f"at {rows} rows (the shadow gives no inputs)", attn.layer_id)
        return None
    kernel = arch.kernel_module("attention.vllm_sparse_mla.sparse_mla_cute")
    if positions.dtype != torch.int64 or not positions.is_contiguous():
        positions = positions.to(torch.int64).contiguous()
    sink = attn._local_attn_sink(attn.n_local_heads)
    if sink.dtype != torch.float32 or not sink.is_contiguous():
        sink = sink.float().contiguous()
    out = torch.empty(
        (rows, ATTNE_HEADS, q.shape[-1]), dtype=torch.bfloat16, device=q.device
    )
    q_rope = kernel.QRope(positions, inputs.cos_sin, inputs.q_scale_inv)
    args = (
        q,
        inputs.swa_shadow,
        inputs.comp_shadow,
        inputs.table,
        inputs.lens,
        out,
        inputs.softmax_scale,
        1.0,
        sink,
        q_rope,
    )
    if not kernel.supports_sparse_mla_cute(*args):
        _attnE_decline(f"at {rows} rows (the kernel refuses the call)", attn.layer_id)
        return None
    kernel.sparse_mla_decode(*args, None)
    if torch.cuda.is_current_stream_capturing():
        attnE_captures[rows] = attnE_captures.get(rows, 0) + 1
        if attnE_captures[rows] == 1:
            logger.info(
                "NVIDIA megakernel: attnE (vLLM's SparseMlaDecodeCute on the "
                "uniform-E4M3 shadow) at %d rows (first layer %d)",
                rows,
                attn.layer_id,
            )
    return out


# slot attn_core_lean: declines by reason (logged once each), and engaged calls by
# (model, kind, rows) (the first of each logged)
_core_lean_declines: set[str] = set()
core_lean_captures: dict[tuple[str, str, int], int] = {}


def core_lean_caches(attn, view, rows: int, model: str = "target"):
    """The layer's caches for slot attn_core_lean, or None where the kernel cannot take
    this call (logged once per reason)."""
    caches = core_lean_kernel.Caches(*resolve_caches(attn, view, rows))
    why = core_lean_kernel.reason(rows, attn.n_local_heads, caches)
    if why:
        key = f"{model} ratio {attn.compress_ratio}: {why}"
        if key not in _core_lean_declines:
            _core_lean_declines.add(key)
            logger.info(
                "NVIDIA megakernel: slot attn_core_lean declines %s (layer %d); "
                "SGLang's attention runs",
                key,
                attn.layer_id,
            )
        return None
    return caches


def lean_decode(attn, caches, q, positions, freqs, *, early=False, model="target"):
    """Slot attn_core_lean: the one-launch core (``sm103/attention/core_lean``) on the
    unroped 8-head ``q``; its output is inverse-roped (wo_a takes ``identity_rope``)."""
    rows = q.shape[0]
    if torch.cuda.is_current_stream_capturing():
        kind = "sparse" if caches.extra is not None else "window"
        key = (model, kind, rows)
        core_lean_captures[key] = core_lean_captures.get(key, 0) + 1
        if core_lean_captures[key] == 1:
            logger.info(
                "NVIDIA megakernel: slot attn_core_lean serves the %s %s attention at %d "
                "rows (first layer %d%s, SGLang's window store joined before the core)",
                model,
                kind,
                rows,
                attn.layer_id,
                ", window indices before the PDL wait" if early else "",
            )
    return core_lean_kernel.core_lean(
        q,
        freqs,
        positions,
        attn._local_attn_sink(attn.n_local_heads),
        caches,
        attn.softmax_scale,
        early=early,
    )


class _Engagement:
    """Which layers' wqkv_a ran on the low-latency GEMM, logged once per row count when
    the first layer repeats: the boundary hands it MXFP8 rows only where its norm fuses.
    Host side only; graph replays never reach it."""

    def __init__(self):
        self._seen: dict[int, dict[int, bool]] = {}
        self._logged: set[int] = set()

    def note(self, layer_id: int, rows: int, ll: bool) -> None:
        if rows in self._logged:
            return
        seen = self._seen.setdefault(rows, {})
        if layer_id not in seen:
            seen[layer_id] = ll
            return
        self._logged.add(rows)
        fell_back = sorted(i for i, on in seen.items() if not on)
        logger.info(
            "NVIDIA megakernel: wqkv_a on the low-latency GEMM at %d rows in %d of %d "
            "layers (SGLang's in %s: no MXFP8 input, slot attn_qkv_a_bf16 off)",
            rows,
            len(seen) - len(fell_back),
            len(seen),
            fell_back or "none",
        )


QKV_A_ENGAGEMENT = _Engagement()


class Mxfp8Rows(NamedTuple):
    """wq_b's input from the chain's norm: e4m3 codes [rows, K] and UE8M0 scales, in
    FlashInfer's 128x4 swizzle up to 8 rows and per-8-row tiles beyond, the two
    layouts the low-latency GEMM reads; with ``wide`` (``wq_b_wide``), the 128x4
    swizzle past 8 rows too, for the wide tile. ``ChainOps.compute_q_b`` consumes it
    (and, on indexer layers, the plugin indexer's wq_b, on the same tile)."""

    quant: torch.Tensor
    scale: torch.Tensor
    wide: bool = False


class DeferredNorm(NamedTuple):
    """Slots attn_q_norm_gemm / attn_q_cluster: q_lora not yet normed, for wq_b to norm
    and quantize in its own launch (``sm103/attention/q_norm_gemm`` or ``q_cluster``,
    ``ChainOps.compute_q_b``)."""

    q_lora: torch.Tensor


class QnormDeferred(NamedTuple):
    """QNORM_DEFER: wqkv_a's epilogue left MXFP8(q gamma) and the rows' partial sums of
    squares in the layer's workspace (``qnorm_defer_workspace``); wq_b scales its rows
    by their inverse RMS. ``tactic``: wq_b's low-latency tactic at ``rows``."""

    rows: int
    tactic: tuple


def qnorm_defer_applies(attn) -> bool:
    """QNORM_DEFER's layer conditions (sm107 holds the kernels): no indexer reads the
    BF16 normed q_lora, wqkv_a fused, q_lora in whole 128-feature tiles."""
    return (
        arch.directory() == "sm107"
        and getattr(attn, "indexer", None) is None
        and attn.fuse_wqa_wkv
        and attn.q_lora_rank % 128 == 0
        and attn.q_norm.weight.dtype == torch.bfloat16
    )


def qnorm_defer_tactics(attn, rows: int):
    """(wqkv_a's, wq_b's) low-latency tactics at ``rows`` (1-8), the ones
    ``mxfp8_ll.linear`` takes, when wqkv_a's splits K 4 or 8 (the row-sharded
    reduction's); else None."""
    if not 0 < rows <= mxfp8_ll.MAX_ROWS:
        return None
    major, minor = torch.cuda.get_device_capability(attn.wqkv_a.weight.device)
    bucket = mxfp8_ll.row_bucket(rows)
    n, k = attn.wqkv_a.weight.shape
    tactic_a = mxfp8_ll.select_tactic(major * 10 + minor, n, k, bucket)
    if tactic_a[3] not in qnorm_defer_kernel.SPLIT_KS:
        return None
    n, k = attn.wq_b.weight.shape
    consumer = wq_b_consumer(attn)
    tactic_b = mxfp8_ll.select_tactic(major * 10 + minor, n, k, bucket, consumer)
    return tuple(tactic_a), tuple(tactic_b)


def qnorm_defer_workspace(attn):
    """The layer's QNORM_DEFER workspace, gamma copied in; its chains share it."""
    ws = getattr(attn, "_mega_qnorm_defer_ws", None)
    if ws is None:
        ws = qnorm_defer_kernel.QnormDeferWorkspace(
            attn.q_lora_rank, attn.wqkv_a.weight.device
        )
        ws.set_gamma(attn.q_norm.weight)
        attn._mega_qnorm_defer_ws = ws
    return ws


def qkv_norm_store_applies(attn) -> bool:
    """QKV_NORM_STORE's layer conditions (sm107 holds the kernel): an indexer reads the
    BF16 normed q_lora (elsewhere the chain defers the norm into wq_b's launch),
    wqkv_a fused with its 512 KV features after q_lora, BF16 norm weights."""
    return (
        arch.directory() == "sm107"
        and getattr(attn, "indexer", None) is not None
        and attn.fuse_wqa_wkv
        and attn.q_lora_rank % 32 == 0
        and attn.q_norm.weight.dtype == torch.bfloat16
        and attn.kv_norm.weight.dtype == torch.bfloat16
    )


def kv_store_applies(attn) -> bool:
    """KV_STORE_EARLY_TRIGGER's layer conditions (sm107 holds the kernel): BF16 KV norm
    weights. Its step conditions are ``kv_store_cache``'s."""
    return arch.directory() == "sm107" and attn.kv_norm.weight.dtype == torch.bfloat16


# The KV store launch (ChainOps.kv_store) runs at 6-8 rows: there the query chain
# waited on SGLang's store. At 1-4 rows the query chain's own front is the longer
# path, so the early launch saves nothing, and gathering swap-AB's window head after
# its wait costs more (the L0 split point).
KV_STORE_MIN_ROWS = 6


def stores_window_early(q_ops, rows: int) -> bool:
    """Whether this step's window KV rows may still be landing when the attention
    launches: QKV_NORM_STORE (``ChainOps.qkv_norm_store``, 1-8 rows) and the KV store
    launch (``ChainOps.kv_store``, where the q norm runs apart, 6-8 rows) let their
    dependents launch at entry, before they store, so an attention that gathers the
    window before its PDL wait takes the window's newest tile after it (swap-AB's
    ``swa_head_after_wait``). A superset of where the stores run: their cache conditions
    (``qkv_norm_store_cache``, ``kv_store_cache``) only decline more. The stores are
    sm107's kernels: their row cap is read only where one is built."""
    if getattr(q_ops, "qkv_norm_store", False):
        return rows <= qkv_norm_store_kernel.MAX_ROWS
    return (
        bool(getattr(q_ops, "kv_store", False))
        and KV_STORE_MIN_ROWS <= rows <= qkv_norm_store_kernel.MAX_ROWS
    )


def qkv_norm_store_cache(attn, qkv_a, positions, view):
    """The layer's V4-layout window cache (uint8 [pages, page bytes]) and its page size
    when this step's KV store can run inside the q norm launch, else None: 1-8 rows of
    the fused wqkv_a output, SGLang's FP8 KV path, the radix (not request-window) cache
    in the V4 layout swap-AB reads."""
    rows = qkv_a.shape[0]
    if not (
        qkv_a.ndim == 2
        and 0 < rows <= qkv_norm_store_kernel.MAX_ROWS
        and qkv_a.shape[1] == attn.q_lora_rank + qkv_norm_store_kernel.KV_DIM
        and qkv_a.stride(1) == 1
        and positions.shape == (rows,)
    ):
        return None
    return _v4_window_cache(attn, view)


def kv_store_cache(attn, kv, positions, out_loc, view):
    """The layer's V4-layout window cache and its page size when ``ChainOps.kv_store``'s
    launch can store this step's window KV rows ``kv``, else None: 6-8 rows
    (KV_STORE_MIN_ROWS; past 8 the query chain outlasts the store, and swap-AB's window
    head after its wait costs more than the early launch saves) of BF16 [rows, 512] with
    unit inner stride (the fused wqkv_a output's KV columns), int32 out_loc, and the
    cache conditions of ``qkv_norm_store_cache``."""
    rows = kv.shape[0]
    if not (
        kv.ndim == 2
        and KV_STORE_MIN_ROWS <= rows <= qkv_norm_store_kernel.MAX_ROWS
        and kv.shape[1] == qkv_norm_store_kernel.KV_DIM
        and kv.stride(1) == 1
        and kv.dtype == torch.bfloat16
        and positions.shape == (rows,)
        and positions.dtype in (torch.int32, torch.int64)
        and out_loc.shape == (rows,)
        and out_loc.dtype == torch.int32
    ):
        return None
    return _v4_window_cache(attn, view)


def _v4_window_cache(attn, view):
    """The layer's radix window cache and page size where the Mega KV stores write it
    (SGLang's FP8 KV path, the V4 layout swap-AB reads), else None."""
    from sglang.srt.environ import envs

    pool = view.kv_pool
    if not (
        pool.request_window is None
        and not pool.uniform_fp8
        and pool.get_swa_key_bytes_per_token() == swapab.LAYOUT.bytes_per_token
        and not envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.get()
    ):
        return None
    cache = pool.get_swa_key_buffer_radix(attn.layer_id)
    if cache.element_size() != 1 or cache.ndim != 2:
        return None
    page = pool.get_swa_key_page_size()
    cache = cache.view(torch.uint8)
    stride = qkv_norm_store_kernel.page_stride(page)
    if cache.stride(1) != 1 or cache.stride(0) != stride:
        return None
    return cache, page


def qkv_a_ll_applies(attn) -> bool:
    """wqkv_a runs on the low-latency GEMM at 1-8 rows, on the boundary's MXFP8 input."""
    return (
        attn.fuse_wqa_wkv
        and attn.wqkv_a.bias is None
        and _ll_linear_applies(attn.wqkv_a)
    )


def index_q_mxfp8_applies(attn) -> bool:
    """The layer's indexer wq_b takes a pre-quantized ``Mxfp8SwizzledInput`` of q_lora,
    as SGLang's MXFP8 linear decides it (an MXFP8 view on FlashInfer's CUTLASS / CuTe
    DSL backend), so it can read the chain's quant instead of quantizing again."""
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    indexer = getattr(attn, "indexer", None)
    if indexer is None:
        return False
    linear, method = indexer.wq_b, indexer.wq_b.quant_method
    if not isinstance(method, Fp8LinearMethod):
        return False
    backend = getattr(method, "mxfp8_dense_backend", None)
    return (
        (
            getattr(method, "use_mxfp8", False)
            or (
                getattr(method, "block_fp8_as_mxfp8", False)
                and getattr(linear, "block_fp8_mxfp8_ready", False)
            )
        )
        and backend is not None
        and (backend.is_flashinfer_cutlass() or backend.is_flashinfer_cutedsl())
        and linear.weight.shape[-1] == attn.q_lora_rank
    )


def wq_b_consumer(attn):
    """The low-latency GEMM's tactic table for this wq_b: attention TP8's 8 heads have
    their own (``mxfp8_ll.CONSUMER_TACTICS``)."""
    return mxfp8_ll.WQ_B_TP8 if attn.n_local_heads == 8 else None


def q_cluster_weight(attn):
    """Slot attn_q_cluster: the layer's wq_b repacked once for the cluster kernel (shared
    by the layer's chains), or None where the kernel cannot take it (logged once)."""
    packed = getattr(attn, "_mega_q_cluster_wq_b", None)
    if packed is not None or getattr(attn, "_mega_q_cluster_reason", None):
        return packed
    why = q_cluster_kernel.reason(attn.wq_b.weight)
    if not why:
        try:
            packed = q_cluster_kernel.pack(
                attn.wq_b.weight, attn.wq_b.weight_scale_inv_swizzled
            )
        except ValueError as error:
            why = str(error)
    if why:
        attn._mega_q_cluster_reason = why
        logger.info(
            "NVIDIA megakernel: slot attn_q_cluster declines layer %d: %s",
            attn.layer_id,
            why,
        )
        return None
    attn._mega_q_cluster_wq_b = packed
    return packed


def wq_b_ll_applies(attn) -> bool:
    """wq_b runs on the low-latency GEMM, fed by the chain's PDL norm + quant."""
    return _ll_linear_applies(attn.wq_b) and attn.q_norm.weight.dtype == torch.bfloat16


def wide_tactic(linear, rows: int):
    """The low-latency GEMM's wide-tile tactic for ``linear`` at ``rows`` (Rubin only:
    ``mxfp8_ll.WIDE_TILE_TACTICS``), else None."""
    if arch.directory() != "sm107" or not _ll_linear_applies(linear):
        return None
    return mxfp8_ll.wide_tactic(linear.weight, rows)


# the attention TP whose wqkv_a takes the wide tile past one wave (TP8 shares its shape)
QKV_A_WIDE_TP = 4


def qkv_a_wide(attn, rows: int, *, any_tp: bool = False) -> bool:
    """wqkv_a runs on the wide tile, on plain 128x4 MXFP8 rows, where its row tiles
    would take a second wave of this GPU's SMs and the wide tile fits in one
    (``mxfp8_ll.one_wave_wide``); attention TP4 only, unless ``any_tp`` (precompile).
    The same K split as the row-tile pin: within 1 ulp of it."""
    return (
        rows > mxfp8_ll.MAX_ROWS
        and (any_tp or attn.attn_tp_size == QKV_A_WIDE_TP)
        and wide_tactic(attn.wqkv_a, rows) is not None
        and mxfp8_ll.one_wave_wide(attn.wqkv_a.weight, rows)
    )


def wq_b_wide(attn, rows: int) -> bool:
    """wq_b runs on the wide tile past 8 rows (bitwise with the row-tile path), its
    norm writing plain 128x4 scales: where the shape has a wide tactic on the bucket
    pins' K split (no consumer table: attention TP8's wq_b keeps its row tiles) and, on
    an indexer layer, the indexer's wq_b, which reads the same quant (the plugin
    indexer's query), has one too."""
    indexer = getattr(attn, "indexer", None)
    return (
        wq_b_ll_applies(attn)
        and wq_b_consumer(attn) is None
        and wide_tactic(attn.wq_b, rows) is not None
        and (indexer is None or wide_tactic(indexer.wq_b, rows) is not None)
    )


class ChainOps:
    """``ops`` with the chain's query kernels; the prepare paths call either. Which
    kernels run is fixed at build (``wq_b_ll``, ``rope_in_attention``)."""

    def __init__(
        self,
        attn,
        *,
        rope_in_attention: bool,
        qkv_a_ll: bool = False,
        qkv_a_bf16: bool = False,
        index_q_mxfp8_in: bool = False,
        q_norm_gemm: bool = False,
        index_q_first: bool = False,
        index_weights_bf16: bool = False,
        q_cluster: bool = False,
        qnorm_defer: bool = False,
        qkv_norm_store: bool = False,
        kv_store: bool = False,
    ):
        self.rope_in_attention = rope_in_attention
        self.wq_b_ll = wq_b_ll_applies(attn)
        # slot attn_indexer: the process's plugin indexer (attention/indexer.py), set by
        # the attention build for the layers it takes
        self.indexer = None
        self.qkv_a_ll = qkv_a_ll and qkv_a_ll_applies(attn)
        # slot attn_qkv_a_bf16: BF16 input (no MXFP8 rows from the boundary) is
        # quantized for the low-latency GEMM too, with FlashInfer's MXFP8 quantize
        self.qkv_a_bf16 = self.qkv_a_ll and qkv_a_bf16
        # slot "index_q_mxfp8_in": the indexer wq_b reads the chain's q_lora quant
        self.index_q_mxfp8_in = (
            index_q_mxfp8_in and self.wq_b_ll and index_q_mxfp8_applies(attn)
        )
        # slot attn_q_norm_gemm: at 1-8 rows the norm + quant run inside wq_b's GEMM in
        # layers without an indexer, where the prepare path defers them (bitwise)
        self.q_norm_gemm = q_norm_gemm and self.wq_b_ll
        # slot attn_q_cluster: at 1-8 rows the norm + quant + wq_b in one cluster launch
        # in layers without an indexer, ahead of attn_q_norm_gemm (a numerics change)
        self.q_cluster_wq_b = (
            q_cluster_weight(attn)
            if q_cluster and self.wq_b_ll and getattr(attn, "indexer", None) is None
            else None
        )
        self.q_cluster = self.q_cluster_wq_b is not None
        # QNORM_DEFER: at 1-8 rows in layers without an indexer, wqkv_a's epilogue writes
        # MXFP8(q gamma) and the row sums of squares, wq_b's scales its rows by the
        # inverse RMS: no norm launch (a numerics change: the scale moves past the
        # quantization). Ahead of attn_q_cluster and attn_q_norm_gemm where it engages.
        self.qnorm_defer = (
            qnorm_defer and self.qkv_a_ll and self.wq_b_ll and qnorm_defer_applies(attn)
        )
        if self.qnorm_defer:
            # built here (the attention build's precompile predates it): every 1-8-row
            # bucket's pair, before graph capture
            ws = qnorm_defer_workspace(attn)
            for bucket in (1, 2, 4, 8):
                tactics = qnorm_defer_tactics(attn, bucket)
                if tactics is not None:
                    qnorm_defer_kernel.precompile(
                        ws, *tactics, attn.q_norm.variance_epsilon, attn.wq_b.weight
                    )
        # the step whose wqkv_a filled the workspace (set by qkv_a, taken by the norm)
        self._deferred = None
        # QKV_NORM_STORE: at 1-8 rows in layers with an indexer, the q_lora norm + MXFP8
        # and this step's window KV store in one launch, no KV-store side stream
        # (bitwise both; ``norm_and_store``)
        self.qkv_norm_store = (
            qkv_norm_store and self.wq_b_ll and qkv_norm_store_applies(attn)
        )
        # slot attn_index_q_first: with the plugin indexer, the index query's wq_b runs on
        # the main stream with its RoPE + pack, wq_b on the second stream (bitwise)
        self.index_q_first = index_q_first and self.wq_b_ll
        # slot attn_index_weights_bf16: with the plugin indexer, the BF16 head weights
        # the scorers read come beside the head weights, not as a cast before them
        self.index_weights_bf16 = index_weights_bf16
        # slot attn_compressor_priority: the high-priority stream the low-ratio prepare
        # runs this layer's compressor on (set by the attention build), else None
        self.compressor_stream = None
        # KV_STORE_EARLY_TRIGGER: at 1-8 rows where QKV_NORM_STORE does not run, this
        # step's window KV rows are stored by QKV_NORM_STORE's KV programs alone, which
        # release their dependents at entry (bitwise SGLang's store; ``store_kv``)
        self.kv_store = kv_store and kv_store_applies(attn)
        self.kv_to_cache = self.store_kv if self.kv_store else ops.kv_to_cache
        # slot attn_compressor_fast: fast low-ratio compressor + fused index-K cache
        # writer (set by the attention build), else None
        self.compressor = None

    def index_q_input(self, attn, q_lora, q_for_wqb):
        """The indexer wq_b's input: at 1-8 rows the chain's 128x4 MXFP8 q_lora rows,
        which SGLang's linear takes without quantizing again; q_lora otherwise (the
        row-tile scales past 8 rows are not a layout it reads)."""
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        if (
            self.index_q_mxfp8_in
            and isinstance(q_for_wqb, Mxfp8Rows)
            and q_lora.shape[0] <= mxfp8_ll.MAX_ROWS
        ):
            return Mxfp8SwizzledInput(q_for_wqb.quant, q_for_wqb.scale)
        return q_lora

    def qkv_a(self, attn, x):
        """wqkv_a on the low-latency GEMM for the boundary's MXFP8 rows (1-8 rows, the
        plain 128x4 scales it reads; past 8, row tiles, or plain rows on the wide tile
        with ``qkv_a_wide``) or, with ``qkv_a_bf16``, for BF16 rows quantized here;
        SGLang's call otherwise."""
        from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput

        self._deferred = None  # QNORM_DEFER: set again below where this call engages it
        # hop B's row-tile rows past 8 rows: the wide low-latency GEMM (only for a chain
        # with qkv_a_ll, which the boundary checks before writing them)
        if self.qkv_a_ll and isinstance(x, mxfp8_ll.RowTileMxfp8):
            QKV_A_ENGAGEMENT.note(attn.layer_id, x.quant.shape[0], True)
            w = attn.wqkv_a
            return mxfp8_ll.linear(
                x.quant, x.scale, w.weight, w.weight_scale_inv_swizzled
            )
        # plain 128x4 rows where the row tiles would take a second wave: the wide tile
        if (
            self.qkv_a_ll
            and isinstance(x, Mxfp8SwizzledInput)
            and qkv_a_wide(attn, x.data.shape[0])
        ):
            QKV_A_ENGAGEMENT.note(attn.layer_id, x.data.shape[0], True)
            w = attn.wqkv_a
            return mxfp8_ll.linear_wide(
                x.data, x.scales.reshape(-1), w.weight, w.weight_scale_inv_swizzled
            )
        # SGLang's forward may hand a plain (codes, scales) tuple: still SGLang's call
        rows = x[0].shape[0] if isinstance(x, tuple) else x.shape[0]
        fits = self.qkv_a_ll and 0 < rows <= mxfp8_ll.MAX_ROWS
        if fits and isinstance(x, Mxfp8SwizzledInput):
            codes, scales = x.data, x.scales
        elif (
            fits
            and self.qkv_a_bf16
            and isinstance(x, torch.Tensor)
            and x.dtype == torch.bfloat16
            # FlashInfer's quantize reads contiguous rows
            and x.is_contiguous()
        ):
            codes, scales = mxfp8_ll.quantize(x)
        else:
            codes = None
        if self.qkv_a_ll and rows <= mxfp8_ll.MAX_ROWS:
            QKV_A_ENGAGEMENT.note(attn.layer_id, rows, codes is not None)
        if codes is None:
            return ops.qkv_a(attn, x)
        w = attn.wqkv_a
        tactics = qnorm_defer_tactics(attn, rows) if self.qnorm_defer else None
        if tactics is not None:
            # the same GEMM (C bitwise), its epilogue also filling the workspace
            out = qnorm_defer_kernel.qnorm_defer_wqkv_a(
                w.weight,
                w.weight_scale_inv_swizzled,
                codes,
                scales.reshape(-1),
                qnorm_defer_workspace(attn),
                tactics[0],
            )
            self._deferred = QnormDeferred(rows, tactics[1])
            return out
        return mxfp8_ll.linear(
            codes, scales.reshape(-1), w.weight, w.weight_scale_inv_swizzled
        )

    def defers_norm(self, attn, rows: int) -> bool:
        """Whether QNORM_DEFER (this step's wqkv_a filled the workspace), slot
        attn_q_cluster or attn_q_norm_gemm takes this step's norm into the query's
        launch."""
        if self._deferred is not None and self._deferred.rows == rows:
            return True
        if self.q_cluster and 0 < rows <= q_cluster_kernel.MAX_ROWS:
            return True
        return self.q_norm_gemm and not q_norm_gemm.reason(
            attn.wq_b.weight, rows, wq_b_consumer(attn)
        )

    def normalize_q_lora(self, attn, q, defer: bool = False):
        """``defer`` (from ``defers_norm``): no launch; the first query GEMM norms."""
        if defer:
            deferred, self._deferred = self._deferred, None
            if deferred is not None and deferred.rows == q.shape[0]:
                return None, deferred
            return None, DeferredNorm(q)
        if not self.wq_b_ll:
            return ops.normalize_q_lora(attn, q)
        rows = q.shape[0]
        wide = rows > mxfp8_ll.MAX_ROWS and wq_b_wide(attn, rows)
        y, quant, scale = q_norm_quant.rmsnorm_mxfp8(
            q,
            attn.q_norm.weight,
            attn.q_norm.variance_epsilon,
            pdl=True,
            row_tiles=rows > mxfp8_ll.MAX_ROWS and not wide,
        )
        return y, Mxfp8Rows(quant, scale, wide)

    def compute_q_a(self, attn, x, qkv_a, defer: bool = False):
        q = qkv_a[..., : attn.q_lora_rank] if qkv_a is not None else attn.wq_a(x)[0]
        return self.normalize_q_lora(attn, q, defer)

    def store_kv(self, attn, x, positions, fb, view, qkv_a):
        """``ops.kv_to_cache`` as Mega's launch (KV_STORE_EARLY_TRIGGER,
        ``sm107/attention/qkv_norm_store.kv_store_fp8``) on the fused wqkv_a output's KV
        columns: its dependents launch at its entry, before it stores, so an attention
        that gathers the window before its PDL wait takes the window's newest tile
        after it (``stores_window_early``). SGLang's store where ``kv_store_cache``
        declines."""
        if qkv_a is not None:
            kv = qkv_a[..., attn.q_lora_rank :]
            loc = view.swa_out_cache_loc(fb)
            found = kv_store_cache(attn, kv, positions, loc, view)
            if found is not None:
                cache, page = found
                qkv_norm_store_kernel.kv_store_fp8(
                    kv,
                    attn.kv_norm.weight.data,
                    attn.eps,
                    torch.view_as_real(attn.freqs_cis).flatten(-2),
                    positions,
                    loc,
                    cache,
                    page,
                )
                return
        ops.kv_to_cache(attn, x, positions, fb, view, qkv_a)

    def norm_and_store(self, attn, qkv_a, positions, fb, view):
        """QKV_NORM_STORE: ``compute_q_a``'s (q_lora, ``Mxfp8Rows``) for 1-8 rows with
        ``kv_to_cache``'s store of this step's window KV rows done in the same launch
        (``sm107/attention/qkv_norm_store``); None where the two kernels run."""
        if not self.qkv_norm_store or qkv_a is None:
            return None
        found = qkv_norm_store_cache(attn, qkv_a, positions, view)
        if found is None:
            return None
        cache, page = found
        y, quant, scale = qkv_norm_store_kernel.qkv_norm_store_mxfp8(
            qkv_a,
            attn.q_lora_rank,
            attn.q_norm.weight,
            attn.q_norm.variance_epsilon,
            attn.kv_norm.weight.data,
            attn.eps,
            torch.view_as_real(attn.freqs_cis).flatten(-2),
            positions,
            view.swa_out_cache_loc(fb),
            cache,
            page,
        )
        return y, Mxfp8Rows(quant, scale)

    def index_q_b(self, attn, q, weight, weight_scale):
        """The index query's wq_b on the chain's q_lora quant (slot
        attn_index_q_first): its output, and the quant for wq_b."""
        if q.wide:
            return mxfp8_ll.linear_wide(q.quant, q.scale, weight, weight_scale), q
        return mxfp8_ll.linear(q.quant, q.scale, weight, weight_scale), q

    def compute_q_b(self, attn, q, positions, q_out):
        from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope

        if isinstance(q, QnormDeferred):
            out = qnorm_defer_kernel.qnorm_defer_wq_b(
                attn.wq_b.weight,
                attn.wq_b.weight_scale_inv_swizzled,
                qnorm_defer_workspace(attn),
                q.rows,
                attn.q_norm.variance_epsilon,
                q.tactic,
            )
        elif (
            isinstance(q, DeferredNorm)
            and self.q_cluster
            and q.q_lora.shape[0] <= q_cluster_kernel.MAX_ROWS
        ):
            out = q_cluster_kernel.q_cluster(
                q.q_lora,
                attn.q_norm.weight,
                attn.q_norm.variance_epsilon,
                self.q_cluster_wq_b,
            )
        elif isinstance(q, DeferredNorm):
            out = q_norm_gemm.q_norm_linear(
                q.q_lora,
                attn.q_norm.weight,
                attn.q_norm.variance_epsilon,
                attn.wq_b.weight,
                attn.wq_b.weight_scale_inv_swizzled,
                consumer=wq_b_consumer(attn),
            )
        elif self.wq_b_ll and q.wide:
            out = mxfp8_ll.linear_wide(
                q.quant, q.scale, attn.wq_b.weight, attn.wq_b.weight_scale_inv_swizzled
            )
        elif self.wq_b_ll:
            out = mxfp8_ll.linear(
                q.quant,
                q.scale,
                attn.wq_b.weight,
                attn.wq_b.weight_scale_inv_swizzled,
                consumer=wq_b_consumer(attn),
            )
        elif self.rope_in_attention:
            out = attn.wq_b(q)[0]
        else:
            return ops.compute_q_b(attn, q, positions, q_out)
        out = out.view(-1, attn.n_local_heads, attn.head_dim)
        if self.rope_in_attention:
            return out
        if q_out is None:
            q_out = torch.empty_like(out)
        fused_q_norm_rope(out, q_out, None, attn.freqs_cis, positions)
        return q_out


def resolve_caches(attn, view, rows: int):
    """The window and compressed KV-cache views and their sparse indices, as the
    backend's ``_forward_attention`` resolves them for a decode or verify step."""
    from sglang.srt.layers.attention.deepseek_v4_backend import _pad_tensor_to_size

    meta = view.metadata.core_attn_metadata
    pool = view.kv_pool
    layer_id, ratio = attn.layer_id, attn.compress_ratio
    swa = pool.get_swa_key_buffer_radix(layer_id)
    page, width = pool.get_swa_key_page_size(), pool.get_swa_key_bytes_per_token()
    swa = swa[:, : page * width].view(swa.shape[0], page, 1, width)
    extra, extra_indices, extra_lengths = None, None, None
    if ratio != 0:
        extra = pool.get_extra_key_buffer(layer_id)
        page = pool.get_extra_key_page_size(layer_id)
        width = pool.get_extra_key_bytes_per_token(layer_id)
        extra = extra[:, : page * width].view(extra.shape[0], page, 1, width)
        extra_indices = meta.sparse_page_indices(ratio)
        extra_lengths = meta.sparse_topk_lengths(ratio)

    def match(x, value):
        if x is None or x.shape[0] == rows:
            return x
        if x.shape[0] > rows:
            return x[:rows]
        return _pad_tensor_to_size(x, rows, value=value)

    swa_indices = match(meta.swa_page_indices, 0)
    if swa_indices.ndim == 2:
        swa_indices = swa_indices.unsqueeze(1)
    extra_indices = match(extra_indices, -1)
    if extra_indices is not None and extra_indices.ndim == 2:
        extra_indices = extra_indices.unsqueeze(1)
    return (
        swa,
        swa_indices,
        match(meta.swa_topk_lengths, 1),
        extra,
        extra_indices,
        match(extra_lengths, 1),
    )


# slot kv_before_wait's engagement: swap-AB calls captured with the KV gathered before
# the PDL wait, by (model, rows); the first of each is logged
kv_before_wait_captures: dict[tuple[str, int], int] = {}


def _note_kv_before_wait(model: str, rows: int, layer_id: int) -> None:
    if not torch.cuda.is_current_stream_capturing():
        return
    key = (model, rows)
    kv_before_wait_captures[key] = kv_before_wait_captures.get(key, 0) + 1
    if kv_before_wait_captures[key] == 1:
        logger.info(
            "NVIDIA megakernel: swap-AB gathers the KV before its PDL wait: %s at %d "
            "rows (first layer %d)",
            model,
            rows,
            layer_id,
        )


def sparse_decode(
    attn,
    view,
    q,
    positions,
    freqs,
    *,
    kv_before_wait=False,
    extra_after_wait=False,
    swa_head_after_wait=False,
    cluster_merge=False,
    model="target",
    max_rows=SWAPAB_MAX_ROWS,
):
    """Swap-AB on the 16 (or 8) local heads in place of the backend's swap-AB /
    FlashMLA choice; ropes ``q`` (unroped, [rows, heads, 512]) as it loads it. ``kv_before_wait``:
    gather the KV before the PDL wait, only where every KV and index writer joined
    the step's stream before it (the low-ratio prepare); ``extra_after_wait``: the
    sparse indices only after it (the layer's own selection is the predecessor).
    ``swa_head_after_wait`` (``stores_window_early``): the window's head after it,
    passed only where set (sm103's swap-AB has no such parameter).
    ``cluster_merge`` (slot attn_cluster_merge): merge the tiles in the kernel where
    ``swapab`` measured it faster. ``max_rows``: past SWAPAB_MAX_ROWS only where attnE
    declined a call it took.
    """
    swa, swa_indices, swa_lengths, extra, extra_indices, extra_lengths = resolve_caches(
        attn, view, q.shape[0]
    )
    if kv_before_wait:
        _note_kv_before_wait(model, q.shape[0], attn.layer_id)
    return swapab.swapab_attention(
        q.unsqueeze(1),
        swa,
        swa_indices,
        swa_lengths,
        attn._local_attn_sink(attn.n_local_heads),
        extra,
        extra_indices,
        extra_lengths,
        max_rows=max_rows,
        pdl=True,
        narrow_combine=True,
        q_rope=(freqs, positions),
        kv_before_wait=kv_before_wait,
        combine_entry_trigger=True,
        extra_after_wait=extra_after_wait,
        cluster_merge=cluster_merge,
        # sm107's swap-AB only: the stores that set it are sm107's (stores_window_early)
        **(
            {"swa_head_after_wait": True}
            if kv_before_wait and swa_head_after_wait
            else {}
        ),
    )


def wo_a_fp8_weight(attn):
    """Slot attn_wo_a_fp8: the layer's wo_a as E4M3 + 32x32 UE8M0, recovered once from
    SGLang's BF16 wo_a (``wo_a_kernel.fp8_weight``), or None where that is not exact
    (logged once)."""
    weight = getattr(attn, "_mega_wo_a_fp8", None)
    if weight is not None or getattr(attn, "_mega_wo_a_fp8_reason", None):
        return weight
    try:
        weight = wo_a_kernel.fp8_weight(
            attn.wo_a.weight.view(attn.n_local_groups, attn.o_lora_rank, -1)
        )
    except ValueError as error:
        attn._mega_wo_a_fp8_reason = str(error)
        logger.info(
            "NVIDIA megakernel: slot attn_wo_a_fp8 declines layer %d: %s",
            attn.layer_id,
            error,
        )
        return None
    attn._mega_wo_a_fp8 = weight
    return weight


def wo_a(
    attn,
    o,
    positions,
    fb,
    row_tiles: bool = False,
    *,
    fused=None,
    fp8_weight=None,
    rope=None,
    skip_rope: bool = False,
):
    """The fused inverse RoPE + wo_a + MXFP8 with the early trigger, where SGLang's
    own step fuses them (``fused``: the build's ``fused_wo_a_applies``, default
    SGLang's choice); SGLang's arm otherwise. ``row_tiles`` (past 8 rows, for hop A's
    publishing wo_b only) writes the scales per 8-row tile: a ``RowTileMxfp8``.
    ``fp8_weight`` (slot attn_wo_a_fp8): the kernel reads that form of wo_a. ``rope``
    or ``skip_rope`` (slot attn_core_lean): custom (freqs, positions) or bypassing the
    RoPE pass completely for an already inverse-roped ``o`` (no SGLang fallback)."""
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.runtime_context import get_forward

    if fused is None:
        fused = attn.use_fused_wo_a
    if not (
        fused
        and attn.use_flashinfer_mxfp8_wo_b
        and not get_forward().sp_active
        and 0 < o.shape[0] <= WO_A_MAX_ROWS
    ):
        if rope is not None or skip_rope:
            raise RuntimeError("slot attn_core_lean needs the fused wo_a")
        return ops.wo_a(attn, o, positions, fb)
    o = o.view(o.shape[0], attn.n_local_groups, -1)
    if skip_rope:
        freqs_arg, pos_arg = None, None
    else:
        if rope is None:
            rope = (torch.view_as_real(attn.freqs_cis).flatten(1), positions)
        freqs_arg, pos_arg = rope[0], rope[1]
    codes, scales = wo_a_kernel.fused_rope_wo_a(
        o,
        attn.wo_a.weight.view(attn.n_local_groups, attn.o_lora_rank, -1),
        freqs_arg,
        pos_arg,
        early_trigger=True,
        row_tile_scales=row_tiles,
        fp8=fp8_weight,
        # sm103 only (core_lean_skips_rope)
        **({"skip_rope": True} if skip_rope else {}),
    )
    if row_tiles:
        return mxfp8_ll.RowTileMxfp8(codes, scales)
    return Mxfp8SwizzledInput(codes, scales)


def wo_b_wide(attn, rows: int) -> bool:
    """Slot attn_wo_b_wide: wo_b's TP-partial runs on the low-latency GEMM's wide tile
    at these rows (9-48, where the shape has a wide tactic) in place of SGLang's MXFP8
    GEMM: a numerics change (the low-latency kernel's K order; bitwise with its
    row-tile path)."""
    from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS

    return (
        "attn_wo_b_wide" in SLOTS
        and attn.wo_b.bias is None
        and (wide_tactic(attn.wo_b, rows) is not None)
    )


def wo_b(attn, o, publish=None):
    """``ops.wo_b`` on the fused wo_a's output; past 8 rows where hop A does not
    publish (``o``: plain 128x4 MXFP8 rows), the TP-partial the attention post sums on
    the wide tile (``wo_b_wide``)."""
    from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
    from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
    from sglang.srt.models import deepseek_v4_mhc as mhc

    if (
        publish is None
        and isinstance(o, Mxfp8SwizzledInput)
        and o.data.shape[0] > mxfp8_ll.MAX_ROWS
        and attn.attn_tp_size > 1
        and not should_skip_mlp_all_reduce()
        and wo_b_wide(attn, o.data.shape[0])
    ):
        w = attn.wo_b
        return mhc.AttnOutput(
            mxfp8_ll.linear_wide(
                o.data, o.scales.reshape(-1), w.weight, w.weight_scale_inv_swizzled
            )
        )
    return ops.wo_b(attn, o, publish)


def precompile(
    attn,
    widths,
    *,
    qkv_a_ll: bool = False,
    wo_a_one_group: bool = False,
    q_norm_gemm_on: bool = False,
    q_cluster_on: bool = False,
    wo_a_fp8_on: bool = False,
    core_lean_on: bool = False,
) -> None:
    """Compile the chain's kernels that do not depend on the KV pool, for these widths:
    the low-latency wq_b GEMM, the fused wo_a, and the norm + quant (its row count and
    input row stride are compile-time constants). Called at build, before capture.
    The swap-AB kernels specialize on the pool's page geometry and the step's index
    widths, which exist only after KV sizing: they compile in SGLang's warm-up runs
    before graph capture."""
    from sgl_nvidia_mega.deepseek_v41.runtime import SLOTS

    if qkv_a_ll and qkv_a_ll_applies(attn):
        ll_rows = [w for w in widths if w <= mxfp8_ll.MAX_ROWS]
        if "hop_b_wide" in SLOTS:
            # hop B's row-tile rows past 8 rows (plan.HOP_B_MAX_ROWS)
            ll_rows += [
                w for w in widths if mxfp8_ll.MAX_ROWS < w <= slot_plan.HOP_B_MAX_ROWS
            ]
        if ll_rows:
            mxfp8_ll.precompile(attn.wqkv_a.weight, ll_rows)
        # any 9-48-row MXFP8 input past one wave (hop B's, or SGLang's post's)
        wide = [w for w in widths if qkv_a_wide(attn, w, any_tp=True)]
        if wide:
            mxfp8_ll.precompile_wide(attn.wqkv_a.weight, wide)
    rows = [w for w in widths if w <= NORM_QUANT_MAX_ROWS]
    if not rows:
        return
    if wq_b_ll_applies(attn):
        wide = [r for r in rows if r > mxfp8_ll.MAX_ROWS and wq_b_wide(attn, r)]
        mxfp8_ll.precompile(
            attn.wq_b.weight, [r for r in rows if r not in wide], wq_b_consumer(attn)
        )
        if wide:
            mxfp8_ll.precompile_wide(attn.wq_b.weight, wide)
            if getattr(attn, "indexer", None) is not None:
                mxfp8_ll.precompile_wide(attn.indexer.wq_b.weight, wide)
        k = attn.q_lora_rank
        # q_lora as the prepare paths slice it: a view of wqkv_a's output when fused
        width = attn.wqkv_a.weight.shape[0] if attn.fuse_wqa_wkv else k
        x = torch.zeros(
            max(rows), width, dtype=torch.bfloat16, device=attn.q_norm.weight.device
        )
        for r in rows:
            q_norm_quant.rmsnorm_mxfp8(
                x[:r, :k],
                attn.q_norm.weight,
                attn.q_norm.variance_epsilon,
                pdl=True,
                row_tiles=r > mxfp8_ll.MAX_ROWS and r not in wide,
            )
        if q_cluster_on and any(r <= q_cluster_kernel.MAX_ROWS for r in rows):
            q_cluster_kernel.precompile(attn.wq_b.weight.shape[0])
        if q_norm_gemm_on:
            eps = attn.q_norm.variance_epsilon
            q_norm_gemm.precompile(
                attn.wq_b.weight, rows, eps, consumer=wq_b_consumer(attn)
            )
    if fused_wo_a_applies(attn, wo_a_one_group):
        wide = [r for r in rows if r > mxfp8_ll.MAX_ROWS and wo_b_wide(attn, r)]
        if wide:
            mxfp8_ll.precompile_wide(attn.wo_b.weight, wide)
        groups = attn.n_local_groups
        lean_rows = [w for w in rows if w <= core_lean_kernel.MAX_ROWS]
        for fp8 in (False, True) if wo_a_fp8_on else (False,):
            wo_a_kernel.precompile(
                min(max(rows), WO_A_MAX_ROWS), groups=groups, fp8=fp8
            )
            if core_lean_on and lean_rows and core_lean_skips_rope():
                wo_a_kernel.precompile(
                    max(lean_rows),
                    groups=groups,
                    fp8=fp8,
                    **({"skip_rope": True} if core_lean_skips_rope() else {}),
                )
            # hop A's publishing wo_b past 8 rows reads row-tile scales
            tiled = [
                w for w in rows if mxfp8_ll.MAX_ROWS < w <= slot_plan.HOP_A_MAX_ROWS
            ]
            if tiled and {"hop_a", "hop_a_batch2"} <= SLOTS:
                wo_a_kernel.precompile(
                    max(tiled), row_tile_scales=True, groups=groups, fp8=fp8
                )
