# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""hop2aro: the TP8 attention-output all-reduce fused with the attention boundary (one "aro" launch per layer).

At TP8 decode / target-verify with M rows in _SET or _WIDE_SET, a target MuseSpark1xDecoderLayer's
  o_proj GEMM -> CA v2 all_reduce (2shot_push) -> _fused_attn_boundary (post RMSNorm -> channel-wise gated residual ->
  pre RMSNorm, bf16 ffn input + fp32 new stream + fp32 router copy; stock JIT norm_residual kernel)
becomes
  o_proj GEMM (skip_all_reduce=True: the same GEMM as served) -> ONE aro launch:
  - M in _NV_SET (aro8.py "nvls:nws"): the o_proj GEMM writes its output into P(ep) of a NaN-armed multicast symmetric
    buffer through the engine's own RowParallelLinear(output_tensor=) path; the aro polls multimem.ld_reduce until no
    lane is NaN (Lamport readiness), multimem.st's the reduced slice into every rank's G(ep), gathers, re-arms, then the
    stock norm tail; ep = layer index % 2. At load the served o_proj is checked bitwise against output_tensor=P on
    every M of the set (real weights); a mismatching M stays on the push aro.
  - other M in _SET (aro.py): 2-shot push reduce-scatter + owner reduce + all-gather on the SAME CustomAllReduceV2 push
    plane and epoch counter as the stock all-reduce, and the stock norm math in the receive tail.
  - M in _WIDE_SET (arow.py): the wide variant of the same push aro, configured per M by _WIDE_CFG.
Everything else in the layer (attention, MoE, the other collectives) is the served code. Three class-level AROUND
hooks: ``MuseSpark1xDecoderLayer.forward`` arms the layer for the one call (and checks afterwards that the projection
and the boundary each ran once), ``MuseSpark1xAttention.output_projection`` of the armed layer runs o_proj with
skip_all_reduce (and output_tensor=P for the NVLS aro), ``FusedPostNormResidualPreNorm.forward`` on the armed layer's
attention boundary (``_fused_attn_boundary``; any other boundary runs its own) runs the aro instead of SGLang's
all-reduce + boundary.
Every variant is compiled at load (``build``); a variant first needed inside graph capture falls back to stock.

Liveness: the NVLS owner / gather polls give up after _TMO_US (captured launches) or _TMO_EAGER_US (eager launches:
warmup ranks may be skewed by per-rank JIT); a watchdog thread then logs "NVLS LIVENESS TIMEOUT" and exits the process
(code 86): after a late-rank expiry the protocol state is undefined. It also logs a health line every _HEALTH_S.

Numerics: the push aro is bitwise vs the stock row norm kernel at every M (at M <= 64 the served stock boundary is the
cluster kernel, so it differs from served by the stock row-vs-cluster envelope); the NVLS aro's switch fp32-acc sum
replaces the push 2-shot's rank-order fp32 sum.

Slot ``hop2aro`` of ``--enable-nvidia-megakernel`` (its rule: ``runtime/slots.py``): the hooks register on every GB300;
the setup (``build``, at load) runs only when the slot runs, and the layer hook passes through until that setup
succeeded.
"""

from __future__ import annotations

import logging
import os
import sys
import threading

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/arch/__init__.py": ("current_arch",),
    "kernels/ops/layernorm/muse_spark_norm_residual_jit.py": (
        "norm_residual_launch_config",
    ),
    "srt/distributed/device_communicators/custom_all_reduce_v2.py": (
        "CustomAllReduceV2",
        "workspace_lease",
        "disabled",
    ),
    "srt/layers/linear.py": (
        "forward(skip_all_reduce)",
        "forward(output_tensor)",
    ),
    "srt/models/muse_spark.py": (
        "MuseSpark1xModel",
        "MuseSpark1xDecoderLayer",
        "MuseSpark1xAttention",
        "output_projection",
        "layer_idx",
        "is_moe_layer",
        "operator_dtype",
        "self_attn",
        "o_proj",
        "_fused_attn_boundary",
    ),
    "kernels/ops/layernorm/muse_spark_norm_residual.py": (
        "FusedPostNormResidualPreNorm",
        "jit_kernel_kwargs",
    ),
    "kernels/fused_op.py": ("BaseFusedOp", "forward"),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": (
        "get_forward",
        "get_parallel",
        '"sp_active"',
    ),
}
# CustomAllReduceV2.workspace_lease lands with that SGLang change (S10 P54); until then the contract test reports it
SGLANG_REQUIRES = {
    "srt/distributed/device_communicators/custom_all_reduce_v2.py:workspace_lease": "sglang S10 P54",
}


logger = logging.getLogger("hop2aro_plugin")
RELEASE = "hop2aro_a8nv"
H = 8192

_SET = (
    (40, 64),
    (96, 304),
)  # M ranges (inclusive, rows = 8 x B verify rows) that take the push / NVLS aro
_NV_SET = ((96, 304),)  # M ranges of _SET that take the NVLS aro
_WIDE_SET = ((305, 512),)  # M ranges that take the wide aro
_WIDE_CFG = (
    (448, 152, 1, 1),
    (512, 304, 2, 0),
)  # (max M, grid, min_blocks, prefetch) of the wide aro
_TMO_US = 2000000  # liveness timeout of captured NVLS launches
_TMO_EAGER_US = 120000000  # liveness timeout of eager NVLS launches
_HEALTH_S = 60.0  # NVLS health line period
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("hop2aro")


def _in(M, rr):
    return any(lo <= M <= hi for lo, hi in rr)


class _State:
    def __init__(self):
        self.A = None  # aro module
        self.W = None  # arow module (wide aro)
        self.ws = None  # AroWorkspace on the attn-TP CA v2 lease
        self.ca = None
        self.nsm = 152
        self.layers = set()  # layer_idx of the target decoder layers
        self.kern = {}  # policy key -> compiled
        self.logged = set()
        self.n = {}
        self.fallback = set()
        self.ok = False
        self.N = None  # aro8 module (NVLS)
        self.nv = None  # NvlsWorkspace
        self.nvkern = {}
        self.nvbad = set()  # M failing the GEMM parity check (stock)
        self.nvn = {}
        self.nvlogged = set()
        self.nv_ok = False
        self.rank = -1


_S = _State()


def _amod():
    if _S.A is None:
        from . import (  # aro8: NVLS aro + liveness guard; arow: wide aro (same aro module)
            aro,
            aro8,
            arow,
        )

        _S.N = aro8
        _S.A = aro
        _S.W = arow
    return _S.A


def _policy(m, num_sm):
    """(roles, prefetch, min_blocks) of the aro at ``m`` rows: SGLang's norm_residual launch policy for the hidden size
    (``norm_residual_launch_config``: 256 threads per role, its prefetch choice), one block per SM up to ``num_sm`` rows
    and two above (without prefetch)."""
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
        norm_residual_launch_config,
    )

    _, threads, prefetch = norm_residual_launch_config(hidden_size=H, num_tokens=m)
    roles = threads // 256
    if m <= num_sm:
        return roles, prefetch, 1
    return roles, False, 2


def _wide_m(M):
    return _S.ws is not None and _in(M, _WIDE_SET) and 1 <= M <= _S.ws.max_rows()


def _wcfg(M):
    for hi, g, mb, pf in _WIDE_CFG:
        if M <= hi:
            return ("w", g, mb, pf)
    raise ValueError("_WIDE_CFG has no bound for M=%d" % M)


def _key(M):
    if _wide_m(M):
        return _wcfg(M)
    roles, pf, mb = _policy(M, _S.nsm)
    return (roles, pf, mb)


def _compile(key):
    if key not in _S.kern and key[0] == "w":
        _, g, mb, pf = key
        _S.kern[key] = _S.W.compile_arow(
            g, 2, bool(pf), 0, mb, True, True, True, False, False, False
        )
    if key not in _S.kern:
        roles, pf, mb = key
        _S.kern[key] = _S.A.compile_aro(
            roles, pf, 0, True, True, mb, False, False, "full", True, True
        )
    return _S.kern[key]


def build(model) -> None:
    """The setup, at load (after the weights load, before the KV cache is sized): target layers, workspace, precompile;
    collective over the attention TP group (every rank builds)."""
    if not _on():
        return
    try:
        _setup(model)
    except Exception:
        logger.exception("hop2aro: setup failed; disabled")
        _S.ok = False


def _lease(ca):
    """The CustomAllReduceV2 push-plane lease (assumes S10 P54: ``CustomAllReduceV2.workspace_lease``)."""
    return ca.workspace_lease


def _setup(model):
    import torch
    from sglang.kernels.arch import current_arch
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.models.muse_spark import MuseSpark1xDecoderLayer, MuseSpark1xModel
    from sglang.srt.runtime_context import get_parallel

    A = _amod()
    text = next(m for m in model.modules() if isinstance(m, MuseSpark1xModel))
    layers = text.layers
    g = get_parallel().attn_tp_group
    ca = g.ca_comm
    if g.world_size != A.WORLD or not isinstance(ca, CustomAllReduceV2) or ca.disabled:
        logger.warning(
            "hop2aro: attn TP %d / ca %s: needs TP8 + CustomAllReduceV2; disabled",
            g.world_size,
            type(ca).__name__,
        )
        return
    _S.ca = ca
    _S.ws = A.AroWorkspace(_lease(ca))
    _S.nsm = current_arch().num_sms
    _S.layers = {
        layer.layer_idx
        for layer in layers
        if isinstance(layer, MuseSpark1xDecoderLayer)
        and layer._fused_attn_boundary is not None
    }
    pre = _SET
    keys = {
        _key(M)
        for lo, hi in pre
        for M in range(lo, hi + 1)
        if _eligible_m(M) and not _wide_m(M)
    }
    keys |= {_key(M) for lo, hi in _WIDE_SET for M in range(lo, hi + 1) if _wide_m(M)}
    keys = sorted(keys, key=str)
    for k in keys:
        _compile(k)
    torch.cuda.synchronize()
    _S.ok = True
    _S.rank = _S.ws.rank
    try:
        _nv_setup(g, layers)
    except Exception:
        logger.exception(
            "hop2aro: nvls setup failed; NVLS aro disabled (push aro only)"
        )
        _S.nv_ok = False
    logger.warning(
        "hop2aro: ready: %d target layers, rank %d/%d, num_sm %d, push slot %d B, max_rows %d, "
        "precompiled %s for %s",
        len(_S.layers),
        _S.ws.rank,
        A.WORLD,
        _S.nsm,
        _S.ws.slot_bytes,
        _S.ws.max_rows(),
        keys,
        pre,
    )


def _nv_key(M):
    roles, pf, mb = _policy(M, _S.nsm)
    return ("nv", roles, pf, mb)


def _nv_compile(key):
    if key not in _S.nvkern:
        _, roles, pf, mb = key
        _S.nvkern[key] = _S.N.compile_aro(
            roles, pf, 0, True, True, mb, False, False, "nvls:nws", True, True
        )
    return _S.nvkern[key]


def _tmo(cap):
    return _TMO_US if cap else _TMO_EAGER_US


def _nv_setup(g, layers):
    """Collective on the attn TP group (every rank runs post_load_weights)."""
    import torch
    import torch.distributed as dist

    ms = [
        M
        for lo, hi in _NV_SET
        for M in range(lo, hi + 1)
        if _eligible_m(M) and not _wide_m(M) and _in(M, _SET)
    ]
    if not ms:
        logger.warning(
            "hop2aro: nvls: no M of the NVLS set inside the aro set; disabled"
        )
        return
    rows = max(ms)
    dev = torch.device("cuda", torch.cuda.current_device())
    _S.nv = _S.N.NvlsWorkspace(_S.ws, rows, g.cpu_group, dev, tmo_us=_tmo(False))
    lay = next(layer for layer in layers if layer.layer_idx in _S.layers)
    op = lay.self_attn.o_proj
    w = op.weight
    if w.dtype != torch.bfloat16 or w.dim() != 2 or w.shape[0] != H:
        raise RuntimeError(
            "o_proj weight %s %s: not plain bf16 [8192, K]" % (w.dtype, tuple(w.shape))
        )
    cls_fwd = type(op).forward
    gen = torch.Generator(device=dev)
    gen.manual_seed(8008)
    xs = (
        torch.randn(rows, w.shape[1], generator=gen, device=dev, dtype=torch.float32)
        * 0.05
    ).to(torch.bfloat16)
    bad = []
    for M in ms:
        ref = cls_fwd(op, xs[:M], skip_all_reduce=True)[0]
        pv = _S.nv.p_view(0, M)
        r2 = cls_fwd(op, xs[:M], skip_all_reduce=True, output_tensor=pv)[0]
        if r2.data_ptr() != pv.data_ptr() or not torch.equal(
            ref.view(torch.int16), pv.view(torch.int16)
        ):
            bad.append(M)
    bm = torch.zeros(rows + 1, dtype=torch.int32)
    for M in bad:
        bm[M] = 1
    dist.all_reduce(bm, op=dist.ReduceOp.MAX, group=g.cpu_group)
    _S.nvbad = {M for M in ms if int(bm[M]) != 0}
    keys = sorted({_nv_key(M) for M in ms if M not in _S.nvbad}, key=str)
    for k in keys:
        _nv_compile(k)
    _S.nv.rearm()
    torch.cuda.synchronize()
    dist.barrier(group=g.cpu_group)
    _S.nv_ok = True
    threading.Thread(target=_watchdog, name="arf8nv-watchdog", daemon=True).start()
    logger.warning(
        "hop2aro: nvls ready: rank %d rows %d multicast VA ok, NVLS set %s (%d M), GEMM parity bitwise "
        "%d/%d M (stock at %s), precompiled %s, tmo_us capture %d eager %d",
        _S.rank,
        rows,
        _NV_SET,
        len(ms),
        len(ms) - len(_S.nvbad),
        len(ms),
        sorted(_S.nvbad)[:12],
        keys,
        _tmo(True),
        _tmo(False),
    )


def _watchdog():
    import time

    last, tl = (0, 0), time.time()
    while True:
        time.sleep(0.25)
        h = _S.nv.health()
        if h != last:
            logger.error(
                "hop2aro: NVLS LIVENESS TIMEOUT rank %d: owner %d gather %d expiries (tmo_us capture %d eager "
                "%d): a NaN o_proj partial or a rank later than the timeout; aborting",
                _S.rank,
                h[0],
                h[1],
                _tmo(True),
                _tmo(False),
            )
            last = h
            for hd in logging.getLogger().handlers + logger.handlers:
                try:
                    hd.flush()
                except Exception:
                    pass
            sys.stderr.flush()
            os._exit(86)
        if time.time() - tl >= _HEALTH_S:
            tl = time.time()
            logger.warning(
                "hop2aro: nvls health rank %d timeouts owner %d gather %d engaged %s",
                _S.rank,
                h[0],
                h[1],
                sorted(_S.nvn.items())[:8],
            )


def _nv_active(M):
    return (
        _S.nv_ok
        and _in(M, _NV_SET)
        and not _wide_m(M)
        and _eligible_m(M)
        and M <= _S.nv.rows
        and M not in _S.nvbad
        and _nv_key(M) in _S.nvkern
    )


def _eligible_m(M):
    return 1 <= M <= min(_S.ws.max_rows(), 2 * _S.nsm) if _S.ws is not None else False


def _active(self, M, fb):
    if not _S.ok:
        return False
    if self.layer_idx not in _S.layers:
        return False
    if not _wide_m(M) and (not _eligible_m(M) or not _in(M, _SET)):
        return False
    if fb is None:
        return False
    fm = fb.forward_mode
    if not (fm.is_decode() or fm.is_target_verify()):
        return False
    from sglang.srt.runtime_context import get_forward

    if get_forward().sp_active:
        return False
    return True


# The armed DecoderLayer.forward call (None: no call armed); one forward runs at a time per rank
_ARMED = {"call": None}


class _Call:
    """One armed DecoderLayer.forward call: its rows, NVLS choice and what its projection and boundary did."""

    def __init__(self, layer, M, nv):
        self.layer, self.layer_idx, self.M, self.nv = layer, layer.layer_idx, M, nv
        self.o_calls = 0
        self.b_calls = 0
        self.p_ep = None  # the o GEMM wrote P(ep)
        self.ep = None  # ... and returned P(ep) as its output


def _armed(layer_idx):
    call = _ARMED["call"]
    return call if call is not None and call.layer_idx == layer_idx else None


def _output_projection_around(original, attn, attn_output):
    """o_proj of the armed layer without its all-reduce (into P(ep) for the NVLS aro)."""
    call = _armed(attn.layer_idx)
    if call is None:
        return original(attn, attn_output)
    call.o_calls += 1
    x = attn_output
    if call.nv and x.dim() == 2 and x.shape[0] == call.M:
        ep = call.layer_idx % 2
        pv = _S.nv.p_view(ep, call.M)
        call.p_ep = ep
        out, _ = attn.o_proj(x, skip_all_reduce=True, output_tensor=pv)
        if out.data_ptr() == pv.data_ptr():
            call.ep = ep
        return out
    out, _ = attn.o_proj(x, skip_all_reduce=True)
    return out


def _fallback_reason(layer, stream, branch, kwj, key, cap):
    import torch

    M = branch.shape[0]
    if not layer.is_moe_layer:
        # a dense layer's boundary takes no fp32 router copy (off Hopper a MoE layer's takes one at every row count)
        return "args"
    if (
        layer.operator_dtype != torch.bfloat16
        or branch.dtype != torch.bfloat16
        or stream.dtype != torch.float32
    ):
        return "dtype"
    if (
        not (branch.is_contiguous() and stream.is_contiguous())
        or tuple(branch.shape) != (M, H)
        or tuple(stream.shape) != (M, H)
    ):
        return "layout"
    if (
        kwj.get("post_weight") is not None
        or kwj.get("post_norm_is_input_scale")
        or kwj.get("alpha") is None
        or kwj["alpha"].numel() != H
        or kwj["beta"].numel() != H
        or kwj.get("pre_weight") is None
    ):
        return "boundary kind"
    if key not in _S.kern and cap:
        return "variant not compiled before capture"
    return None


def _attention_boundary_around(original, boundary, stream, attn_output, **kwargs):
    """AROUND ``FusedPostNormResidualPreNorm.forward``: the armed layer's all-reduce + attention boundary as one aro
    launch, (ffn input, new stream, router copy); every other boundary call runs SGLang's."""
    import torch

    call = _ARMED["call"]
    if call is None or boundary is not call.layer._fused_attn_boundary:
        return original(boundary, stream, attn_output, **kwargs)
    layer = call.layer
    call.b_calls += 1
    branch = attn_output
    M = branch.shape[0]
    kwj = layer._fused_attn_boundary.jit_kernel_kwargs(torch.bfloat16)
    cap = torch.cuda.is_current_stream_capturing()
    key = _key(M)
    why = _fallback_reason(layer, stream, branch, kwj, key, cap)
    if why is not None:
        if (M, why) not in _S.fallback:
            _S.fallback.add((M, why))
            logger.warning(
                "hop2aro: fallback to stock AR + boundary at M=%d (%s)", M, why
            )
        from sglang.srt.runtime_context import get_parallel

        # the all-reduce o_proj skipped (its use_dp_attention_reduce path), then SGLang's boundary
        ar = get_parallel().attn_tp_group.all_reduce(branch)
        res = original(boundary, stream, ar, **kwargs)
        if call.p_ep is not None:
            # the o GEMM wrote P(ep): re-arm it (stream order, after the stock AR read it)
            _S.nv.p_view(call.p_ep, M).view(torch.int16).fill_(-1)
        return res
    out = torch.empty_like(branch)
    ns = torch.empty_like(stream)
    rt = torch.empty_like(stream)
    if call.ep is not None:
        ep = call.ep
        pv = _S.nv.p_view(ep, M)
        if branch.data_ptr() != pv.data_ptr():
            if (M, "copy") not in _S.fallback:
                _S.fallback.add((M, "copy"))
                logger.warning(
                    "hop2aro: nvls: boundary branch is not the o_proj output at M=%d; copied into P",
                    M,
                )
            pv.copy_(branch)
        kn = _nv_compile(_nv_key(M))
        _S.N.aro_launch(
            kn,
            _S.nv,
            pv,
            stream,
            out,
            ns,
            rt,
            kwj["alpha"],
            kwj["beta"],
            kwj["pre_weight"],
            float(kwj["post_eps"]),
            float(kwj["pre_eps"]),
            ep=ep,
            guard=_S.nv.guard(_tmo(cap)),
        )
        lk = (M, cap)
        _S.nvn[lk] = _S.nvn.get(lk, 0) + 1
        if lk not in _S.nvlogged:
            _S.nvlogged.add(lk)
            h = _S.nv.health()
            logger.warning(
                "hop2aro: nvls engaged M=%d (capture=%s) layer %d ep %d key %s tmo_us %d timeouts %d/%d %s",
                M,
                cap,
                layer.layer_idx,
                ep,
                _nv_key(M),
                _tmo(cap),
                h[0],
                h[1],
                RELEASE,
            )
        return out, ns, rt
    k = _compile(key)
    _S.A.aro_launch(
        k,
        _S.ws,
        branch,
        stream,
        out,
        ns,
        rt,
        kwj["alpha"],
        kwj["beta"],
        kwj["pre_weight"],
        float(kwj["post_eps"]),
        float(kwj["pre_eps"]),
    )
    lk = (M, cap)
    _S.n[lk] = _S.n.get(lk, 0) + 1
    if lk not in _S.logged:
        _S.logged.add(lk)
        logger.warning(
            "hop2aro: engaged M=%d (capture=%s) layer %d policy roles/prefetch/min_blocks %s %s",
            M,
            cap,
            layer.layer_idx,
            key,
            RELEASE,
        )
    return out, ns, rt


def _layer_forward_around(
    original, self, positions, stream, attn_input, forward_batch, *args, **kwargs
):
    # rows (the Hopper prefill tail's row subset) and any other argument: the stock forward
    rows = args[0] if args else kwargs.get("rows")
    if (
        rows is not None
        or len(args) > 1
        or set(kwargs) - {"rows"}
        or not _on()
        or not _active(self, attn_input.shape[0], forward_batch)
    ):
        return original(
            self, positions, stream, attn_input, forward_batch, *args, **kwargs
        )
    M = attn_input.shape[0]
    call = _Call(self, M, _nv_active(M))
    _ARMED["call"] = call
    try:
        res = original(self, positions, stream, attn_input, forward_batch)
    finally:
        _ARMED["call"] = None
    if call.o_calls != 1 or call.b_calls != 1:
        raise RuntimeError(
            f"hop2aro: o_proj calls {call.o_calls} / boundary calls {call.b_calls} (layer "
            f"{self.layer_idx} M {M})"
        )
    return res


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    _amod()
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xDecoderLayer.forward",
        _layer_forward_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xAttention.output_projection",
        _output_projection_around,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.kernels.ops.layernorm.muse_spark_norm_residual.FusedPostNormResidualPreNorm.forward",
        _attention_boundary_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning(
        "hop2aro plugin %s loaded: fused AR-o + norm-residual (set %s; wide set %s cfg %s; NVLS set %s)",
        RELEASE,
        _SET,
        _WIDE_SET,
        _WIDE_CFG,
        _NV_SET,
    )
