# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""mka_plugin: MK-A, the TP8 verify attention-to-MoE segment of a MoE layer in one launch.

At TP8 decode / target-verify with M = ROWS rows, a MoE layer's
  o_proj (+ custom AR) -> post-attn norm + gated residual + pre-FF norm (fused boundary) -> pre_expert_proj + AG (gemm_ag)
  -> router -> route_pub -> NVFP4 quant of the expert input
is replaced by one MK-A launch (``mka1_k``: one-shot Lamport AR over torch symm_mem, cluster-4 DSMEM norm, Lamport xw,
split-K pre + TF32 router items, Lamport AG; F1r routing: route_warp's MuseSpark top-8 into dmoe6 PE-R's tagged ids and
bf16 weights; F2: the NVFP4 expert input, fused_norm_fp4_quant_static bytes). MK-A takes the o_proj INPUT as it arrives
(whatever produced it already applied norm_gate: the stock FusedRMSNormGate or DSWA's epilogue), so the attention path
and every attention plugin run unchanged. An engaged decoder layer call (AROUND ``MuseSpark1xDecoderLayer.forward``)
arms this module's state for that layer; while it is armed:

* AROUND ``MuseSpark1xAttention.output_projection``: returns the o_proj input (no o_proj, no all-reduce);
* AROUND ``FusedPostNormResidualPreNorm.forward``, on that layer's attention boundary (``_fused_attn_boundary``) only:
  launches MK-A on the o_proj input and returns ``(placeholder ffn_input, MK-A's residual stream (fp32), no router
  input)``;
* AROUND ``MuseSpark1xMoE._forward_experts``: runs dmoe6 PE-R ``logits_call(route=3)`` on MK-A's tags / NVFP4 input +
  the stock deferred finalize (no router / route_pub / fp4 quant / gemm_ag launches);
* the rest of SGLang's layer forward (its FFN boundary) then runs on MK-A's stream.

Each runs exactly once per engaged layer call (checked after it). Only where dmoe6 E1-R can serve the MoE call
(``dmoe6_plugin._eligible`` + ``_prepare``, its RWP window / PE-R builds); otherwise the layer runs stock.

MK-A fires griddepcontrol.launch_dependents after its norm (TRIGGER = 2: AR ingress complete, so PE-R's tag deadline
covers rank-local work only, never peer skew); PE-R launches into the free SMs and polls the tags.

Load: ``build(model)``, at the megakernel build (~32 MiB / MoE layer / GPU, before the KV pool is sized): per-layer
tile images, one symm_mem region rendezvoused on the TP group, and the JIT-compiled kernel.
Slot ``mka`` (its rule: ``runtime/slots.py``): the hooks pass through unless ``msfp.slot_on("mka")`` and the build ran;
it needs the dmoe6 slot (its expert kernel and RWP window).

Numerics: fixed-order fp32 sums; router TF32 m16n8k8 (the RK-TC / cuBLAS TF32 class). Deterministic, bitwise equal
across ranks.
"""

from __future__ import annotations

import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/ops/layernorm/muse_spark_norm_residual.py": (
        "FusedPostNormResidualPreNorm",
    ),
    "kernels/fused_op.py": ("BaseFusedOp", "forward"),
    "srt/layers/moe/moe_runner/flashinfer_trtllm.py": (
        "FlashInferTrtllmDeferredFinalizeOutput",
    ),
    "srt/layers/muse_spark/muse_spark_fp4_moe.py": (
        "finalize_deferred_output",
        "pre_norm_weight",
    ),
    "srt/models/muse_spark.py": (
        "MuseSpark1xAttention",
        "MuseSpark1xDecoderLayer",
        "MuseSpark1xMoE",
        "_forward_experts",
        "_fused_attn_boundary",
        "_o_norm_module",
        "muse_workspace",
        "output_projection",
    ),
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
    "srt/runtime_context.py": (
        "get_forward",
        "get_parallel",
    ),
}


logger = logging.getLogger("mka_plugin")

# The release the load line names
RELEASE = "v1i"

ROWS = 16  # M (rows = 8 x B at DFlash 8: B2) that takes MK-A
TRIGGER = 2  # launch_dependents point: 2 = after the norm
FLAGS = 3  # v1 launch flags: F1r routing + F2 NVFP4 X (no F3a pre-path row reducers)
# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def _on() -> bool:
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    return msfp.slot_on("mka")


class _State:
    def __init__(self):
        self.K = None  # kernel module (mka1_k)
        self.X = None  # JIT extension
        self.layers = {}  # id(decoder layer) -> per-layer dict
        self.peers = None
        self.rank = None
        self.region = None
        self.hd = None
        self.ws = None
        self.ready = None
        self.stamps = None
        self.n_eng = {}
        self.ms = None  # sglang.srt.models.muse_spark module
        self.d6 = None  # dmoe6_plugin module
        self.v1_log = set()
        self.dummy = {}  # (M, device) -> [M, 8192] bf16 placeholder for dmoe6_plugin._eligible
        self.armed = None  # the engaged decoder layer call in flight (_Armed)


class _Armed:
    """One engaged decoder layer call: what its hooks share, and how often each ran."""

    def __init__(self, layer, st, setup):
        self.layer, self.st, self.setup = layer, st, setup
        self.y = None  # the o_proj input
        self.n_stash = 0
        self.fe = None  # the MoE call's expert stage, set at the MK-A launch


_S = _State()


def _kmod():
    if _S.K is None:
        from . import mka1_k

        _S.K = mka1_k
    return _S.K


def _swz_pack(K, d_wo, d_pre, d_wr, r):
    import torch

    G = K.G
    o = torch.stack(
        [K.swz(d_wo[64 * c : 64 * c + 64], 8) for c in range(G)]
    ).contiguous()
    wp = d_pre[K.NPRE * r : K.NPRE * (r + 1)]
    pre = torch.stack(
        [
            K.swz(
                wp[
                    64 * (c % 8) : 64 * (c % 8) + 64,
                    1024 * (c // 8) : 1024 * (c // 8) + 1024,
                ],
                8,
            )
            for c in range(64)
        ]
    ).contiguous()
    rt = torch.stack(
        [
            K.swz(
                d_wr[
                    64 * (i % 4) : 64 * (i % 4) + 64,
                    512 * (i // 4) : 512 * (i // 4) + 512,
                ],
                4,
            )
            for i in range(64)
        ]
    ).contiguous()
    return o, pre, rt


def build(model) -> None:
    """At the megakernel build, where the slot runs: per-layer images + symm region (all ranks, same order)."""
    if not _on():
        return
    try:
        _build(model)
    except Exception:
        logger.exception("mka: build failed; MK-A disabled")
        _S.layers.clear()


def _build(model):
    import torch
    import torch.distributed._symmetric_memory as symm_mem
    from sglang.srt.runtime_context import get_parallel

    K = _kmod()
    import sglang.srt.models.muse_spark as ms

    _S.ms = ms
    tp = get_parallel().tp_group
    world, rank = tp.world_size, tp.rank_in_group
    if world != K.NR:
        logger.warning("mka: tp world %d != %d: MK-A off", world, K.NR)
        return
    layers = model.model.language_model.layers
    eps_set = set()
    nbytes = 0
    for layer in layers:
        if not getattr(layer, "is_moe_layer", False):
            continue
        mlp, attn = layer.mlp, layer.self_attn
        pe = getattr(mlp, "pre_expert_proj", None)
        if pe is None or not hasattr(attn, "o_proj"):
            continue
        wo, wpre, wr = attn.o_proj.weight, pe.weight, mlp.gate.weight
        ok = (
            tuple(wo.shape) == (K.HID, K.KO)
            and wo.dtype == torch.bfloat16
            and tuple(wpre.shape) == (4096, K.HID)
            and wpre.dtype == torch.bfloat16
            and tuple(wr.shape) == (K.NEXP, K.HID)
            and wr.dtype == torch.float32
        )
        if not ok:
            logger.warning(
                "mka: layer %s shapes o %s %s pre %s %s gate %s %s: skipped",
                layer.layer_idx,
                tuple(wo.shape),
                wo.dtype,
                tuple(wpre.shape),
                wpre.dtype,
                tuple(wr.shape),
                wr.dtype,
            )
            continue
        kw = layer._fused_attn_boundary.jit_kernel_kwargs(torch.bfloat16)
        if (
            kw.get("post_weight") is not None
            or kw.get("post_norm_is_input_scale")
            or kw.get("alpha") is None
            or kw.get("pre_weight") is None
        ):
            logger.warning(
                "mka: layer %s boundary kwargs not the MK-A form (%s): skipped",
                layer.layer_idx,
                {
                    k: (
                        None
                        if v is None
                        else (tuple(v.shape) if hasattr(v, "shape") else v)
                    )
                    for k, v in kw.items()
                },
            )
            continue
        onorm = getattr(attn, "_o_norm_module", None)
        eps_set.add(
            (
                float(onorm.eps) if onorm is not None else 1e-5,
                float(kw["post_eps"]),
                float(kw["pre_eps"]),
            )
        )
        with torch.no_grad():
            o, pre, rt = _swz_pack(K, wo.data, wpre.data, wr.data, rank)
            alpha = kw["alpha"].detach().float().reshape(-1).contiguous()
            beta = kw["beta"].detach().float().reshape(-1).contiguous()
            weff = kw["pre_weight"].detach().to(torch.bfloat16).reshape(-1).contiguous()
        assert (
            alpha.numel() == K.HID and beta.numel() == K.HID and weff.numel() == K.HID
        )
        _S.layers[id(layer)] = dict(
            idx=layer.layer_idx,
            o=o,
            pre=pre,
            rt=rt,
            alpha=alpha,
            beta=beta,
            weff=weff,
            bias=mlp.gate.e_score_correction_bias,
        )
        nbytes += (o.numel() + pre.numel()) * 2 + rt.numel() * 4
    if not _S.layers:
        logger.warning("mka: no eligible layers")
        return
    if len(eps_set) != 1:
        logger.warning("mka: eps differ across layers %s: MK-A off", eps_set)
        _S.layers.clear()
        return
    eh, ep, er = eps_set.pop()
    _S.X = K.ext()
    _S.X.set_eps(eh, ep, er)
    dev = torch.device("cuda", torch.cuda.current_device())
    _S.region = symm_mem.empty(K.REG_BYTES, dtype=torch.uint8, device=dev)
    _S.region.zero_()
    _S.hd = symm_mem.rendezvous(_S.region, group=tp.device_group)
    _S.peers = [int(_S.hd.buffer_ptrs[q]) for q in range(world)]
    _S.rank = rank
    _S.ws = torch.zeros(K.WS_BYTES, dtype=torch.uint8, device=dev)
    _S.ready = torch.zeros(64 * 144, dtype=torch.int32, device=dev)
    _S.stamps = torch.zeros(K.G * K.NST, dtype=torch.int64, device=dev)
    torch.cuda.synchronize()
    tp.barrier() if hasattr(tp, "barrier") else None
    logger.warning(
        "mka plugin: built %d MoE layers (%.2f GiB images), eps head/post/pre %g/%g/%g, rank %d/%d, "
        "region %d B",
        len(_S.layers),
        nbytes / 2**30,
        eh,
        ep,
        er,
        rank,
        world,
        K.REG_BYTES,
    )


def _active(M, forward_batch):
    if M != ROWS or M > _S.K.MMAX:
        return False
    if forward_batch is None:
        return False
    fm = forward_batch.forward_mode
    if not (fm.is_decode() or fm.is_target_verify()):
        return False
    from sglang.srt.runtime_context import get_forward

    if getattr(get_forward(), "sp_active", False):
        return False
    return True


def _launch(st, y, stream, v1):
    import torch

    K, X = _S.K, _S.X
    M = y.shape[0]
    ns = torch.empty((M, K.HID), dtype=torch.float32, device=y.device)
    logits = torch.empty((M, K.NEXP), dtype=torch.float32, device=y.device)
    va = [
        v1["xq"].data_ptr(),
        v1["xsf"].data_ptr(),
        0 if v1["wm"] is None else v1["wm"].data_ptr(),
        v1["gs"].data_ptr(),
        v1["tags"].data_ptr(),
        v1["ep"].data_ptr(),
        v1["w"].data_ptr(),
        0 if v1["nv"] is None else v1["nv"].data_ptr(),
        v1["bias"].data_ptr(),
        v1["flags"],
        v1["trig"],
    ]
    vf = [v1["eps"], v1["lscale"], v1["rscale"]]
    # lat output 0: F2 keeps the pre_expert_proj output in-kernel
    X.launch(
        _S.peers,
        _S.rank,
        M,
        y.data_ptr(),
        y.data_ptr(),
        st["o"].data_ptr(),
        stream.data_ptr(),
        st["alpha"].data_ptr(),
        st["beta"].data_ptr(),
        st["weff"].data_ptr(),
        st["pre"].data_ptr(),
        st["rt"].data_ptr(),
        ns.data_ptr(),
        0,
        logits.data_ptr(),
        _S.ready.data_ptr(),
        _S.ws.data_ptr(),
        _S.stamps.data_ptr(),
        0,
        0,
        0,
        0,
        1,
        1,
        va,
        vf,
    )
    return ns


def _v1_log(key, msg, *args):
    if key not in _S.v1_log:
        _S.v1_log.add(key)
        logger.warning("mka v1: " + msg, *args)


def _v1_setup(mlp, M, dev):
    """(E1-R window, routing op, rwp state, fetch, route params) when PE-R route=3 can serve this MoE call, else None."""
    import torch

    d6 = _S.d6
    if d6 is None:
        try:
            import sgl_nvidia_mega.muse_spark.sm103.msfp.dmoe6.dmoe6_plugin as d6  # noqa: E402
        except Exception as ex:  # noqa: BLE001
            _v1_log(("nod6",), "dmoe6_plugin not importable (%r): MK-A v1 off", ex)
            return None
        _S.d6 = d6
    dummy = _S.dummy.get((M, dev.index))
    if dummy is None:
        dummy = _S.dummy[(M, dev.index)] = torch.zeros(
            (M, _S.K.HID), dtype=torch.bfloat16, device=dev
        )
    el = d6._eligible(mlp, dummy, None, {})
    if el is None:
        _v1_log(("inel", M), "E1-R not eligible at M %d: original path", M)
        return None
    t, win, base, st = el
    fetch = d6.FETCH_KB
    try:
        ready = d6._prepare(mlp, win, base, st, fetch, dev)
    except Exception as ex:  # noqa: BLE001
        _v1_log(("prepfail",), "E1-R prepare failed (%r): original path", ex)
        return None
    if not ready:
        _v1_log(
            ("noready", M),
            "E1-R builds not compiled before capture at M %d: original path",
            M,
        )
        return None
    return win, base, st, fetch, d6._route_params(base)


def _v1_buffers(mlp, M, dev, setup):
    import torch

    from sgl_nvidia_mega.muse_spark.sm103.msfp.dmoe6.dmoe6_pe import (
        persistent_experts as pem,
    )

    win, base, st, fetch, rp = setup
    tags, ep = pem.gate_buffers(dev, M)
    pn = mlp.pre_expert_norm
    gs = win.in_quant
    assert gs.dtype == torch.float32 and gs.numel() == 1, (gs.dtype, gs.shape)
    bias = base.expert_bias
    nv = getattr(base, "num_valid_tokens", None)
    return dict(
        xq=torch.empty((M, 2048), dtype=torch.uint8, device=dev),
        xsf=torch.empty((M, 256), dtype=torch.uint8, device=dev),
        w=torch.empty((M, 8), dtype=torch.bfloat16, device=dev),
        wm=mlp.experts.pre_norm_weight(pn),
        gs=gs,
        eps=float(pn.eps),
        tags=tags,
        ep=ep,
        nv=nv,
        bias=bias,
        lscale=float(rp["logit_scale"]),
        rscale=float(rp["scale"]),
        trig=TRIGGER,
        flags=FLAGS,
        win=win,
        st=st,
        fetch=fetch,
    )


def _v1_experts(mlp, v1, M):
    """the MoE call's _forward_experts for one engaged call: PE-R route=3 on MK-A's X / tags, the stock finalize."""
    import torch
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        FlashInferTrtllmDeferredFinalizeOutput,
    )

    d6, ex, win = _S.d6, mlp.experts, v1["win"]

    def fe(hidden_states, router_input=None, *, ar_workspace=None):
        fe.calls += 1
        rows, w, idx = d6._S.pe.logits_call(
            v1["xq"],
            v1["xsf"].view(torch.float8_e4m3fn),
            v1["nv"],
            win.w13,
            win.sf13,
            win.w2,
            win.sf2,
            win.scale_c,
            win.alpha1,
            win.alpha2,
            rank=int(v1["st"].rank),
            fetch_kb=v1["fetch"],
            w_out=v1["w"],
        )
        return ex.finalize_deferred_output(
            FlashInferTrtllmDeferredFinalizeOutput(
                gemm2_out=rows,
                expert_weights=w,
                expanded_idx_to_permuted_idx=idx.view(-1),
                top_k=8,
            ),
            num_tokens=M,
            post_expert_norm=ex.post_expert_norm,
            out_dtype=torch.bfloat16,
            ar_workspace=ar_workspace,
        )

    fe.calls = 0
    return fe


def _extra_args(args, kwargs):
    """MuseSpark1xDecoderLayer.forward takes rows=None (the Hopper prefill tail's logits rows). No extra argument or an
    explicit rows=None is served; anything else -> stock."""
    if not args and not kwargs:
        return False
    if len(args) == 1 and not kwargs and args[0] is None:
        return False
    if not args and set(kwargs) == {"rows"} and kwargs["rows"] is None:
        return False
    return True


def _layer_forward_around(
    original, self, positions, stream, attn_input, forward_batch, *args, **kwargs
):
    st = _S.layers.get(id(self)) if _on() else None
    if (
        st is None
        or _extra_args(args, kwargs)
        or not _active(attn_input.shape[0], forward_batch)
    ):
        return original(
            self, positions, stream, attn_input, forward_batch, *args, **kwargs
        )
    setup = _v1_setup(self.mlp, attn_input.shape[0], attn_input.device)
    if setup is None:
        return original(
            self, positions, stream, attn_input, forward_batch, *args, **kwargs
        )
    if (
        not _S.n_eng
    ):  # first engaged call: gemm_ag's rank slice must be the rank MK-A packed for
        comm = _S.ms.muse_workspace()
        if comm.rank != _S.rank or comm.world_size != _S.K.NR:
            raise RuntimeError(
                f"mka: muse_workspace rank {comm.rank}/{comm.world_size} != tp rank {_S.rank}"
            )
    if _S.armed is not None:
        raise RuntimeError(
            f"mka: layer {st['idx']} called inside layer {_S.armed.st['idx']}"
        )
    armed = _S.armed = _Armed(self, st, setup)
    try:
        out = original(
            self, positions, stream, attn_input, forward_batch, *args, **kwargs
        )
    finally:
        _S.armed = None
    if armed.fe is None or armed.fe.calls != 1:
        raise RuntimeError(
            f"mka v1: MK-A launched {armed.fe is not None}, the MoE called _forward_experts "
            f"{0 if armed.fe is None else armed.fe.calls} times (layer {st['idx']})"
        )
    return out


def _armed_for(owner):
    """The armed call when ``owner`` is its decoder layer's attention, attention boundary or MoE, else None."""
    a = _S.armed
    if a is None or not any(
        owner is o
        for o in (a.layer.self_attn, a.layer._fused_attn_boundary, a.layer.mlp)
    ):
        return None
    return a


def _output_projection_around(original, self, attn_output):
    a = _armed_for(self)
    if a is None:
        return original(self, attn_output)
    a.n_stash += 1
    a.y = attn_output
    return attn_output


def _attn_boundary_around(original, self, stream, attn_output, *args, **kwargs):
    a = _armed_for(self)
    if a is None:
        return original(self, stream, attn_output, *args, **kwargs)
    import torch

    st = a.st
    if a.n_stash != 1 or attn_output is not a.y:
        raise RuntimeError(
            f"mka: o_proj stash saw {a.n_stash} calls (layer {st['idx']})"
        )
    y = a.y
    if (
        not y.is_contiguous()
        or y.dtype != torch.bfloat16
        or tuple(y.shape[1:]) != (_S.K.KO,)
    ):
        y = y.contiguous().to(torch.bfloat16)
    M = y.shape[0]
    layer = a.layer
    v1 = _v1_buffers(layer.mlp, M, y.device, a.setup)
    ns = _launch(st, y, stream, v1)
    key = (st["idx"], M, torch.cuda.is_current_stream_capturing())
    if key not in _S.n_eng:
        _S.n_eng[key] = 0
        if st["idx"] <= 3 or len(_S.n_eng) <= 8:
            logger.warning(
                "mka: engaged layer %d M %d %s%s",
                st["idx"],
                M,
                "capture" if key[2] else "eager",
                " v1 (F1r route=3 tags, F2 X, flags %d, trig %d, mult %r scale %r eps %g)"
                % (v1["flags"], v1["trig"], v1["lscale"], v1["rscale"], v1["eps"]),
            )
    _S.n_eng[key] += 1
    a.fe = _v1_experts(layer.mlp, v1, M)
    ffn_input = torch.empty((M, _S.K.HID), dtype=layer.operator_dtype, device=y.device)
    return ffn_input, ns, None


def _forward_experts_around(original, self, hidden_states, router_input=None, **kw):
    a = _armed_for(self)
    if a is None:
        return original(self, hidden_states, router_input, **kw)
    if a.fe is None:
        raise RuntimeError(
            f"mka v1: the MoE ran before MK-A launched (layer {a.st['idx']})"
        )
    return a.fe(hidden_states, router_input, **kw)


def register():
    global HOOK_REFUSAL
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    _kmod()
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
        _attn_boundary_around,
        HookType.AROUND,
    )
    # Registered after dmoe6's hook on the same method (msfp.ORDER), so it wraps it: an armed call never reaches E1-R.
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xMoE._forward_experts",
        _forward_experts_around,
        HookType.AROUND,
    )
    HOOK_REFUSAL = ""
    logger.warning(
        "mka plugin %s loaded: MK-A v1 kernel (mka1_k) segment hook (M %d, trig %d)",
        RELEASE,
        ROWS,
        TRIGGER,
    )
