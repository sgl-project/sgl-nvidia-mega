"""MEGA-12 mka_plugin (SGLang 1119 / 6b374a55): MK-A, the TP8 verify attention-to-MoE segment in one launch.

At TP8 decode / target-verify with M = rows <= MKA_MAX, a MoE layer's
  o_proj (+ custom AR) -> post-attn norm + gated residual + pre-FF norm (fused boundary) -> pre_expert_proj + AG (gemm_ag)
  and the router GEMM (MuseSpark1xRouter.forward on the side stream)
are replaced by one MK-A launch (mka_k = cluster/mka/mka3_bench.py r3: one-shot Lamport AR over torch symm_mem,
cluster-4 DSMEM norm, Lamport xw, split-K pre + TF32 router items, Lamport AG). MK-A takes the o_proj INPUT as it
arrives (ng0: whatever produced it already applied norm_gate: the stock FusedRMSNormGate or DSWA's epilogue), so the
attention path and every attention plugin run unchanged; o_proj.forward is swapped for a stash for that one call.
MK-A's outputs are then fed to the unchanged MoE path: the residual stream (fp32) replaces the boundary's new stream,
lat [M, 4096] replaces gemm_ag(pre) (module global swapped for the call; post_expert_proj's gemm_ag passes through),
logits [M, 256] replace the router forward (instance forward swapped for the call), so routing (route_warp, RSIDE,
RWP, A2), experts, finalize and the FFN boundary are the served ones.

  MKA_PLG=1      load: build per-layer tile images at post_load_weights (~32 MiB / MoE layer / GPU, before the KV pool
                 is sized), rendezvous one symm_mem region on the TP group, JIT the kernel
  MKA=1          engage (read at call time, so mab twins A/B it in one server)
  MKA_MAX=16     largest M (rows = 8 x B at DFLASH 8) that takes MK-A (read at call time); MKA_MIN=16 (M; B1 = verify_mk)
  MKA_SHADOW=1   (dev) on EAGER engaged calls also run the stock segment on the same inputs and log max |d| of the
                 stream / lat / logits and the top-8 set mismatches (sigmoid(l * mult) + bias); rank-uniform
Numerics: Q2 (fixed-order fp32 sums; router TF32 m16n8k8 = the served RK-TC / cuBLAS TF32 class); notes/numerics.md
"MEGA-12 MK-A". Deterministic, bitwise equal across ranks (TP8 bench xrank check).
Never on a scored server until the LPG rung passes (dev plugin).

MEGA-13 v1 (kernel mka1_k = r3 + F1r + F2 + early trigger; with MKA_V1 unset the launch is r3's):
  MKA_V1=1       (call time) where DMOE-6 E1-R can serve the MoE call (dmoe6_plugin._eligible + _prepare, its RWP
                 window / PE-R builds), MK-A also routes (F1r: route_warp MuseSpark top-8 bitwise = route_pub) into
                 PE-R's tagged ids + bf16 w and emits the NVFP4 expert input (F2: fused_norm_fp4_quant_static bytes);
                 the MoE's _forward_experts is replaced for that call by PE-R logits_call(route=3) + the stock
                 deferred finalize: no router / route_pub / fp4 quant / gemm_ag launches. Not eligible -> original.
  MKA_TRIG=1     MK-A fires griddepcontrol.launch_dependents right after its dependency wait (PE-R launches into the
                 free SMs and polls the tags); 2 = after its norm (AR ingress complete: PE-R's 2 ms tag deadline then
                 spans rank-local work only, never peer skew); 0 = after the reducer phase (r3)
  MKA_F3=1       (v1) F3a pre-path row reducers: the 64 pre items meet on one counter, pre CTA c < M reduces row c's
                 512 cols (r3's order, lat bitwise) and AG-pushes the row (no per-tile last-arriver reducer)
  MKA_V1_CHECK=1 (dev) eager engaged calls: xq / xsf vs fused_norm_fp4_quant_static(MK-A lat) and the tag ids vs a
                 torch top-8 of MK-A's logits; logs 'mka v1 check'
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("mka_plugin")
_HERE = os.path.dirname(os.path.abspath(__file__))

# Release identity (AUDIT-31 #6, the m11v3i convention): "mka plugin <RELEASE> loaded (md5 <8 hex>): ...". The md5 is
# read from the mounted files at load and is reproducible offline from the release dir:
#   grep "  ./mka_plugin/" <rel>/MD5SUMS | md5sum | cut -c1-8      (the MD5SUMS rows of mka_plugin/*.py, C-sorted)
RELEASE = "v1i"


def _pkg_md5():
    import hashlib

    try:
        rows = "".join("%s  ./mka_plugin/%s\n" % (hashlib.md5(open(os.path.join(_HERE, f), "rb").read()).hexdigest(), f)
                       for f in sorted(os.listdir(_HERE)) if f.endswith(".py"))
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


def _on(name, default="0"):
    return os.environ.get(name, default) not in ("", "0")


class _State:
    def __init__(self):
        self.K = None          # kernel module (mka_k)
        self.X = None          # JIT extension
        self.layers = {}       # id(decoder layer) -> per-layer dict
        self.peers = None
        self.rank = None
        self.region = None
        self.hd = None
        self.ws = None
        self.ready = None
        self.stamps = None
        self.n_eng = {}
        self.n_shadow = 0
        self.sh_sum = [0, 0, 0, 0.0, 0.0]  # shadow calls, rows, top-8 set flips, max |d logits|, max |d ns|
        self.bad = 0
        self.ms = None         # sglang.srt.models.muse_spark module
        self.d6 = None         # dmoe6_plugin module (v1)
        self.v1_log = set()
        self.v1_chk = [0, 0]
        self.dummy = {}        # (M, device) -> [M, 8192] bf16 placeholder for dmoe6_plugin._eligible
        self.gag = None        # (pre_expert_proj weight, lat, used) while one engaged MoE call runs, else None


_S = _State()


def _kmod():
    if _S.K is None:
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        import mka1_k  # noqa: E402

        _S.K = mka1_k
    return _S.K


def _swz_pack(K, d_wo, d_pre, d_wr, r):
    import torch

    G = K.G
    o = torch.stack([K.swz(d_wo[64 * c:64 * c + 64], 8) for c in range(G)]).contiguous()
    wp = d_pre[K.NPRE * r:K.NPRE * (r + 1)]
    pre = torch.stack([K.swz(wp[64 * (c % 8):64 * (c % 8) + 64, 1024 * (c // 8):1024 * (c // 8) + 1024], 8)
                       for c in range(64)]).contiguous()
    rt = torch.stack([K.swz(d_wr[64 * (i % 4):64 * (i % 4) + 64, 512 * (i // 4):512 * (i // 4) + 512], 4)
                      for i in range(64)]).contiguous()
    return o, pre, rt


def _post_load_after(result, self, *args, **kwargs):
    """MuseSparkTextForCausalLM.post_load_weights AFTER: per-layer images + symm region (all ranks, same order)."""
    try:
        _build(self)
    except Exception:
        logger.exception("mka: build failed; MK-A disabled")
        _S.layers.clear()
    return result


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
        ok = (tuple(wo.shape) == (K.HID, K.KO) and wo.dtype == torch.bfloat16 and tuple(wpre.shape) == (4096, K.HID)
              and wpre.dtype == torch.bfloat16 and tuple(wr.shape) == (K.NEXP, K.HID) and wr.dtype == torch.float32)
        if not ok:
            logger.warning("mka: layer %s shapes o %s %s pre %s %s gate %s %s: skipped", layer.layer_idx,
                           tuple(wo.shape), wo.dtype, tuple(wpre.shape), wpre.dtype, tuple(wr.shape), wr.dtype)
            continue
        kw = layer._fused_attn_boundary.jit_kernel_kwargs(torch.bfloat16)
        if kw.get("post_weight") is not None or kw.get("post_norm_is_input_scale") or kw.get("alpha") is None \
                or kw.get("pre_weight") is None:
            logger.warning("mka: layer %s boundary kwargs not the MK-A form (%s): skipped", layer.layer_idx,
                           {k: (None if v is None else (tuple(v.shape) if hasattr(v, "shape") else v)) for k, v in kw.items()})
            continue
        onorm = getattr(attn, "_o_norm_module", None)
        eps_set.add((float(onorm.eps) if onorm is not None else 1e-5, float(kw["post_eps"]), float(kw["pre_eps"])))
        with torch.no_grad():
            o, pre, rt = _swz_pack(K, wo.data, wpre.data, wr.data, rank)
            alpha = kw["alpha"].detach().float().reshape(-1).contiguous()
            beta = kw["beta"].detach().float().reshape(-1).contiguous()
            weff = kw["pre_weight"].detach().to(torch.bfloat16).reshape(-1).contiguous()
        assert alpha.numel() == K.HID and beta.numel() == K.HID and weff.numel() == K.HID
        _S.layers[id(layer)] = dict(idx=layer.layer_idx, o=o, pre=pre, rt=rt, alpha=alpha, beta=beta, weff=weff,
                                    bias=mlp.gate.e_score_correction_bias, wpre_full=wpre, wr=wr)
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
    logger.warning("mka plugin: built %d MoE layers (%.2f GiB images), eps head/post/pre %g/%g/%g, rank %d/%d, "
                   "region %d B", len(_S.layers), nbytes / 2 ** 30, eh, ep, er, rank, world, K.REG_BYTES)


def _active(M, forward_batch):
    if not _on("MKA"):
        return False
    if not (int(os.environ.get("MKA_MIN", "16")) <= M <= min(int(os.environ.get("MKA_MAX", "16")), _S.K.MMAX)):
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


def _launch(st, y, stream, v1=None):
    import torch

    K, X = _S.K, _S.X
    M = y.shape[0]
    ns = torch.empty((M, K.HID), dtype=torch.float32, device=y.device)
    lat = None
    if v1 is None or v1["check"]:
        lat = torch.empty((M, 4096), dtype=torch.bfloat16, device=y.device)
    logits = torch.empty((M, K.NEXP), dtype=torch.float32, device=y.device)
    if v1 is None:
        va, vf = [0] * 9 + [0, 0], [0.0, 1.0, 1.0]
    else:
        va = [v1["xq"].data_ptr(), v1["xsf"].data_ptr(), 0 if v1["wm"] is None else v1["wm"].data_ptr(),
              v1["gs"].data_ptr(), v1["tags"].data_ptr(), v1["ep"].data_ptr(), v1["w"].data_ptr(),
              0 if v1["nv"] is None else v1["nv"].data_ptr(), v1["bias"].data_ptr(), v1["flags"], v1["trig"]]
        vf = [v1["eps"], v1["lscale"], v1["rscale"]]
    X.launch(_S.peers, _S.rank, M, y.data_ptr(), y.data_ptr(), st["o"].data_ptr(), stream.data_ptr(),
             st["alpha"].data_ptr(), st["beta"].data_ptr(), st["weff"].data_ptr(), st["pre"].data_ptr(),
             st["rt"].data_ptr(), ns.data_ptr(), 0 if lat is None else lat.data_ptr(), logits.data_ptr(),
             _S.ready.data_ptr(), _S.ws.data_ptr(), _S.stamps.data_ptr(), 0, 0, 0, 0, 1, 1, va, vf)
    return ns, lat, logits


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
            import sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_plugin as d6  # noqa: E402
        except Exception as ex:  # noqa: BLE001
            _v1_log(("nod6",), "dmoe6_plugin not importable (%r): MK-A v1 off", ex)
            return None
        _S.d6 = d6
    dummy = _S.dummy.get((M, dev.index))
    if dummy is None:
        dummy = _S.dummy[(M, dev.index)] = torch.zeros((M, _S.K.HID), dtype=torch.bfloat16, device=dev)
    el = d6._eligible(mlp, dummy, None, {})
    if el is None:
        _v1_log(("inel", M), "E1-R not eligible at M %d: original path", M)
        return None
    t, win, base, st = el
    fetch = d6._fetch()
    try:
        ready = d6._prepare(mlp, win, base, st, fetch, dev)
    except Exception as ex:  # noqa: BLE001
        _v1_log(("prepfail",), "E1-R prepare failed (%r): original path", ex)
        return None
    if not ready:
        _v1_log(("noready", M), "E1-R builds not compiled before capture at M %d: original path", M)
        return None
    return win, base, st, fetch, d6._route_params(base)


def _v1_buffers(mlp, M, dev, setup):
    import torch
    from sgl_nvidia_mega.muse_spark.msfp.dmoe6.dmoe6_pe import persistent_experts as pem

    win, base, st, fetch, rp = setup
    tags, ep = pem.gate_buffers(dev, M)
    pn = mlp.pre_expert_norm
    gs = win.in_quant
    assert gs.dtype == torch.float32 and gs.numel() == 1, (gs.dtype, gs.shape)
    bias = base.expert_bias
    nv = getattr(base, "num_valid_tokens", None)
    return dict(xq=torch.empty((M, 2048), dtype=torch.uint8, device=dev),
                xsf=torch.empty((M, 256), dtype=torch.uint8, device=dev),
                w=torch.empty((M, 8), dtype=torch.bfloat16, device=dev),
                wm=mlp.experts._pre_norm_weight(pn), gs=gs, eps=float(pn.eps), tags=tags, ep=ep, nv=nv, bias=bias,
                lscale=float(rp["logit_scale"]), rscale=float(rp["scale"]), trig=int(os.environ.get("MKA_TRIG", "1")),
                flags=3 | (4 if _on("MKA_F3") else 0),
                check=_on("MKA_V1_CHECK") and not torch.cuda.is_current_stream_capturing(),
                win=win, st=st, fetch=fetch)


def _v1_check(st, v1, lat, logits):
    import torch
    from sglang.kernels.ops.layernorm.muse_spark_rmsnorm_nvfp4_quant import fused_norm_fp4_quant_static

    torch.cuda.synchronize()
    M = lat.shape[0]
    rq, rs = fused_norm_fp4_quant_static(lat, v1["wm"], v1["eps"], v1["gs"])
    xq_ne = int((rq.view(torch.uint8).reshape(M, -1) != v1["xq"]).sum())
    sf_ne = int((rs.view(torch.uint8).reshape(M, -1) != v1["xsf"]).sum())
    tg = v1["tags"][:M * 8]
    ids = ((tg & 0xffffffff) >> 16).view(M, 8)
    nv = M if v1["nv"] is None else min(M, int(v1["nv"].reshape(-1)[0]))
    sel = torch.topk(torch.sigmoid(logits.float() * v1["lscale"]) + v1["bias"].float(), 8, dim=-1).indices
    flips = sum(int(set(ids[i].tolist()) != set(sel[i].tolist())) for i in range(nv))
    ep = sorted(set(int(x) for x in (tg >> 32).tolist()))
    bad = xq_ne or sf_ne or flips
    _S.v1_chk[0] += 1
    _S.v1_chk[1] += int(bool(bad))
    if _S.v1_chk[0] <= 40 or bad:
        logger.warning("mka v1 check layer %d M %d nv %d: xq_ne %d sf_ne %d topk_set_flips %d epochs %s (n %d bad %d)%s",
                       st["idx"], M, nv, xq_ne, sf_ne, flips, ep, _S.v1_chk[0], _S.v1_chk[1], " BAD" if bad else "")


def _v1_experts(mlp, v1, M):
    """the MoE call's _forward_experts for one engaged call: PE-R route=3 on MK-A's X / tags, the stock finalize."""
    import torch
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import FlashInferTrtllmDeferredFinalizeOutput

    d6, ex, win = _S.d6, mlp.experts, v1["win"]

    def fe(hidden_states, router_input=None, *, ar_workspace=None):
        fe.calls += 1
        rows, w, idx = d6._S.pe.logits_call(
            v1["xq"], v1["xsf"].view(torch.float8_e4m3fn), None, None, None, v1["nv"], win.w13, win.sf13, win.w2,
            win.sf2, win.scale_c, win.alpha1, win.alpha2, rank=int(v1["st"].rank), fetch_kb=v1["fetch"], route=3,
            w_out=v1["w"])
        return ex._finalize_deferred_output(
            FlashInferTrtllmDeferredFinalizeOutput(gemm2_out=rows, expert_weights=w,
                                                   expanded_idx_to_permuted_idx=idx.view(-1), top_k=8),
            num_tokens=M, post_expert_norm=ex.post_expert_norm, out_dtype=torch.bfloat16, ar_workspace=ar_workspace)

    fe.calls = 0
    return fe


def _shadow(layer, st, y, stream, ns, lat, logits):
    """eager only: stock segment on the same inputs (o_proj + AR, boundary, gemm_ag, router) vs MK-A."""
    import torch

    ms = _S.ms
    attn, mlp = layer.self_attn, layer.mlp
    o, _ = attn.o_proj(y)
    rd = layer._router_dtype
    xw, s_ns, r_in = layer._fused_attn_boundary(stream, o, branch_dtype=layer.operator_dtype, router_dtype=rd)
    comm = ms.muse_workspace()
    s_lat = ms.gemm_ag(comm, xw, mlp.pre_expert_proj.weight)
    s_lg = mlp.gate(r_in if r_in is not None else xw.float())
    sel = lambda lg: torch.topk(torch.sigmoid(lg.float() * 0.17677669529663687) + st["bias"].float(), 8, dim=-1).indices.sort(-1).values  # noqa: E731
    flips = int((sel(logits) != sel(s_lg)).any(-1).sum().item())
    if lat is None:  # v1 without MKA_V1_CHECK keeps lat in-kernel (F2): compare the stream / logits only
        lat = s_lat
    d = {"ns": float((ns - s_ns).abs().max()), "lat": float((lat.float() - s_lat.float()).abs().max()),
         "lat_ne": float((lat != s_lat).float().mean()), "lg": float((logits - s_lg.float()).abs().max()),
         "flips": flips, "rows": int(y.shape[0]),
         "ref_rms": {"ns": float(s_ns.pow(2).mean().sqrt()), "lat": float(s_lat.float().pow(2).mean().sqrt()),
                     "lg": float(s_lg.float().pow(2).mean().sqrt())}}
    _S.n_shadow += 1
    bad = d["ns"] > 0.05 * max(d["ref_rms"]["ns"], 1e-3) + 0.05 or d["lg"] > 0.05 or d["lat_ne"] > 0.2
    _S.bad += int(bad)
    a = _S.sh_sum  # MEGA-13: running totals (eager calls are unpadded, so every row is a live row)
    a[0] += 1; a[1] += y.shape[0]; a[2] += flips; a[3] = max(a[3], d["lg"]); a[4] = max(a[4], d["ns"])
    if _S.n_shadow <= 200 or bad:
        logger.warning("mka shadow layer %d M %d: %s%s", st["idx"], y.shape[0], d, " BAD" if bad else "")
    if _S.n_shadow % 500 == 0:
        logger.warning("mka shadow sum: calls %d rows %d flips %d (%.3f%%) lg_max %.4g ns_max %.4g bad %d", a[0], a[1],
                       a[2], 100.0 * a[2] / max(a[1], 1), a[3], a[4], _S.bad)


def _extra_args(args, kwargs):
    """1207: MuseSpark1xDecoderLayer.forward has rows=None (the Hopper prefill tail's logits rows). An explicit
    rows=None is the 1119 call; anything else -> stock (as the p1 1207 port)."""
    if not args and not kwargs:
        return False
    if len(args) == 1 and not kwargs and args[0] is None:
        return False
    if not args and set(kwargs) == {"rows"} and kwargs["rows"] is None:
        return False
    return True


def _layer_forward_around(original, self, positions, stream, attn_input, forward_batch, *args, **kwargs):
    st = _S.layers.get(id(self))
    if st is None or _extra_args(args, kwargs) or not _active(attn_input.shape[0], forward_batch):
        return original(self, positions, stream, attn_input, forward_batch, *args, **kwargs)
    import torch

    ms = _S.ms
    setup = None
    if _on("MKA_V1"):
        setup = _v1_setup(self.mlp, attn_input.shape[0], attn_input.device)
        if setup is None:
            return original(self, positions, stream, attn_input, forward_batch, *args, **kwargs)
    if not _S.n_eng:  # first engaged call: gemm_ag's rank slice must be the rank MK-A packed for
        comm = ms.muse_workspace()
        if comm.rank != _S.rank or comm.world_size != _S.K.NR:
            raise RuntimeError(f"mka: muse_workspace rank {comm.rank}/{comm.world_size} != tp rank {_S.rank}")
    attn, mlp = self.self_attn, self.mlp
    box = []

    def o_stash(x, *a, **k):
        box.append(x)
        return x, None

    attn.o_proj.forward = o_stash
    try:
        attn_output = attn(positions, attn_input, forward_batch)
    finally:
        del attn.o_proj.forward
    if len(box) != 1 or attn_output is not box[0]:
        raise RuntimeError(f"mka: o_proj stash saw {len(box)} calls (layer {st['idx']})")
    y = box[0]
    if not y.is_contiguous() or y.dtype != torch.bfloat16 or tuple(y.shape[1:]) != (_S.K.KO,):
        y = y.contiguous().to(torch.bfloat16)
    M = y.shape[0]
    v1 = None if setup is None else _v1_buffers(mlp, M, y.device, setup)
    ns, lat, logits = _launch(st, y, stream, v1)
    key = (st["idx"], M, torch.cuda.is_current_stream_capturing())
    if key not in _S.n_eng:
        _S.n_eng[key] = 0
        if st["idx"] <= 3 or len(_S.n_eng) <= 8:
            logger.warning("mka: engaged layer %d M %d %s%s", st["idx"], M, "capture" if key[2] else "eager",
                           "" if v1 is None else " v1 (F1r route=3 tags, F2 X, flags %d, trig %d, mult %r scale %r eps %g)"
                           % (v1["flags"], v1["trig"], v1["lscale"], v1["rscale"], v1["eps"]))
    _S.n_eng[key] += 1
    if _on("MKA_SHADOW") and not key[2]:  # MEGA-13: v1 too (its ns / lat / logits are r3's bitwise)
        _shadow(self, st, y, stream, ns, lat, logits)
    if v1 is not None:
        if v1["check"]:
            _v1_check(st, v1, lat, logits)
        fe = mlp.__dict__["_forward_experts"] = _v1_experts(mlp, v1, M)
        try:
            ffn_input = torch.empty((M, _S.K.HID), dtype=self.operator_dtype, device=y.device)
            ffn_output = mlp(ffn_input, None, forward_batch)
        finally:
            del mlp.__dict__["_forward_experts"]
        if fe.calls != 1:
            raise RuntimeError(f"mka v1: MoE called _forward_experts {fe.calls} times (layer {st['idx']} M {M})")
        return _tail(self, ms, ns, ffn_output)
    used = {"g": 0, "p": 0}
    pre_w = mlp.pre_expert_proj.weight

    def gate_fwd(x, *a, **k):
        used["g"] += 1
        return logits

    mlp.gate.forward = gate_fwd
    # gemm_ag(pre) returns MK-A's lat for this one MoE call (_gemm_ag_around); post_expert_proj's gemm_ag passes through
    _S.gag = (pre_w, lat, used)
    try:
        ffn_input = torch.empty((M, _S.K.HID), dtype=self.operator_dtype, device=y.device)
        ffn_output = mlp(ffn_input, logits, forward_batch)
    finally:
        del mlp.gate.forward
        _S.gag = None
    if used["g"] != 1 or used["p"] != 1:
        raise RuntimeError(f"mka: MoE consumed router {used['g']} / pre {used['p']} (layer {st['idx']} M {M})")
    return _tail(self, ms, ns, ffn_output)


# muse_spark.py's module global ``gemm_ag`` (imported from sglang.srt.layers.communication.muse_spark_gemm_ag; the MoE
# calls it for pre_expert_proj and post_expert_proj). The former code swapped ``ms.gemm_ag`` for the duration of one
# engaged MoE call and restored it; now one AROUND hook, registered at register(), is a pass-through except while
# ``_S.gag`` is set by _layer_forward_around, and then only for the call whose weight is that layer's pre_expert_proj.
_GEMM_AG_TARGET = "sglang.srt.models.muse_spark.gemm_ag"


def _gemm_ag_around(original, comm, h, w, *a, **k):
    g = _S.gag
    if g is not None and w is g[0]:
        g[2]["p"] += 1
        return g[1]
    return original(comm, h, w, *a, **k)


def _tail(self, ms, stream, ffn_output):
    # ---- unchanged tail of MuseSpark1xDecoderLayer.forward (SGLang 1119 / 6b374a55) ----
    if ffn_output.shape[-1] != stream.shape[-1]:
        next_attn_input, stream = ms.all_gather_norm_residual(
            ms.muse_workspace(), ffn_output, stream, **self._fused_ffn_boundary.jit_kernel_kwargs())
        return stream, next_attn_input
    if self._fused_ffn_boundary is None:
        return self.post_feedforward_residual_gate(stream, self.post_feedforward_layernorm(ffn_output)), None
    next_attn_input, stream, _ = self._fused_ffn_boundary(stream, ffn_output, branch_dtype=self.operator_dtype)
    return stream, next_attn_input


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not _on("MKA_PLG"):
        logger.warning("mka plugin %s loaded (md5 %s): nothing (MKA_PLG unset)", RELEASE, _pkg_md5())
        return
    _kmod()
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSparkTextForCausalLM.post_load_weights", _post_load_after,
                          HookType.AFTER)
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xDecoderLayer.forward", _layer_forward_around,
                          HookType.AROUND)
    HookRegistry.register(_GEMM_AG_TARGET, _gemm_ag_around, HookType.AROUND)
    logger.warning("mka plugin %s loaded (md5 %s): MK-A v1 kernel (mka1_k) segment hook (MKA=%s MKA_V1=%s MKA_TRIG=%s "
                   "MKA_MAX=%s MKA_SHADOW=%s at load)", RELEASE, _pkg_md5(), os.environ.get("MKA", "0"), os.environ.get("MKA_V1", "0"),
                   os.environ.get("MKA_TRIG", "1"), os.environ.get("MKA_MAX", "16"), os.environ.get("MKA_SHADOW", "0"))
