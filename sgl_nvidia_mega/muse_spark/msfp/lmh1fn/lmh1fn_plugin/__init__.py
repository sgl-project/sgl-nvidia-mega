"""lmh1fn (LMH-1, 12-03): mab-twinnable switch for the mk tree's bitwise fused output boundary (MEGA-11 #6).

The sgl-nvidia-mega component ``final_norm`` (MUSE_VR_FINAL_NORM=1, default off) runs the last layer's
post-feedforward norm + norm-preserving residual gate + the stream cast + the model's final RMSNorm as one kernel
with PyTorch's roundings and summation order (bit-identical hidden states into the LM head). It reads its env once at
install, so mab cannot twin it. This plugin installs the same AROUND hook on MuseSpark1xModel._forward and decides per
call from os.environ (LMH1_FN=1 -> final_norm.model_forward, else stock), so MAB_B_ENV=LMH1_FN=1 gives an in-graph
same-server A/B. The kernel is JIT-loaded on the first eager call (before any graph capture), so a capturing call with
LMH1_FN=1 is never refused for "kernel not loaded". Env: LMH1_FN (0/1, read per call), LMH1_FN_SPLIT (unused: the
component reads MUSE_VR_FINAL_NORM_SPLIT). Inert unless LMH1_FN_PLG=1.
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("lmh1fn")

# Release identity (AUDIT-31 #6 rule, MEGA-14 12-04): the load line names the release and a content md5 of this
# package, "lmh1fn plugin loaded (<RELEASE> md5 <8 hex>): ...". Offline: grep "  ./lmh1fn_plugin/" <rel>/MD5SUMS |
# md5sum | cut -c1-8 (the MD5SUMS rows of lmh1fn_plugin/*.py, C-sorted). Read from the mounted files at load.
RELEASE = "fn_v1i"


def _pkg_md5():
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rows = "".join("%s  ./lmh1fn_plugin/%s\n" % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
                       for f in sorted(os.listdir(d)) if f.endswith(".py"))
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]
_S = {"fn": None, "ok": None, "why": "", "n": {}}


def _fn():
    if _S["fn"] is None:
        try:
            from sgl_nvidia_mega.muse_spark.components import final_norm as fn
        except Exception:  # noqa: BLE001
            p = "/sgl-workspace/sgl-nvidia-mega"
            if p not in sys.path:
                sys.path.insert(0, p)
            from sgl_nvidia_mega.muse_spark.components import final_norm as fn
        _S["fn"] = fn
        tv = os.environ.get("LMH1_FN_TORCH_VEC", "").strip()  # "<torch git prefix>=<vec>" measured by lab10.py
        if tv and "=" in tv:
            # The rule this setting used to add at run time (fn.TORCH_VEC / fn.VALIDATED_TORCH of the megakernel's own
            # final_norm module) is now a row of final_norm.TORCH_VEC itself: the served value
            # "5c4886908584=4" is PyTorch 2.14.1 5c4886908584029761b579af026dcfb627c84070 -> 4. A build the table
            # does not list is no longer added from the environment (add its measured row to final_norm.TORCH_VEC);
            # pins_match() then keeps the stock path for it.
            import torch
            pre, v = tv.split("=", 1)
            git = torch.version.git_version
            if pre and git.startswith(pre):
                have = fn.TORCH_VEC.get(git)
                if have is None:
                    logger.warning("lmh1fn: LMH1_FN_TORCH_VEC=%s names torch %s, not in final_norm.TORCH_VEC: not added "
                                   "(stock path)", tv, git[:12])
                elif have != int(v):
                    logger.warning("lmh1fn: LMH1_FN_TORCH_VEC=%s differs from final_norm.TORCH_VEC (%d) for torch %s: "
                                   "the table is used", tv, have, git[:12])
        ok, why = fn.pins_match()
        if not ok and os.environ.get("LMH1_FN_REPIN", "").strip():
            ok, why = _repin(fn, why)
        _S["ok"], _S["why"] = ok, why
        logger.warning("lmh1fn: final_norm pins %s (%s), vec %d", "ok" if ok else "MISMATCH", why, fn.vec_width())
    return _S["fn"]


# LMH1_FN_REPIN="relpath=sha256-prefix,..": dev-rig re-pin (LMH-1 review 12-03, notes/kernels/lmh1.md s6) of the
# image 6b374a55 sources final_norm pins. Reviewed contract (b49ff244 muse_spark.py): the last decoder layer
# (_fused_ffn_boundary None, full-width ffn_output) returns post_feedforward_residual_gate(stream,
# post_feedforward_layernorm(ffn_output)) once; MuseSpark1xModel.forward then runs stream.to(operator_dtype) ->
# self.norm(.).to(operator_dtype); aux capture is per layers_to_capture (final_norm refuses the last layer); a
# TP-sliced branch never calls the stand-ins (final_norm then raises, no silent path). layernorm_sp 4751e3ef:
# runs_sp(mode) without a count is documented for decode / verify (never SP). Accepted only when every other pin
# holds and the torch build is validated; the A/B carries MAB_CHECK (bitwise B vs A on every output tensor).
def _repin(fn, why0):
    import torch
    want = dict(kv.split("=", 1) for kv in os.environ["LMH1_FN_REPIN"].split(",") if "=" in kv)
    took = []
    for rel, pin in fn.PINS.items():
        got = fn.bed.file_sha256(rel) or ""
        if fn.bed._sha_ok_strict(got, pin):
            continue
        if rel in want and want[rel] and got.startswith(want[rel]):
            took.append(f"{rel}@{got[:16]}")
            continue
        return False, f"{why0}; re-pin refused: {rel} sha {got[:16]} not in LMH1_FN_REPIN"
    if torch.version.git_version not in fn.VALIDATED_TORCH:
        return False, f"{why0}; re-pin refused: torch {torch.version.git_version[:12]} not validated"
    return True, "LMH-1 dev re-pin " + " ".join(took)


def _cnt(k):
    _S["n"][k] = _S["n"].get(k, 0) + 1
    if _S["n"][k] in (1, 10, 1000) or _S["n"][k] % 100000 == 0:
        logger.warning("lmh1fn: %s x%d", k, _S["n"][k])


def _around(original, *args, **kwargs):
    import torch
    fn = _fn()
    if not _S["ok"]:
        _cnt("stock:pins")
        return original(*args, **kwargs)
    names = ("input_ids", "positions", "forward_batch", "input_embeds")
    if len(args) < 4 or len(args) > 5 or set(kwargs) - set(names[len(args) - 1:]):
        _cnt("stock:signature")
        return original(*args, **kwargs)
    model = args[0]
    kw = dict(zip(names, args[1:]))
    kw.update(kwargs)
    if not torch.cuda.is_current_stream_capturing():  # preload the kernel off-capture (A and B alike)
        try:
            w = model.layers[-1].post_feedforward_layernorm._get_effective_weight()
            key = (w.numel(), fn._use_pdl(), fn.split_from_env())
            if key not in fn._loaded:
                fn._kernel(*key)
                fn._loaded.add(key)
                logger.warning("lmh1fn: final_norm kernel loaded %s", key)
        except Exception as e:  # noqa: BLE001
            _cnt(f"preload_failed:{type(e).__name__}")
    if os.environ.get("LMH1_FN", "0").strip() != "1":
        _cnt("stock:off" + (":cap" if torch.cuda.is_current_stream_capturing() else ""))
        out = original(*args, **kwargs)
        if os.environ.get("LMH1_DUMP", "") and not torch.cuda.is_current_stream_capturing():
            _dump(out, kw["forward_batch"])
        return out
    _cnt("on" + (":cap" if torch.cuda.is_current_stream_capturing() else ""))
    return fn.model_forward(original, model, kw["input_ids"], kw["positions"], kw["forward_batch"],
                            kw.get("input_embeds"))


def _dump(out, fb):
    """LMH1_DUMP=<dir>[,<n dumps>,<rows>]: on global rank 0, save the last <rows> lm_head input rows (the model's
    final-norm output) of the first <n> eager extend passes: real hidden states for the LMH-1 lab (T on real rows)."""
    import torch
    try:
        if not fb.forward_mode.is_extend():
            return
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        p = os.environ["LMH1_DUMP"].split(",")
        d, n, rows = p[0], int(p[1]) if len(p) > 1 else 8, int(p[2]) if len(p) > 2 else 1024
        k = _S["n"].get("dump", 0)
        if k >= n:
            return
        hs = out[0] if isinstance(out, (tuple, list)) else out
        if hs.dim() != 2 or hs.shape[0] < 64:
            return
        os.makedirs(d, exist_ok=True)
        torch.save(hs[-rows:].detach().to("cpu").contiguous(), f"{d}/hid_{os.getpid()}_{k}.pt")
        _S["n"]["dump"] = k + 1
        logger.warning("lmh1fn: dumped %d x %d lm_head input rows -> %s (%d/%d)", min(rows, hs.shape[0]),
                       hs.shape[1], d, k + 1, n)
    except Exception as e:  # noqa: BLE001
        _cnt(f"dump_failed:{type(e).__name__}")


def register():
    if os.environ.get("LMH1_FN_PLG", "0").strip() != "1":
        logger.info("lmh1fn plugin loaded (%s md5 %s): off (LMH1_FN_PLG unset)", RELEASE, _pkg_md5())
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    # MuseSpark1xModel._forward is not an SGLang method: the megakernel's sgl_shims splits it out of ``forward`` at
    # component registration (before HookRegistry.apply_hooks), on the checked muse_spark.py revisions (1207
    # 11249fb5 included) and only when some MUSE_VR_* component setting is present, as for the component final_norm,
    # which hooks the same target. Without that split the hook cannot apply (HookRegistry logs the failure; stock).
    from sgl_nvidia_mega.muse_spark import components

    if not components._settings_present():
        logger.warning("lmh1fn: no MUSE_VR_* component setting: sgl_shims will not split MuseSpark1xModel._forward, "
                       "so this hook cannot apply")
    HookRegistry.register("sglang.srt.models.muse_spark.MuseSpark1xModel._forward", _around, HookType.AROUND)
    logger.warning("lmh1fn plugin loaded (%s md5 %s): final_norm switch on MuseSpark1xModel._forward (LMH1_FN=%s "
                   "at start)", RELEASE, _pkg_md5(), os.environ.get("LMH1_FN", "0"))
