# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""lmh1fn: the megakernel's bitwise fused output boundary (component ``final_norm``) on MuseSpark1xModel._forward.

The component ``final_norm`` runs the last layer's post-feedforward norm + norm-preserving residual gate + the stream
cast + the model's final RMSNorm as one kernel with PyTorch's roundings and summation order (bit-identical hidden
states into the LM head). This plugin installs its ``model_forward`` as an AROUND hook on MuseSpark1xModel._forward,
gated by final_norm's SGLang source pins plus the re-pin table ``REPIN`` below. ``final_norm.model_forward`` loads the
kernel on the first eager call (before any graph capture) and keeps the stock path for any call it cannot serve.
"""

from __future__ import annotations

import logging
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": (
        "HookRegistry",
        "HookType",
    ),
}


logger = logging.getLogger("lmh1fn")

# The load line names the release and a content md5 of this package's *.py files.
RELEASE = "fn_v1i"

# Re-pin of final_norm's SGLang source pins: relpath -> sha256 prefix also accepted. Contract checked on these
# revisions (muse_spark.py b49ff244): the last decoder layer (_fused_ffn_boundary None, full-width ffn_output) returns
# post_feedforward_residual_gate(stream, post_feedforward_layernorm(ffn_output)) once; MuseSpark1xModel.forward then
# runs stream.to(operator_dtype) -> self.norm(.).to(operator_dtype); aux capture is per layers_to_capture (final_norm
# refuses the last layer); a TP-sliced branch never calls the stand-ins (final_norm then raises, no silent path).
# layernorm_sp 4751e3ef: runs_sp(mode) without a count is documented for decode / verify (never SP). Accepted only when
# every other pin holds and the torch build is validated.
REPIN = {
    "sglang/srt/models/muse_spark.py": "b49ff244e2f86173",
    "sglang/srt/layers/layernorm_sp.py": "4751e3efb92b96dc",
}


def _pkg_md5():
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rows = "".join(
            "%s  ./lmh1fn_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in sorted(os.listdir(d))
            if f.endswith(".py")
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


_S = {"fn": None, "ok": None, "why": "", "n": {}}


def _fn():
    if _S["fn"] is None:
        from sgl_nvidia_mega.muse_spark.components import final_norm as fn

        _S["fn"] = fn
        ok, why = fn.pins_match()
        if not ok:
            ok, why = _repin(fn, why)
        _S["ok"], _S["why"] = ok, why
        logger.warning(
            "lmh1fn: final_norm pins %s (%s), vec %d",
            "ok" if ok else "MISMATCH",
            why,
            fn.vec_width(),
        )
    return _S["fn"]


def _repin(fn, why0):
    import torch

    took = []
    for rel, pin in fn.PINS.items():
        got = fn.bed.file_sha256(rel) or ""
        if fn.bed.sha_ok(got, pin):
            continue
        if REPIN.get(rel) and got.startswith(REPIN[rel]):
            took.append(f"{rel}@{got[:16]}")
            continue
        return False, f"{why0}; re-pin refused: {rel} sha {got[:16]} not in REPIN"
    if torch.version.git_version not in fn.VALIDATED_TORCH:
        return (
            False,
            f"{why0}; re-pin refused: torch {torch.version.git_version[:12]} not validated",
        )
    return True, "re-pin " + " ".join(took)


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
    if len(args) < 4 or len(args) > 5 or set(kwargs) - set(names[len(args) - 1 :]):
        _cnt("stock:signature")
        return original(*args, **kwargs)
    model = args[0]
    kw = dict(zip(names, args[1:]))
    kw.update(kwargs)
    _cnt("on" + (":cap" if torch.cuda.is_current_stream_capturing() else ""))
    return fn.model_forward(
        original,
        model,
        kw["input_ids"],
        kw["positions"],
        kw["forward_batch"],
        kw.get("input_embeds"),
    )


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    # MuseSpark1xModel._forward is not an SGLang method: the megakernel's sgl_shims splits it out of ``forward`` at
    # component registration (before HookRegistry.apply_hooks), on the checked muse_spark.py revisions and only when
    # some MUSE_VR_* component setting is present, as for the component final_norm, which hooks the same target.
    # Without that split the hook cannot apply (HookRegistry logs the failure; stock).
    from sgl_nvidia_mega.muse_spark import components

    if not components._settings_present():
        logger.warning(
            "lmh1fn: no MUSE_VR_* component setting: sgl_shims will not split MuseSpark1xModel._forward, "
            "so this hook cannot apply"
        )
    HookRegistry.register(
        "sglang.srt.models.muse_spark.MuseSpark1xModel._forward",
        _around,
        HookType.AROUND,
    )
    logger.warning(
        "lmh1fn plugin loaded (%s md5 %s): final_norm on MuseSpark1xModel._forward",
        RELEASE,
        _pkg_md5(),
    )
