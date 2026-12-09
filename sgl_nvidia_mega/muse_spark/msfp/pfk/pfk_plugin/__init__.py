"""PFKERN-1 SGLang general plugin: DFLASH context projection before the target's SP exit gather.

Loaded through the ``sglang.srt.plugins`` entry point (the dist-info next to this package); put the parent dir on
PYTHONPATH. Default off: loading the plugin alone changes nothing.

  PFK_DFLASH_PREGATHER_FC=1    In an SP prefill, MuseSparkTextForCausalLM.forward packs the DFLASH taps on the local
                               token shard ([M/tp, 5 x 8192]) and all-gathers them (2.7 GB per 32k chunk at TP4). The
                               drafter's ``project_target_hidden`` then runs the replicated fc on all M tokens
                               (32768 x 40960 -> 8192, ~11 ms). With this switch the drafter fc runs on the local shard
                               before the gather (~2.8 ms) and the gather moves [M, 8192] (537 MB); the drafter then
                               applies only ``hidden_norm``. Row-wise op, so the gather commutes with it.
  PFK_DFLASH_PREGATHER_MIN_TOKENS=1024   pass-through for smaller passes (keeps decode-sized row counts, e.g. the
                               megakernel draft-aux rows, on the stock path).
  PFK_DFLASH_PREGATHER_CHECK=N also run the stock gather + fc on the first N eligible passes (eager only) and log
                               bitwise equality / max |diff| of the projected context per rank. Validation only.

Hooks (no file overlay):
  AFTER   sglang.srt.models.dflash.DFlashDraftModel.__init__              remember the drafter (DFlash2 inherits it)
  AROUND  sglang.srt.layers.layernorm_sp.sp_exit_gather                   project [*, 5H] bf16 shards before gathering
  AROUND  sglang.srt.models.dflash.DFlashDraftModel.project_target_hidden [N, H] input -> hidden_norm only

Eligible only when the drafter fc is replicated (SGLANG_OPT_DFLASH_TP_AUX_FC off: a column-split fc would need an
all-to-all) and has more than one context feature. Numerics: the same fc on the same rows; cuBLAS may choose a
different kernel for M/tp rows than for M rows, so the result is Q1 if the CHECK pass shows bitwise equality, else Q2.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger("pfk_plugin")

_DRAFT = None          # the DFLASH drafter module (one per process)
_STATE = {"applied": 0, "checked": 0, "projected_in": 0, "warned_split": False}


def _on(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


def _min_tokens() -> int:
    return int(os.environ.get("PFK_DFLASH_PREGATHER_MIN_TOKENS", "1024"))


def _check_n() -> int:
    return int(os.environ.get("PFK_DFLASH_PREGATHER_CHECK", "0") or "0")


def _dims(d):
    fc = d.fc
    k = int(fc.input_size if getattr(d, "quantizable", False) else fc.in_features)
    return k, int(d.config.hidden_size)


def _fc(d, x):
    y = d.fc(x)
    return y[0] if isinstance(y, tuple) else y


def _eligible(d) -> bool:
    if d is None or not hasattr(d, "fc") or not hasattr(d, "hidden_norm"):
        return False
    if getattr(d, "fc_tp_columns", None) is not None:
        if not _STATE["warned_split"]:
            _STATE["warned_split"] = True
            logger.warning("pfk: DFLASH pre-gather fc skipped: fc is TP column-split (SGLANG_OPT_DFLASH_TP_AUX_FC=1)")
        return False
    k, h = _dims(d)
    return k != h


def _draft_init_after(result, self, *args, **kwargs):
    global _DRAFT
    _DRAFT = self
    try:
        k, h = _dims(self)
        logger.warning("pfk: DFLASH drafter registered (%s, fc %d -> %d, tp split %s)", type(self).__name__, k, h,
                       getattr(self, "fc_tp_columns", None))
    except Exception:  # dims unknown until the fc exists; eligibility re-checks at call time
        pass
    return None


def _rank() -> int:
    try:
        from sglang.srt.runtime_context import get_parallel
        return int(get_parallel().tp_rank)
    except Exception:
        return -1


def _gather_around(original, *args, **kwargs):
    x = args[0] if args else kwargs.get("hidden_states")
    d = _DRAFT
    if (d is None or x is None or x.ndim != 2 or not _eligible(d)):
        return original(*args, **kwargs)
    k, h = _dims(d)
    num_tokens = args[1] if len(args) > 1 else kwargs.get("num_tokens")
    if (int(x.shape[-1]) != k or x.dtype.itemsize != 2 or num_tokens is None or int(num_tokens) < _min_tokens()):
        return original(*args, **kwargs)
    import torch

    rest = tuple(args[1:])
    kw = {kk: vv for kk, vv in kwargs.items() if kk != "hidden_states"}
    proj = _fc(d, x)
    ref = None
    capturing = torch.cuda.is_current_stream_capturing()
    if _check_n() and _STATE["checked"] < _check_n() and not capturing:
        # Stock path first: its gather output may live in a reused workspace, so take ours last.
        full = original(x, *rest, **kw)
        ref = _fc(d, full)
        del full
    out = original(proj, *rest, **kw)
    _STATE["applied"] += 1
    if _STATE["applied"] == 1 or _STATE["applied"] % 2000 == 0:
        logger.warning("pfk: DFLASH pre-gather fc applied (n=%d, local rows %d, k %d -> %d, capturing %s)",
                       _STATE["applied"], int(x.shape[0]), k, h, capturing)
    if ref is not None:
        _STATE["checked"] += 1
        diff = (out.float() - ref.float()).abs()
        logger.warning("pfk-check rank %d pass %d: rows %d bitwise_equal %s max_abs %.6g n_diff %d of %d "
                       "ref_absmean %.4g", _rank(), _STATE["checked"], int(out.shape[0]), bool(torch.equal(out, ref)),
                       float(diff.max()) if diff.numel() else 0.0, int((diff > 0).sum()), diff.numel(),
                       float(ref.float().abs().mean()) if ref.numel() else 0.0)
        del diff, ref
    return out


def _project_around(original, self, target_hidden, *args, **kwargs):
    if (target_hidden is not None and target_hidden.ndim == 2 and _eligible(self)):
        k, h = _dims(self)
        if int(target_hidden.shape[-1]) == h:
            _STATE["projected_in"] += 1
            if _STATE["projected_in"] == 1:
                logger.warning("pfk: DFLASH drafter received pre-projected context [%d, %d]; hidden_norm only",
                               int(target_hidden.shape[0]), h)
            return self.hidden_norm(target_hidden)
    return original(self, target_hidden, *args, **kwargs)


def register():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    on = []
    if _on("PFK_DFLASH_PREGATHER_FC"):
        HookRegistry.register("sglang.srt.models.dflash.DFlashDraftModel.__init__", _draft_init_after, HookType.AFTER)
        HookRegistry.register("sglang.srt.layers.layernorm_sp.sp_exit_gather", _gather_around, HookType.AROUND)
        HookRegistry.register("sglang.srt.models.dflash.DFlashDraftModel.project_target_hidden", _project_around,
                              HookType.AROUND)
        on.append(f"dflash_pregather_fc(min_tokens={_min_tokens()}, check={_check_n()})")
    logger.warning("pfk plugin loaded: %s", on or "nothing")
