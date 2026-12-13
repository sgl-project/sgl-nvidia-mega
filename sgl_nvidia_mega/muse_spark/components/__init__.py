# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Muse Spark kernels, registered as hooks on SGLang's own forward.

Each component replaces one call inside SGLang's forward -- a norm, an attention call, a boundary reduction --
through ``sglang.srt.plugins.hook_registry``. Each is a slot of ``--enable-nvidia-megakernel`` (``SLOT_COMPONENTS``;
their rules: ``runtime/slots.py``): with the flag, its hooks register in each model process before the model is
built (``register_hooks``, the spec's ``register_hooks``) on an architecture it is built for, and pass through until the
flag's build runs the slot (``gate``). Without the flag nothing registers and SGLang runs its own code.

ORDER IS LOAD-BEARING. Several components hook the same call and must wrap each other in a fixed order; the comments
on COMPONENTS and in ``register_hooks`` say which and why. Do not sort this list.

A component that cannot engage -- a pinned SGLang source that has moved, a model that does not match -- reports why
and leaves SGLang stock. It never half-engages.

``muse_spark/sm103`` holds the components built for GB300 only (``SM103``): the loader reads the device's
architecture once, through NVML, and registers that set only on an architecture ``spec.COMPONENT_ISAS`` lists for it.

Rubin (sm_107) keeps the Rubin line as it was before the slots: ``--enable-nvidia-megakernel`` serves GB300 only
(``spec.ISAS``; on any other device SGLang refuses the flag with the spec's reason), and on an sm_107 device the plugin
load runs the Rubin loader (``register_all``, ``_register_all_sm107``): the ``MUSE_VR_*`` opt-in components of ``SM107_COMPONENTS``,
in that order, the Rubin set from ``muse_spark/sm107`` (``SM107``), and, for the modules of this package that the slots
changed, the Rubin line's copies in ``components/rubin_shared`` (``RUBIN_SHARED``), imported under their own names.
No slot hook registers there, and the msfp plugins do not load.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.machinery
import importlib.util
import logging
import os
import sys
from pathlib import Path

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/compile/paths.py": ("DEFAULT_INCLUDE",),
}


logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_OVERRIDE_INCLUDE = _HERE / "include"
# sha256 of python/sglang/kernels/jit/include/sgl_kernel/warp.cuh at the pinned SGLang revision
_UPSTREAM_WARP_SHA256 = (
    "a4dbbd6a40780cd5f7b815f001ead3b4dccb8cfdb3532937951ccf71a4a747a6",
    "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db",
)
# sha256 of the same header once upstream carries the fix itself (SGLang PR #44137, on main): byte-identical to this
# plugin's copy without its attribution lines, so there is nothing to override
_UPSTREAM_WARP_FIXED_SHA256 = (
    "264e64c3f386a70de938ed831f05f7a5f3c4b3ed9cfea58e1fbad433a8f860db"
)
_state: dict = {"engaged": None, "warp_fixed_upstream": False}

# Order matters; see the module docstring.
COMPONENTS = (
    "ctx_proj_overlap",
    "ctx_proj_prefill",  # after ctx_proj_overlap: its projection hook takes only the tensor its SP exit handed out
    "draft_candidates",
    "draft_boundary",
    "draft_kv_append",
    "input_norm",  # registers first, ahead of the msfp plugins (register_hooks)
    "verify_mk",  # wraps layer instances at build, outside every class-level hook
    "verify_attn",
    "prefill_qkn",
    "selector_proj_overlap",
)
# Registered ahead of the msfp plugins: its hook on MuseSpark1xModel.forward is the innermost, inside theirs
INPUT_FIRST = "input_norm"

# The slots of --enable-nvidia-megakernel (runtime.SHIPPED_SLOTS): their hooks register on an architecture they are
# built for and pass through until the flag's build runs them (gate).
SLOT_COMPONENTS = frozenset(
    {
        "verify_mk",
        "draft_candidates",
        "draft_boundary",
        "selector_proj_overlap",
        "input_norm",
        "prefill_qkn",
        "ctx_proj_prefill",
        "ctx_proj_overlap",
        "verify_attn",  # the full_attn_wide and swa_t slots
        "draft_kv_append",
    }
)


# The GB300-only set: components whose code lives in muse_spark/sm103, built for the architectures spec.COMPONENT_ISAS
# lists for it. verify_mk runs TensorRT-LLM's decode megakernel built for sm_103a there.
SM103 = frozenset(
    {
        "verify_mk",
        "selector_proj_overlap",
    }
)
SM103_PACKAGE = "sgl_nvidia_mega.muse_spark.sm103"

# spec.COMPONENT_ISAS key -> (members, package, name in the loader's reports)
ARCH_SETS = {
    "sm103": (SM103, SM103_PACKAGE, "sm103"),
}

# ---- Rubin (sm_107): the Rubin line's loader, as before the slots (_register_all_sm107) ----

# Order matters; see the module docstring. The MUSE_VR_* opt-in components the Rubin loader registers.
SM107_COMPONENTS = (
    "ctx_kv_counter",  # before nvfp4_kv: its context-function chain wraps the function this one installs (innermost)
    "nvfp4_kv",  # first after ctx_kv_counter: kv_draftwin's sizing hook wraps its per-token bytes
    "ar_attn_boundary",
    "pull_bounded",
    "verify_logits_gather",
    "ctx_proj_overlap",
    "ctx_proj_prefill",  # after ctx_proj_overlap: its projection hook takes only the tensor its SP exit handed out
    "spec_sample_split",
    "softmax_split",
    "draft_candidates",
    "draft_boundary",
    "draft_attn",
    "final_norm",
    "draft_kv_append",
    "input_norm",
    "verify_mk",  # own hook target (install_megakernel); wraps layer instances, outside every class-level hook
    "verify_attn",
    "kv4_dec",  # after verify_attn: its hook wraps verify_attn's
    "moe_ld",  # before moe_tail: wraps the experts' forward and the routed-MoE call
    "bf16_ldw",  # BF16-expert layers: wraps their weight preparation, TRT-LLM forward and the routed BF16 MoE call
    "moe_tail",
    "proj_publish",  # after moe_ld / moe_tail: rebinds the model module's pooler / unpooler call names and prepare_input
    "unorm_boundary",  # wraps FusedPostNormResidualPreNorm.forward_jit (the boundary kernel call itself)
    "fin2",
    "fin_2shot",  # after fin2 (exclusive with it): wraps the finalize op, MuseSpark1xMoE._forward_tp and its workspace setter
    "hb0_rr",  # after fin2: both wrap the finalize op; this one takes only the call right behind its expert kernel
    "mid_rs",  # after ar_attn_boundary, final_norm, input_norm and moe_ld: wraps their layer / model hooks
    "moe_tactic",
    "gemm_pick",  # after pool_tgv where present: wraps the shape rule it may already have wrapped
    "gemm_lt",  # after gemm_pick: takes only calls the (wrapped) rules leave to cuBLAS
    "prefill_moe_tactic",
    "prefill_moe_x",  # before sp_fp4_dispatch: that hook adds the per-token scales and calls this one
    "sp_gate",
    "o_rowshard",  # wraps the SP o_proj / QKV entry points and the model load (moves the o_proj slices at load)
    "fp8_prefill",  # after o_rowshard (its QKV path calls o_rowshard's join) and gemm_lt (its dispatch hook is outermost)
    "sp_combine_inplace",
    "pfin",  # wraps the finalize op's CuTe-DSL call (sp_combine_inplace only picks its destination)
    "rs_samem",  # after fp8_prefill: wraps its qkv all-gather (the fence it records) and SGLang's GEMM + reduce-scatter
    "small_extend_attn",
    "xattn_b",  # own extend-attention op; refuses to engage next to extend_attn / small_extend_attn / prefill_attn
    "sp_fp4_dispatch",
    "car_table",
    "prefill_attn",
    "prefill_qkn",
    "kv_draftwin",
    "draft_topk",
    "draft_head_lt",
    "verify_topk_sample",  # last: its hooks wrap the other components' hooks
)

# Components whose entry point is not called ``register``.
SM107_ENTRY: dict[str, str] = {
    "pull_bounded": "engage",
    "moe_tactic": "engage",
    "gemm_pick": "engage",
    "prefill_moe_tactic": "engage",
    "prefill_moe_x": "engage",
    "sp_gate": "engage",
    "sp_combine_inplace": "engage",
    "pfin": "engage",
    "small_extend_attn": "engage",
    "xattn_b": "engage",
    "sp_fp4_dispatch": "engage",
}

# The Rubin set: components whose code lives in muse_spark/sm107, built for the architectures SM107_COMPONENT_ISAS lists
# for it. They keep their places in SM107_COMPONENTS.
SM107 = frozenset(
    {
        "ctx_kv_counter",
        "verify_logits_gather",
        "softmax_split",
        "draft_attn",
        "moe_ld",
        "bf16_ldw",
        "moe_tail",
        "proj_publish",
        "unorm_boundary",
        "fin2",
        "fin_2shot",
        "hb0_rr",
        "mid_rs",
        "moe_tactic",
        "prefill_moe_tactic",
        "prefill_moe_x",
        "o_rowshard",
        "fp8_prefill",
        "rs_samem",
        "car_table",
        "prefill_attn",
        "draft_topk",
        "draft_head_lt",
    }
)
SM107_PACKAGE = "sgl_nvidia_mega.muse_spark.sm107"

# The Rubin loader's architecture sets: the Rubin set, and the GB300-only set as it was then (refused on sm_107)
SM107_ARCH_SETS = {
    "sm107": (SM107, SM107_PACKAGE, "Rubin"),
    "sm103": (frozenset({"verify_mk", "ctx_kv_counter"}), SM103_PACKAGE, "sm103"),
}

# The architectures each set is built for (= spec.COMPONENT_ISAS; test_muse_spark_rubin_loader.py checks). Held here
# so the Rubin loader does not import the GB300 spec module.
SM107_COMPONENT_ISAS = {
    "components": frozenset({"sm_103", "sm_107"}),
    "sm107": frozenset({"sm_107"}),
    "sm103": frozenset({"sm_103"}),
}

# Modules of this package that the slots changed: on sm_107 each is imported, under its own name and file location,
# from the Rubin line's copy in components/rubin_shared (module name -> path relative to this package)
RUBIN_SHARED = {
    f"{__name__}.{rel[:-3].replace('/', '.')}": rel
    for rel in (
        "sgl_compat.py",
        "ctx_proj_lt.py",
        "ctx_proj_overlap.py",
        "ctx_proj_prefill.py",
        "draft_boundary.py",
        "draft_candidates.py",
        "draft_kv_append.py",
        "input_norm.py",
        "prefill_qkn.py",
        "verify_attn.py",
        "ops/full_attn_wide.py",
        "ops/prefill_qkn.py",
        "ops/swa_t.py",
        "ops/swa_verify_attn.py",
    )
}
RUBIN_SHARED_DIR = _HERE / "rubin_shared"

_registered: dict[str, bool] | None = None


def _capability() -> tuple[int, int] | None:
    """This node's GPU compute capability, or None. Read through NVML, so loading the components never initializes
    CUDA in the process."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            return int(major), int(minor)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 - no NVML: the architecture is unknown
        return None


def _set_refusal(key: str) -> str | None:
    """Why architecture set ``key`` (``ARCH_SETS``) must not register on this node (None: it may). Read once per
    process, and only when some component setting is present."""
    from sgl_nvidia_mega.muse_spark.spec import COMPONENT_ISAS

    cc = _capability()
    isa = f"sm_{cc[0]}{cc[1]}" if cc else None
    if isa in COMPONENT_ISAS[key]:
        return None
    return (
        f"the {ARCH_SETS[key][2]} set is built for {sorted(COMPONENT_ISAS[key])}; "
        f"this device is {isa or 'unknown (no NVML)'}"
    )


def _engage_warp_redux_volatile() -> bool:
    import sglang.kernels.jit.utils.compile.paths as paths

    upstream = Path(paths.DEFAULT_INCLUDE[-1]) / "sgl_kernel" / "warp.cuh"
    try:
        digest = hashlib.sha256(upstream.read_bytes()).hexdigest()
    except OSError as e:
        logger.error(
            "muse_spark: cannot read %s (%s); warp_redux_volatile NOT engaged",
            upstream,
            e,
        )
        return False
    if digest == _UPSTREAM_WARP_FIXED_SHA256:
        _state["warp_fixed_upstream"] = (
            True  # the installed header already has the fix: no override needed
        )
        return False
    if digest != _UPSTREAM_WARP_SHA256:
        logger.error(
            "muse_spark: %s sha256 %s does not match the pinned %s; warp_redux_volatile NOT engaged",
            upstream,
            digest[:16],
            _UPSTREAM_WARP_SHA256[:16],
        )
        return False
    inc = str(_OVERRIDE_INCLUDE)
    if inc not in paths.DEFAULT_INCLUDE:
        paths.DEFAULT_INCLUDE.insert(
            0, inc
        )  # in place: modules that imported the list see the change
    return True


def _on_sm107() -> bool:
    """Whether this node's GPU is one the Rubin set is built for (sm_107): the loader then runs the Rubin loader."""
    cc = _capability()
    return cc is not None and f"sm_{cc[0]}{cc[1]}" in SM107_COMPONENT_ISAS["sm107"]


def _disabled(name: str) -> bool:
    return name in {
        x.strip()
        for x in os.environ.get("MUSE_VR_PLUGIN_DISABLE", "").split(",")
        if x.strip()
    }


def _sm107_set_refusal(key: str) -> str | None:
    """Why the Rubin loader's architecture set ``key`` (``SM107_ARCH_SETS``) must not register on this node (None: it
    may). Read once per process, and only when some component setting is present."""
    cc = _capability()
    isa = f"sm_{cc[0]}{cc[1]}" if cc else None
    if isa in SM107_COMPONENT_ISAS[key]:
        return None
    return (
        f"the {SM107_ARCH_SETS[key][2]} set is built for {sorted(SM107_COMPONENT_ISAS[key])}; "
        f"this device is {isa or 'unknown (no NVML)'}"
    )


def _sm107_refusal() -> str | None:
    """Why the Rubin set must not register on this node (None: it may)."""
    return _sm107_set_refusal("sm107")


def _sm107_engage_warp_redux_volatile() -> bool:
    if _disabled("warp_redux_volatile"):
        logger.warning(
            "muse_spark: warp_redux_volatile disabled by MUSE_VR_PLUGIN_DISABLE"
        )
        return False
    return _engage_warp_redux_volatile()


def _settings_present() -> bool:
    """Whether some component setting (a MUSE_VR_* variable other than the loader's own) is present."""
    _infra = {"MUSE_VR_PLUGIN_SITE", "MUSE_VR_ENGAGE_DIR", "MUSE_VR_PLUGIN_DISABLE"}
    return any(k.startswith("MUSE_VR_") and k not in _infra for k in os.environ)


class _RubinSharedFinder:
    """Imports the modules of ``RUBIN_SHARED`` from their Rubin-line copies: same module name, ``__file__`` the
    module's own location (the copies find their CUDA sources next to it), code read from the copy."""

    def find_spec(self, fullname, path=None, target=None):
        rel = RUBIN_SHARED.get(fullname)
        if rel is None:
            return None
        loader = importlib.machinery.SourceFileLoader(
            fullname, str(RUBIN_SHARED_DIR / rel)
        )
        return importlib.util.spec_from_file_location(
            fullname, str(_HERE / rel), loader=loader
        )


def _install_rubin_shared() -> None:
    """Put the Rubin-line copies in place of this package's modules the slots changed, before any of them imports."""
    if any(isinstance(f, _RubinSharedFinder) for f in sys.meta_path):
        return
    early = sorted(name for name in RUBIN_SHARED if name in sys.modules)
    # imported before the loader ran: these keep the slot-era code in this process
    if early:
        logger.error(
            "muse_spark: %s imported before the Rubin loader ran; they are not the Rubin line's copies",
            early,
        )
    sys.meta_path.insert(0, _RubinSharedFinder())


def _register_all_sm107() -> dict[str, bool]:
    """The Rubin line's loader (as before the slots): every component of SM107_COMPONENTS registers behind its own
    MUSE_VR_* switch; returns name -> engaged."""
    global _registered
    _install_rubin_shared()
    from . import bed

    bed.ENGAGE_DIR_ENV = bed.SM107_ENGAGE_DIR_ENV
    if _state["engaged"] is None:
        from . import bed, sgl_compat

        # Engine modules that moved between SGLang layouts stay importable under the names components use. Only when
        # some MUSE_VR_* setting is present: a process with no component settings imports nothing extra.
        if _settings_present():
            try:
                aliases = sgl_compat.install_aliases()
                bed.report(
                    "sgl_compat",
                    True,
                    layout=sgl_compat.layout(),
                    aliases=sorted(aliases),
                )
                from . import sgl_shims

                sgl_shims.install()  # main layout at a checked revision only; records its own decision
            except Exception as e:  # noqa: BLE001 - components that need a missing alias step aside on their own
                bed.report(
                    "sgl_compat",
                    False,
                    layout=sgl_compat.layout(),
                    reason=f"{type(e).__name__}: {e}",
                )
        else:
            bed.report(
                "sgl_compat",
                False,
                layout=sgl_compat.layout(),
                reason="no component enabled",
            )
        _state["engaged"] = _sm107_engage_warp_redux_volatile()
        if _state["warp_fixed_upstream"]:
            bed.report(
                "warp_redux_volatile",
                False,
                reason="the installed warp.cuh already carries the fix",
            )
        else:
            bed.report("warp_redux_volatile", _state["engaged"])
    from sgl_nvidia_mega.muse_spark.components import bed

    # An architecture set registers only on an architecture it is built for; without any component setting nothing
    # can engage, so its modules are not imported then either.
    off = dict.fromkeys(SM107_ARCH_SETS, "no component enabled")
    if _settings_present():
        for key in SM107_ARCH_SETS:
            try:
                off[key] = _sm107_set_refusal(key)
            except Exception as e:  # noqa: BLE001 - this set stays off; the GB300 set registers as before
                off[key] = f"architecture check failed: {type(e).__name__}: {e}"
            if off[key] is not None:
                bed.report(key, False, reason=off[key])
    _registered = {}
    for name in SM107_COMPONENTS:
        # a name with one copy per architecture (verify_mk) comes from the set this node admits
        keys = [k for k, (members, _, _) in SM107_ARCH_SETS.items() if name in members]
        key = next((k for k in keys if off[k] is None), keys[0] if keys else None)
        if key is not None and off[key] is not None:
            _registered[name] = False
            continue
        module = (
            f"{SM107_ARCH_SETS[key][1]}.{name}"
            if key is not None
            else f"{__name__}.{name}"
        )
        try:
            mod = importlib.import_module(module)
            ok = bool(getattr(mod, SM107_ENTRY.get(name, "register"))())
        except Exception as e:  # noqa: BLE001 - a failed opt-in leaves SGLang stock
            bed.report(
                name, False, reason=f"registration failed: {type(e).__name__}: {e}"
            )
            ok = False
        _registered[name] = ok
    on = sorted(k for k, v in _registered.items() if v)
    logger.info(
        "muse_spark: %d of %d components engaged: %s",
        len(on),
        len(SM107_COMPONENTS),
        on,
    )
    return _registered


def register_all() -> dict[str, bool]:
    """The plugin load's entry, in every process: on Rubin (sm_107) the Rubin line's loader registers its components;
    elsewhere nothing registers here (GB300's hooks register with the flag: ``register_hooks``)."""
    if _registered is not None:
        return _registered
    if _on_sm107():
        return _register_all_sm107()
    return {}


def register_hooks() -> dict[str, bool]:
    """Register GB300's hooks once, with ``--enable-nvidia-megakernel`` (the spec's ``register_hooks``), in each model
    process before the model is built; returns name -> engaged.

    A component that raises is recorded as not engaged and SGLang stays stock
    for it: a failed opt-in must never take the server down.
    """
    global _registered
    if _registered is not None:
        return _registered
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    from . import bed

    # An architecture set registers only on an architecture it is built for.
    off = {}
    for key in ARCH_SETS:
        try:
            off[key] = _set_refusal(key)
        except Exception as e:  # noqa: BLE001 - this set stays off; the GB300 set registers as before
            off[key] = f"architecture check failed: {type(e).__name__}: {e}"
        if off[key] is not None:
            bed.report(key, False, reason=off[key])
    _registered = {}
    if INPUT_FIRST in COMPONENTS:
        _register_component(INPUT_FIRST, off)
    # The msfp plugins register next, ahead of the other components: hooks on a shared target wrap in that order.
    msfp.register_all()
    for name in COMPONENTS:
        if name != INPUT_FIRST:
            _register_component(name, off)
    # The msfp per-instance overrides wrap every hook on their methods (as the instance attributes they replace did):
    # registered last, on the architecture the msfp plugins registered on
    if msfp.arch_ok():
        try:
            from sgl_nvidia_mega.muse_spark.sm103.msfp import instance_hooks

            instance_hooks.register()
        except Exception as e:  # noqa: BLE001 - a plugin that overrides an instance then refuses at its push
            logger.warning(
                "muse_spark: the msfp instance hooks did not register: %s: %s",
                type(e).__name__,
                e,
            )
    on = sorted(k for k, v in _registered.items() if v)
    logger.info(
        "muse_spark: %d of %d components engaged: %s", len(on), len(COMPONENTS), on
    )
    return _registered


def _register_component(name: str, off: dict) -> None:
    """Register component ``name`` from the architecture set this node admits; records whether it engaged."""
    from . import bed

    keys = [k for k, (members, _, _) in ARCH_SETS.items() if name in members]
    key = next((k for k in keys if off[k] is None), keys[0] if keys else None)
    if key is not None and off[key] is not None:
        _registered[name] = False
        return
    module = f"{ARCH_SETS[key][1]}.{name}" if key is not None else f"{__name__}.{name}"
    try:
        mod = importlib.import_module(module)
        ok = bool(mod.register())
    except Exception as e:  # noqa: BLE001 - a component that fails to register leaves SGLang stock
        bed.report(name, False, reason=f"registration failed: {type(e).__name__}: {e}")
        ok = False
    _registered[name] = ok
