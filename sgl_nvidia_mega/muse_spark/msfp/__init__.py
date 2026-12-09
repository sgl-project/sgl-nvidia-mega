# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp: Benjamin Chislett's Muse Spark plugins (handoff ``muse-solis-handoff-12-26``), moved into the megakernel.

Each subpackage here was a separate SGLang plugin (``sglang.srt.plugins`` entry point, loaded through
``SGLANG_PLUGINS``) that hooks Muse Spark's forward or its DFlash draft through SGLang's ``HookRegistry``. They now
register from this package, behind one switch:

``MUSE_VR_MSFP=<name>,<name>,...``: the plugins to register, by their former entry-point names, in the order SGLang's
loader ran them (the entry points sat on ``PYTHONPATH`` ahead of this package, so they registered before every
``components`` hook). Each plugin keeps its own settings (``AGX=1``, ``D3=1``, ...), read as before.

The switch alone does not turn on ``sgl_compat`` / ``sgl_shims`` (``components._settings_present``): a server that ran
these plugins without any megakernel component (a prefill role) still runs without them.

Stage 1 of the port keeps each plugin's own hooks. A plugin that cannot register reports why and leaves SGLang stock.
"""

from __future__ import annotations

import importlib
import logging
import os

logger = logging.getLogger(__name__)

SWITCH = "MUSE_VR_MSFP"

# former entry-point name -> (module under this package, its entry function)
ENTRIES: dict[str, tuple[str, str]] = {
    # the forward: attention, MoE, GEMMs and the collectives inside them
    "agx": ("agx.agx_plugin", "register"),
    "car16": ("car16.car16_plugin", "register"),
    "car16x": ("car16x.car16x_plugin", "register"),
    "db16": ("db16.db16_plugin", "register"),
    "dcl8q": ("dcl8q.dcl8q_plugin", "register"),
    "dmoe6": ("dmoe6.dmoe6_plugin", "register"),
    "dmoe8": ("dmoe8.dmoe8_plugin", "register"),
    "dswa": ("m11.dswa_plugin", "register"),
    "fmha4": ("fmha6.fmha4_plugin", "register"),
    "fxt1": ("fxt1.fxt1_plugin", "register"),
    "hop2aro": ("hop2aro.hop2aro_plugin", "register"),
    "hop3s1": ("hop3s1.hop3s1_plugin", "register"),
    "hop6finrt": ("hop6finrt.hop6finrt_plugin", "register"),
    "lmh1fn": ("lmh1fn.lmh1fn_plugin", "register"),
    "m9": ("m9.m9_plugin", "register"),
    "m11": ("m11.m11_plugin", "register"),
    "memcap_symm": ("memcap_symm.memcap_symm", "register"),
    "minlat": ("minlat.minlat_plugin", "register"),
    "mka": ("mka.mka_plugin", "register"),
    "mkb": ("mkb.mkb_plugin", "register"),
    "pfk2": ("pfk2.pfk2_plugin", "register"),
    "pfm2dg_eng": ("pfm2dg_eng.pfm2dg_eng", "register"),
    "pt19": ("pt19.pt19_plugin", "register"),
    "skew2": ("skew2.skew2_plugin", "register"),
    # the DFlash draft and the speculative step
    "pfk": ("pfk.pfk_plugin", "register"),
    "draft2": ("draft2.draft2_plugin", "register"),
    "draft3": ("draft3.draft3_plugin", "register"),
    "draft5": ("draft5.draft5_plugin", "register"),
    "draft6": ("draft6.draft6_plugin", "register"),
    "draft12": ("draft12.draft12_plugin", "register"),
    "dtail1": ("dtail1.dtail1_plugin", "register"),
    "dtail2": ("dtail2.dtail2_plugin", "register"),
    "host2": ("host2w.host2_plugin", "register"),
    "host3": ("host3.host3_plugin", "register"),
    "mintail": ("mintail.mintail_plugin", "register"),
    "mintail3": ("vtails.mintail3_plugin", "register"),
    "mintail4": ("mintail4.mintail4_plugin", "register"),
}

# Plugins that find each other through sys.modules under their former top-level names (dtail1 reads agx_plugin and
# host2_plugin, skew2 reads m9_plugin): registered under those names too once imported.
ALIASES = {
    "agx": "agx_plugin",
    "host2": "host2_plugin",
    "m9": "m9_plugin",
}

_registered: dict[str, bool] | None = None


def enabled() -> list[str]:
    return [x.strip() for x in os.environ.get(SWITCH, "").split(",") if x.strip()]


def _plugin_source(name: str):
    """Make HookRegistry name the former plugin as each hook's source (the engage logs keep their ``plugin=`` names)."""
    try:
        from sglang.srt.plugins import _current_plugin_source
        from sglang.srt.plugins.hook_registry import HookSource
    except ImportError:
        return None, None
    var = _current_plugin_source
    return var, var.set(HookSource(plugin_name=name, dist_name="sgl-nvidia-mega"))


def register_all() -> dict[str, bool]:
    """Register the plugins named by MUSE_VR_MSFP, once, in that order; returns name -> registered."""
    global _registered
    if _registered is not None:
        return _registered
    from sgl_nvidia_mega.muse_spark.components import bed

    import sys

    _registered = {}
    names = enabled()
    if names:
        # The image's source overlays first: their code sat inside the stock functions, under every plugin's hooks.
        var, token = _plugin_source("msfp_overlays")
        try:
            from sgl_nvidia_mega.muse_spark.msfp import overlays

            done = overlays.register()
            bed.report("msfp:overlays", True, reason=",".join(done))
            _registered["overlays"] = True
        except Exception as e:  # noqa: BLE001
            bed.report("msfp:overlays", False, reason=f"registration failed: {type(e).__name__}: {e}")
            _registered["overlays"] = False
        finally:
            if var is not None:
                var.reset(token)
    for name in names:
        if name not in ENTRIES:
            bed.report(f"msfp:{name}", False, reason="not a ported plugin")
            _registered[name] = False
            continue
        module, entry = ENTRIES[name]
        var, token = _plugin_source(name)
        try:
            mod = importlib.import_module(f"{__name__}.{module}")
            if name in ALIASES:
                sys.modules.setdefault(ALIASES[name], mod)
            getattr(mod, entry)()
            ok = True
            bed.report(f"msfp:{name}", True)
        except Exception as e:  # noqa: BLE001 - a failed opt-in leaves SGLang stock
            bed.report(f"msfp:{name}", False, reason=f"registration failed: {type(e).__name__}: {e}")
            ok = False
        finally:
            if var is not None:
                var.reset(token)
        _registered[name] = ok
    if _registered:
        logger.info("msfp: %d of %d plugins registered: %s", sum(_registered.values()), len(_registered),
                    [k for k, v in _registered.items() if v])
    return _registered
