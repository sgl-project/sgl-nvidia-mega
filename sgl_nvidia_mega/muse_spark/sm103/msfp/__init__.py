# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""msfp: Muse Spark serving plugins for GB300, registered as SGLang hooks.

Each subpackage hooks Muse Spark's forward or its DFlash draft through SGLang's ``HookRegistry``. Every plugin is a
slot of ``--enable-nvidia-megakernel`` (``SLOT_PLUGINS``; their rules: ``runtime/slots.py``): on GB300 its hooks
register with the flag (``components.register_hooks``) in their ``ORDER`` place and pass through until ``gate.on``
says the slot runs. Without the flag none registers.

The plugins are built for GB300 (``sm_103``, ``spec.COMPONENT_ISAS["sm103"]``): on any other device none of them
registers and SGLang stays stock. A plugin that cannot register reports why and leaves SGLang stock.
"""

from __future__ import annotations

import functools
import importlib
import logging

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/__init__.py": ("_current_plugin_source",),
    "srt/plugins/hook_registry.py": ("HookSource",),
}


logger = logging.getLogger(__name__)

# plugin name -> (module under this package, its entry function)
ENTRIES: dict[str, tuple[str, str]] = {
    # the forward: attention, MoE, GEMMs and the collectives inside them
    "dmoe6": ("dmoe6.dmoe6_plugin", "register"),
    "dmoe8": ("dmoe8.dmoe8_plugin", "register"),
    "dswa": ("m11.dswa_plugin", "register"),
    "fxt1": ("fxt1.fxt1_plugin", "register"),
    "hop2aro": ("hop2aro.hop2aro_plugin", "register"),
    "hop3s1": ("hop3s1.hop3s1_plugin", "register"),
    "m9": ("m9.m9_plugin", "register"),
    "m11": ("m11.m11_plugin", "register"),
    "minlat": ("minlat.minlat_plugin", "register"),
    "mka": ("mka.mka_plugin", "register"),
    "mkb": ("mkb.mkb_plugin", "register"),
    "pt19": ("pt19.pt19_plugin", "register"),
    "skew2": ("skew2.skew2_plugin", "register"),
    # the DFlash draft and the speculative step
    "draft2": ("draft2.draft2_plugin", "register"),
    "draft3": ("draft3.draft3_plugin", "register"),
    "draft5": ("draft5.draft5_plugin", "register"),
    "draft6": ("draft6.draft6_plugin", "register"),
    "dtail1": ("dtail1.dtail1_plugin", "register"),
    "host2": ("host2w.host2_plugin", "register"),
    "mintail3": ("vtails.mintail3_plugin", "register"),
    "mintail4": ("mintail4.mintail4_plugin", "register"),
}

# The slots of --enable-nvidia-megakernel among the plugins (runtime.SHIPPED_SLOTS)
SLOT_PLUGINS = frozenset(
    {
        "draft2",
        "host2",
        "mintail3",
        # the PD decode group
        "dmoe6",
        "dmoe8",
        "draft3",
        "draft6",
        "dtail1",
        "dswa",
        "fxt1",
        "hop2aro",
        "hop3s1",
        "m11",
        "m9",
        "mka",
        "mkb",
        "pt19",
        "skew2",
        # the last group
        "minlat",
        "mintail4",
        "draft5",
    }
)

# The order plugins on a shared target wrap in.
ORDER = (
    "dmoe6",
    "dmoe8",
    "draft2",
    "draft3",
    "draft5",
    "draft6",
    "dtail1",
    "fxt1",
    "hop2aro",
    "hop3s1",
    "host2",
    "dswa",
    "m11",
    "m9",
    "minlat",
    "mintail4",
    "mintail3",
    "mka",
    "mkb",
    "pt19",
    "skew2",
)

_registered: dict[str, bool] | None = None
# Whether the plugins registered on this device (register_all's architecture check passed); None: not checked yet
_arch_ok: bool | None = None


def slot_on(name: str) -> bool:
    """Whether slot plugin ``name`` runs: the flag's decision."""
    from sgl_nvidia_mega.muse_spark import gate

    return gate.on(name)


def flag_decides() -> bool:
    """Whether the flag decides the slots in this process."""
    from sgl_nvidia_mega.muse_spark import gate

    return gate.flag_build()


@functools.lru_cache(maxsize=None)
def facts():
    """The server's setup facts (``runtime.server_facts``), for the per-setup constants a slot plugin takes (call it
    only once ``flag_decides()``: the arguments are published)."""
    from sgl_nvidia_mega.muse_spark.runtime import server_facts

    return server_facts()


def arch_ok() -> bool:
    """Whether the plugins registered on this device (GB300); False before register_all."""
    return bool(_arch_ok)


def _arch_refusal() -> str | None:
    """Why the plugins must not register on this device (None: they may); the GB300 set's architecture check."""
    from sgl_nvidia_mega.muse_spark import components

    try:
        return components._set_refusal("sm103")
    except Exception as e:  # noqa: BLE001 - unknown architecture: stay stock
        return f"architecture check failed: {type(e).__name__}: {e}"


def _plugin_source(name: str):
    """Make HookRegistry name the plugin as each hook's source (the engage logs keep their ``plugin=`` names)."""
    from sglang.srt.plugins import _current_plugin_source
    from sglang.srt.plugins.hook_registry import HookSource

    var = _current_plugin_source
    return var, var.set(HookSource(plugin_name=name, dist_name="sgl-nvidia-mega"))


def register_all() -> dict[str, bool]:
    """Register the slot plugins, once, in ORDER, on GB300 only; returns {} (every plugin is a slot: whether its hooks
    registered is its HOOK_REFUSAL, read by the flag's build)."""
    global _registered, _arch_ok
    if _registered is not None:
        return _registered
    _registered = {}
    _arch_ok = _arch_refusal() is None
    if not _arch_ok:
        return _registered
    # The fawx overlay (full_attn_wide's fawxm variant): it passes through unless the slot runs
    source = None
    try:
        source = _plugin_source("msfp_overlays")
        from sgl_nvidia_mega.muse_spark.sm103.msfp import overlays

        overlays.register_fawx()
    except Exception as e:  # noqa: BLE001 - the slot's fawxm variant stays stock
        logger.warning(
            "msfp: the fawx overlay did not register: %s: %s", type(e).__name__, e
        )
    finally:
        if source is not None:
            source[0].reset(source[1])
    for name in ORDER:
        # its hooks pass through until the flag runs the slot
        _register_slot(name)
    return _registered


def _register_slot(name: str) -> None:
    """Register a slot plugin's hooks (its HOOK_REFUSAL tells the flag's build whether they did)."""
    module, entry = ENTRIES[name]
    source = None
    try:
        source = _plugin_source(name)
        mod = importlib.import_module(f"{__name__}.{module}")
        getattr(mod, entry)()
    except Exception as e:  # noqa: BLE001 - the slot stays off (the build reads HOOK_REFUSAL)
        logger.warning(
            "msfp: slot plugin %s did not register: %s: %s", name, type(e).__name__, e
        )
    finally:
        if source is not None:
            source[0].reset(source[1])
