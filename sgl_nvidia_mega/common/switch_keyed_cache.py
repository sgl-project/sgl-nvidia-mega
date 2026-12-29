# SPDX-License-Identifier: Apache-2.0
"""Opt-in: key SGLang's on-disk compile caches by the switches in effect.

``SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE=1`` points ``SGLANG_CACHE_DIR`` and
``SGLANG_JIT_CACHE_DIR`` at an ``env-<hash>`` subdirectory of where they would be, the hash
taken over every ``SGLANG_OPT_*``, ``SGLANG_NVIDIA_MEGA*``, ``K31DRAFT_*`` and ``MUSE_VR_*``
variable. A server started with the switch set of an earlier one finds that server's warm
cache; a server with another set starts cold.

Two GLM-5.3-Flash servers started one after the other in one container, the second with
fewer switches on, crashed the second in its serving warmup with ``an illegal
instruction``. Clearing ``~/.cache/sglang`` alone prevented it; clearing the FlashInfer,
CuTe DSL and DeepGEMM caches did not. The entry under that root that is keyed without the
switch has not been identified, so this keys the whole root. Nothing that is compiled or
run changes, only where the caches live. ``SGLANG_SIMULATE_ACC_*`` is not a key: a run with
simulated acceptance and one with real acceptance on the same build share a cache.
"""

from __future__ import annotations

import hashlib
import os

ENV = "SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE"
_APPLIED = "SGLANG_NVIDIA_MEGAKERNEL_SWITCH_KEYED_CACHE_TAG"
PREFIXES = ("SGLANG_OPT_", "SGLANG_NVIDIA_MEGA", "K31DRAFT_", "MUSE_VR_")
_NOT_KEYS = (ENV, _APPLIED)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def switch_hash(environ=None) -> str:
    environ = os.environ if environ is None else environ
    items = sorted(
        (k, v)
        for k, v in environ.items()
        if k.startswith(PREFIXES) and k not in _NOT_KEYS
    )
    return hashlib.sha256(repr(items).encode()).hexdigest()[:16]


def apply() -> str:
    """Key the cache directories; idempotent, children inherit the keyed paths."""
    tag = os.environ.get(_APPLIED)
    if tag:
        return tag
    tag = f"env-{switch_hash()}"
    base = os.environ.get("SGLANG_CACHE_DIR") or os.path.expanduser("~/.cache/sglang")
    jit = os.environ.get("SGLANG_JIT_CACHE_DIR") or os.path.join(base, "jit")
    os.environ["SGLANG_CACHE_DIR"] = os.path.join(base, tag)
    os.environ["SGLANG_JIT_CACHE_DIR"] = os.path.join(jit, tag)
    os.environ[_APPLIED] = tag
    return tag
