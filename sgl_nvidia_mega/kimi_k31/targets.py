# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Which architecture directory serves a GPU: ``sm103/`` on SM103 (GB300, B300) and
SM100 (B200, GB200), ``sm107/`` on SM107 (VR200), none elsewhere.

``select`` is the only place that maps an architecture to a directory. The spec refuses
a TP size or a draft token count the directory does not serve (``tp_reasons``,
``verify_reasons``); the model-level code imports its kernels through ``module``, so no
file under ``sm103/`` or ``sm107/`` asks which architecture it runs on. The DFlash2
draft kernels (``sm103/draft``) have no SM107 counterpart: the draft megakernel is TP16
only.

This module imports without a GPU, SGLang or CuTe DSL.
"""

from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass
from types import ModuleType
from typing import Optional, Sequence, Tuple

SM100, SM103, SM107 = (10, 0), (10, 3), (10, 7)


@dataclass(frozen=True)
class Target:
    name: str
    # The architecture directory, as a package.
    package: str
    # The TP sizes its kernels serve; empty: every size the spec admits.
    tp_sizes: Tuple[int, ...] = ()
    # The draft tokens a request its TARGET_VERIFY kernels serve; empty: every count
    # the verify contract admits.
    verify_query_widths: Tuple[int, ...] = ()
    # Whether a DCP sparse verify selection runs beside the direct query gather
    # instead of after it (the gather's first reader is then the sparse core). False:
    # the selection's cross-rank merge waits for the gather.
    selection_beside_direct_gather: bool = False
    # The largest row count of a DCP sparse verify step whose index-K the folded MLA query
    # (``folded_index``) stores; 0: the layer's own index-key chain writes it.
    folded_verify_rows: int = 0


GB300 = Target("GB300", "sgl_nvidia_mega.kimi_k31.sm103")
# The SM107 kernels are tuned and served at TP8 only. Its KDA verify schedules
# (``sm107/k3/kda/verify.py``) cover 5 draft tokens a request; at another count the
# core would run a schedule that faults on SM107. Its folded query serves the verify
# steps the target covers: 5 rows a request at 1 to 8 requests.
RUBIN = Target(
    "Rubin (VR200)",
    "sgl_nvidia_mega.kimi_k31.sm107",
    tp_sizes=(8,),
    verify_query_widths=(5,),
    selection_beside_direct_gather=True,
    folded_verify_rows=40,
)


def select(sm: Sequence[int]) -> Optional[Target]:
    """The target on compute capability ``sm``, or None."""
    sm = tuple(int(v) for v in sm)
    if sm in (SM100, SM103):
        return GB300
    if sm == SM107:
        return RUBIN
    return None


def tp_reasons(sm: Sequence[int], tp: int) -> list[str]:
    """Why the target on compute capability ``sm`` does not serve TP ``tp``; empty when
    it does, or when ``sm`` has no target (the spec's architectures refuse that)."""
    target = select(sm)
    if target is None or not target.tp_sizes or int(tp) in target.tp_sizes:
        return []
    return [
        f"Kimi K3.1 megakernel on {target.name} serves TP {list(target.tp_sizes)}, "
        f"not TP{int(tp)}"
    ]


def verify_reasons(sm: Sequence[int], query_width: int) -> list[str]:
    """Why the target on compute capability ``sm`` does not serve TARGET_VERIFY at
    ``query_width`` draft tokens a request; empty when it does, or when ``sm`` has no
    target."""
    target = select(sm)
    widths = target.verify_query_widths if target is not None else ()
    if not widths or int(query_width) in widths:
        return []
    served = ", ".join(f"Q{q}" for q in widths)
    return [
        f"Kimi K3.1 megakernel on {target.name} serves TARGET_VERIFY at {served}, "
        f"not Q{int(query_width)}"
    ]


@functools.cache
def current() -> Target:
    """The target of this process's GPUs. Without a GPU, or on an architecture the spec
    refuses anyway, ``GB300``: the modules still import."""
    import torch

    if not torch.cuda.is_available():
        return GB300
    return select(torch.cuda.get_device_capability()) or GB300


def module(suffix: str) -> ModuleType:
    """Module ``suffix`` (``k3.kda.verify``) of this process's architecture directory."""
    return importlib.import_module(f"{current().package}.{suffix}")
