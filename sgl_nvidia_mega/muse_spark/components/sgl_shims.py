# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Method boundaries on SGLang main's Muse Spark model that plugin components hook (main layout only).

SGLang main has no ``_forward`` methods on the model classes, which components wrap on the branch layout:

- ``MuseSpark1xModel._forward`` / ``MuseSparkTextForCausalLM._forward``: main's ``forward`` itself (the function
  object, not a copy); ``forward`` becomes a call of ``self._forward`` with the same arguments.
- ``MuseSpark1xForCausalLM``: the module-level name of the renamed class ``MuseSparkTextForCausalLM``.

Installed only when the installed ``sglang/srt/models/muse_spark.py`` has the digest ``MUSE_SPARK_MAIN`` (the revision
these splits were checked against); otherwise nothing is installed and components that depend on a boundary step aside
through their own pins.
"""

from __future__ import annotations

import importlib
import logging

logger = logging.getLogger("muse_vr_plugin")

# The SGLang names this module reads through importlib (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/models/muse_spark.py": (
        "MuseSpark1xModel",
        "MuseSparkTextForCausalLM",
        "forward(self, input_ids, positions, forward_batch, input_embeds)",
    ),
}

MODEL_RELPATH = "sglang/srt/models/muse_spark.py"
# sha256 of the revision of MODEL_RELPATH these splits were checked against, line by line
MUSE_SPARK_MAIN = "b559180f3e2b88d64461ea69381fced5bb1e0c155aa9e05088245e12bc4905cd"

_installed: list = []


def _split_forward(cls):
    """``cls._forward`` = main's ``forward`` (same function object); ``forward`` calls ``self._forward``."""
    main_forward = cls.forward

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        return self._forward(input_ids, positions, forward_batch, input_embeds)

    forward.__qualname__ = f"{cls.__qualname__}.forward"
    cls._forward = main_forward
    cls.forward = forward


def install() -> list:
    """Install the shims once per process on main's layout at the checked revision; returns what was installed."""
    from . import bed, sgl_compat

    if _installed or sgl_compat.layout() != "main":
        return list(_installed)
    got = bed.file_sha256(MODEL_RELPATH)
    if not bed.sha_ok(got, MUSE_SPARK_MAIN):
        bed.report(
            "sgl_shims",
            False,
            reason=f"{MODEL_RELPATH} sha256 {(got or '<missing>')[:16]} not a checked revision",
        )
        return []
    ms = importlib.import_module("sglang.srt.models.muse_spark")
    _split_forward(ms.MuseSpark1xModel)
    _split_forward(ms.MuseSparkTextForCausalLM)
    ms.MuseSpark1xForCausalLM = ms.MuseSparkTextForCausalLM
    _installed.extend(
        [
            "MuseSpark1xModel._forward",
            "MuseSparkTextForCausalLM._forward",
            "MuseSpark1xForCausalLM",
        ]
    )
    bed.report("sgl_shims", True, installed=list(_installed))
    return list(_installed)
