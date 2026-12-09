# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-12: registers the fused pre-head glue hook (fnx.py) and logs the plugin's load line."""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("draft12_plugin")
VERSION = "d12fn2"


def _pkg_md5():
    import hashlib

    d = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = sorted(
            os.path.relpath(os.path.join(r, f), d)
            for r, dn, fs in os.walk(d)
            if "__pycache__" not in r
            for f in fs
            if not f.endswith((".pyc", ".pyo"))
        )
        rows = "".join(
            "%s  ./draft12_plugin/%s\n"
            % (hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest(), f)
            for f in rel
        )
    except OSError:
        return "nohash00"
    return hashlib.md5(rows.encode()).hexdigest()[:8]


def register():
    from . import fnx

    fnx_ok = fnx.register()
    logger.warning(
        "draft12 plugin %s loaded (md5 %s): %s",
        VERSION,
        _pkg_md5(),
        "fnx only (installed %s)" % fnx_ok,
    )
