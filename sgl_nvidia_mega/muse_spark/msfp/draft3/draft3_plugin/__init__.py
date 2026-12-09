# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-3 SGLang plugin: DFlash drafter GEMM-chain levers on the TP8 decode (see hooks.py)."""


def register():
    from . import hooks

    hooks.register()
