# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-6 SGLang plugin: DFlash drafter step-time levers on the TP8 mk D (see hooks.py)."""


def register():
    from . import hooks

    hooks.register()
