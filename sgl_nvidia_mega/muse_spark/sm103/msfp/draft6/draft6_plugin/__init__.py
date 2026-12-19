# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-6 SGLang plugin: DFlash drafter step-time levers on the TP8 mk D (see hooks.py); slot ``draft6``."""

# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def register():
    global HOOK_REFUSAL
    from . import hooks

    hooks.register()
    HOOK_REFUSAL = ""
