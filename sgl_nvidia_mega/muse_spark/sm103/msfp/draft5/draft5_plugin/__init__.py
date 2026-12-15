# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-5 SGLang plugin: DFlash draft attention on the TP8 decode (see hooks.py)."""

# Why the hooks did not register at plugin load ("" once they did); the flag's build reads it
HOOK_REFUSAL = "the hook did not register at plugin load"


def register():
    global HOOK_REFUSAL
    from . import hooks

    hooks.register()
    HOOK_REFUSAL = ""
