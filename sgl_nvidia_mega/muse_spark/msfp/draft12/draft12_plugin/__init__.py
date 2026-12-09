# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-12 SGLang plugin: the fused pre-head glue of the target decode / verify forward (see fnx.py)."""


def register():
    from . import hooks

    hooks.register()
