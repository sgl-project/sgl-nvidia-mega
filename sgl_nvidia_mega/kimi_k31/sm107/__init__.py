# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Rubin (SM107) kernels of the Kimi K3.1 target-verify megakernel at TP8; k3/ holds its
Kimi K3 base. ``kimi_k31/targets.py`` picks this directory on SM107."""

# The TP size these kernels serve (``targets.RUBIN``): the ranks of a mailbox and the
# shards of a weight.
TP = 8
