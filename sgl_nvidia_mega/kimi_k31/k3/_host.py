# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""SGLang megakernel contract and runtime views used by Kimi K3/K3.1."""

from sglang.kernels.plugin_kernels.megakernel.spec import (
    BuildContext,
    BuiltMegakernel,
    Numerics,
    NumericsKind,
    Step,
)
from sglang.srt.kernel_plugins.megakernel.views import (
    HybridPoolView,
    HybridStepView,
    PreparationView,
)

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "BuildContext",
        "BuiltMegakernel",
        "Numerics",
        "NumericsKind",
        "Step",
    ),
    "srt/kernel_plugins/megakernel/views.py": (
        "HybridPoolView",
        "HybridStepView",
        "PreparationView",
    ),
}

__all__ = [
    "BuildContext",
    "BuiltMegakernel",
    "HybridPoolView",
    "HybridStepView",
    "Numerics",
    "NumericsKind",
    "PreparationView",
    "Step",
]
