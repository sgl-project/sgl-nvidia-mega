# SPDX-License-Identifier: Apache-2.0
"""NVIDIA extensions to the shared SGLang megakernel contract."""

from typing import Any, Callable, Optional

import msgspec
from sglang.kernels.plugin_kernels.megakernel.spec import (
    MEGAKERNEL_API_VERSION,
    BuiltMegakernel,
    MegakernelSpec,
    Requirements,
)

from .launch import LaunchChecks

SGLANG_READS = {
    "kernels/plugin_kernels/megakernel/spec.py": (
        "MEGAKERNEL_API_VERSION",
        "BuiltMegakernel",
        "MegakernelSpec",
        "Requirements",
        "server_args",
        "config_disable_reasons",
    ),
}


# Keep v5 during the transition to the provider-owned binding in SGLang v6.
SUPPORTED_API_VERSIONS = (5, 6)


def _supported_api_version(version: int) -> int:
    if version not in SUPPORTED_API_VERSIONS:
        raise RuntimeError(
            f"sgl-nvidia-mega supports megakernel API versions {SUPPORTED_API_VERSIONS}, "
            f"but SGLang provides version {version}"
        )
    return version


API_VERSION = _supported_api_version(MEGAKERNEL_API_VERSION)


class NvidiaRequirements(Requirements, frozen=True):
    """Launch and device requirements for an NVIDIA provider."""

    resident_blocks: int = 0  # SMs the persistent grids need


class NvidiaMegakernelSpec(MegakernelSpec, frozen=True):
    """Target or draft provider served by the NVIDIA binding."""

    requires: NvidiaRequirements
    # Optional tensor entry for multi-token verify, given weights and a deadline.
    tensor_verify_binding_kind: int = 0
    tensor_verify_build: Optional[Callable[[Any, float], BuiltMegakernel]] = None
    # A key of binding.BINDING_KINDS. Empty selects by architecture.
    binding: str = ""
    # The build offers SupportsPrefillBody.
    prefill_graph: bool = False

    def __post_init__(self):
        # SGLang v5 already applies the NVIDIA defaults before the model check.
        if API_VERSION == 5:
            return
        # msgspec.structs.replace can pass through a previously wrapped check.
        check = self.config_disable_reasons
        if isinstance(check, LaunchChecks):
            check = check.model_check
        checks = LaunchChecks(self.name, self.requires.server_args, check)
        msgspec.structs.force_setattr(self, "config_disable_reasons", checks)
