# SPDX-License-Identifier: Apache-2.0
"""JIT loader of the 64-CTA index front (index_front_s.cuh); index_front.SmallIndexFront drives it."""

from functools import cache
from pathlib import Path

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
}


@cache
def load():
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "k31_index_front_s",
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        cuda_wrappers=[("run", "k31_index_front_s::Binding::run")],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
    )
