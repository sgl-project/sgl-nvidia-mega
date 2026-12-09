# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""HOP-3 S1 / AG-norm consumer variants: JIT wrapper for csrc/s1_ag_norm.cuh (see its header for the knobs).

Bitwise the served muse_spark_all_gather_norm_residual row kernel at the same virtual width (Q1).
"""

from __future__ import annotations

import functools
import os

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": (
        "load_jit",
        "make_cpp_args",
    ),
}


_HERE = os.path.dirname(os.path.abspath(__file__))


def _stock_csrc() -> str:
    import sglang.kernels.jit as j

    return os.path.join(os.path.dirname(j.__file__), "csrc", "muse_spark")


@functools.lru_cache(maxsize=None)
def module(
    hidden,
    world,
    vt,
    nt,
    min_blocks,
    skip_push,
    early,
    wmode,
    input_scale,
    has_post_w,
    has_gate,
    pdl=True,
):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(
        hidden,
        world,
        vt,
        nt,
        min_blocks,
        pdl,
        skip_push,
        early,
        wmode,
        input_scale,
        has_post_w,
        has_gate,
    )
    return load_jit(
        "hop3_s1_ag_norm",
        *args,
        cuda_files=[os.path.join(_HERE, "csrc", "s1_ag_norm.cuh")],
        cuda_wrappers=[("run", f"Hop3S1AgNorm<{args}>::run")],
        extra_cuda_cflags=["-O3"],
        extra_include_paths=[_stock_csrc()],
    )


def run(
    mod,
    comm,
    local,
    stream,
    output,
    new_stream,
    post_weight,
    pre_weight,
    alpha,
    beta,
    post_eps,
    pre_eps,
    grid_cap=0,
):
    mod.run(
        comm.get_communicator(),
        local,
        stream,
        output,
        new_stream,
        post_weight,
        pre_weight,
        alpha,
        beta,
        float(post_eps),
        float(pre_eps),
        int(grid_cap),
    )
    return output, new_stream
