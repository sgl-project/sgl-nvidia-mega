# SPDX-License-Identifier: Apache-2.0
"""DRAFT-6 rung 1c (patch path): the draft6-owned copy of draft5's rung-1b fused draft attention + KV append
(csrc/d6_attn.cuh, namespace d6vr::attn). Same kernel as draft5_plugin/csrc/draft_attn_append.cuh except the DSMEM
merge maps column tiles to CTAs for any kSplits with kD / kSplits a multiple of 8 (d5 static_asserts kDS == 8, i.e.
16 splits only):
  splits 16: byte-identical schedule and arithmetic to d5 (bitwise d5, Q1; lab att3 / lab6 chk 0)
  splits 8:  8-CTA clusters, kDS 16 (2 fragment tiles per CTA): B8 fits one wave (d5 16-CTA clusters: at most 7
             resident, B8 = two waves). The 8-way split-K partial merge (fp32, same online-softmax combine) sums 8
             partials of 256 keys instead of 16 of 128 -> reduction order only (Q2; att3: <= 1 bf16 ulp on the output)
Same call signature and argument order as draft5_plugin.attn.module_append."""
from __future__ import annotations

import functools
from pathlib import Path

_CSRC = Path(__file__).resolve().parent / "csrc" / "d6_attn.cuh"


@functools.lru_cache(maxsize=None)
def module_append(q_tokens: int, group: int, splits: int, pdl: bool, early: bool = False, pre: bool = False,
                  rows: int = 1, parts: int = 2):
    from sglang.kernels.jit.utils import load_jit, make_cpp_args

    args = make_cpp_args(q_tokens, group, splits, pdl, bool(early), bool(pre), int(rows), int(parts))
    return load_jit("draft6_attn_d6", *args, cuda_files=[str(_CSRC)],
                    cuda_wrappers=[("run", f"d6vr::attn::DraftAttnAppend<{args}>::run")])
