# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""RK-PUB: router-logit ready words for an early-starting expert kernel (dmoe6 E1-R).

Producer: the RK-TC router (``rk_tc.router_logits(.., ctl=row(layer))``, T in 2..m9_plugin.RK_MAX). Its logits are the
plain RK-TC logits (bitwise; FP32 [T, 256] row-major, raw: before the e_score_correction bias and scoring), written to
the tensor the router returns. After the last owner CTA's store it releases this layer's ready words.

Control block ``ctl()``: int32 [ROWS, 144] per device (rows 576 B, 16 B aligned), row = the MoE layer's ``layer_idx``:

  word 0         step: bumped once per model forward (``bump()``, at MuseSpark1xModel.forward's start, main stream, a
                 plain torch kernel with no PDL trigger, so everything after it in the forward starts after it completes)
  words 1..3     reserved (0)
  words 4 + 4 b + q   ready[b][q], b = 8-row token block (rows 8 b .. 8 b + 7, b < 32, so T <= 256), q = 64-expert quarter
                 (experts 64 q .. 64 q + 63): equals word 0 once those logits are visible. Each router CTA writes the
                 words of its own tile (blocks of its token tile, quarters of its expert tile), so a block's four words
                 can land at different times; padded rows of the last token tile are written too.
  words 132..143 reserved (0)

Consumer protocol (graph-replay safe, no reset): ``expected = ctl[layer, 0]`` (plain load: bump() completed before
the forward's first kernel started); for each token block b it needs, spin until all four ``ready[b][0..3]`` (one 16 B
``ld.acquire.gpu.v4.u32`` at word 4 + 4 b, or four scalar ld.acquire) equal ``expected``; then read rows 8 b .. 8 b + 7
of the logits. Bound the spin in eager mode: under CUDA lazy module loading, a kernel's first-ever launch on any stream
can wait for a spinning kernel to exit, so an unbounded eager spin can deadlock (graph replays load every kernel at
capture). Dispatch host-side with ``engaged(layer, T)``: True iff this process's last router call at that layer (traced
eagerly or during graph capture) published at that T. Every other call (T = 1, T > 256,
non-RK-TC router, RK-PUB off: the dmoe6 slot does not run) publishes nothing and its consumer must not wait.
"""

from __future__ import annotations

import torch

ROWS, WORDS = 64, 144
READY0 = 4  # ready[b][q] = word READY0 + 4 b + q
_CTL = {}
LAST = {}  # layer -> T of the last publishing router call (host side, at trace / capture time)


def _dev(device=None) -> int:
    if device is None:
        return torch.cuda.current_device()
    return torch.device(device).index if not isinstance(device, int) else device


def ctl(device=None) -> torch.Tensor:
    """The control block (allocate eagerly, e.g. at model init: never first inside a graph capture)."""
    d = _dev(device)
    t = _CTL.get(d)
    if t is None:
        t = torch.zeros(
            (ROWS, WORDS), dtype=torch.int32, device=torch.device("cuda", d)
        )
        _CTL[d] = t
    return t


def row(layer: int, device=None) -> torch.Tensor:
    return ctl(device)[layer]


def bump(device=None) -> None:
    ctl(device)[:, 0].add_(1)


def engaged(layer: int, t: int) -> bool:
    return LAST.get(layer) == t
