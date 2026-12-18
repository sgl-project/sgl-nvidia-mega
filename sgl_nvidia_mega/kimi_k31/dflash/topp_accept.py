# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 DFlash round's sampled accept on the megakernel's top-p kernel.

Where the round runs SGLang's sampled accept on the gathered verify logits (top-p, block verification, a
corrector's candidate pool: everything the per-token megakernel accept does not take), this runs it in one
launch (``sm103/draft/topp_accept.cuh``) instead of SGLang's ``build_speculative_verify_target_probs``
(softmax over the vocabulary and flashinfer's AIR top-p renorm), the dense-q scatter and
``chain_speculative_sampling_triton``. Declared numerics: the same target distribution (top-p truncation of
softmax(logits / T), renormalized; ties at the boundary kept, as flashinfer), the same acceptance rule (block
verification or per token, as the round's setup) and the same residual / bonus distribution; not bitwise (its
own Philox draws, an exponential race for the bonus, exact top-p masses).

Every rank runs it on the same gathered logits, draft block, candidates, q and Philox offset, and its reductions
run in a fixed order, so every rank decides the same block bit for bit: no rank-0 broadcast follows it. Each
verify row is one cluster of 16 CTAs at up to WIDE_MAX_ROWS rows (where they all fit at once), else of 8.

It serves a sampled batch with or without top-p; a batch with top-k or min-p, or verify logits or candidates
of a layout or size it was not built for, runs SGLang's sampled accept, the reason logged once on TP rank 0.
Every condition is host state the ranks share.

"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch

# The SGLang names this module reads (sampling_info's fields); test/unit/test_contract.py pins them.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
    "srt/sampling/sampling_batch_info.py": (
        "temperatures",
        "top_ps",
        "facts",
        "need_top_k",
        "need_top_p",
        "need_min_p",
    ),
}

# 16-CTA clusters up to this many verify rows (K5 / K7 at one request). In the engine the round's aux fc GEMM runs
# beside the accept on its side stream; there a 16-CTA launch at 12-16 rows takes SMs the GEMM would use and is
# slower than the 8-CTA one (GB300 nsys, K5 b2: 83 vs 74 us), while at 6-8 rows it is never slower.
WIDE_MAX_ROWS = 8
# Candidates per draft row its scratch holds: a selector's top-k (16 / 32) or a corrector's pool (2048 by
# default).
MAX_CANDIDATES = 4096
# Verify rows its scratch holds at most (bs x block; 16 MB of candidate records at MAX_CANDIDATES): a round
# beyond it runs SGLang's sampled accept.
MAX_ROWS = 256
# The architectures whose sm103/ kernels this package runs (K3.1 runs its sm103/ code on SM100 as well).
SERVED_CAPABILITIES = ((10, 0), (10, 3))

logger = logging.getLogger(__name__)


def build_refusal(device: Any, *, block_size: int) -> Optional[str]:
    """Why no top-p accept is built for this runtime, or None; the same on every rank."""
    device = torch.device(device)
    if device.type != "cuda":
        return f"a {device.type} device"
    capability = tuple(torch.cuda.get_device_capability(device))
    if capability not in SERVED_CAPABILITIES:
        return (
            f"sm_{capability[0]}{capability[1]} (its kernel is built for SM100 / SM103)"
        )
    from ..sm103.draft.topp_accept import MAX_BLOCK

    if not 2 <= int(block_size) <= MAX_BLOCK:
        return f"block {block_size} (it serves 2..{MAX_BLOCK})"
    return None


class TopPAcceptPhase:
    """The round's sampled accept on the megakernel; ``build`` returns None where it is not built."""

    def __init__(
        self,
        kernel,
        *,
        vocab,
        block_size,
        block_verification,
        tp_rank,
    ):
        self.kernel = kernel
        self.vocab = int(vocab)
        self.block = int(block_size)
        self.block_verification = bool(block_verification)
        self._tp_rank = int(tp_rank)
        self._handed_back = set()
        self._active_logged = False
        self.rounds = 0

    @classmethod
    def build(
        cls,
        *,
        device,
        vocab,
        block_size,
        max_bs,
        block_verification,
        seed,
        tp_rank,
    ) -> Optional[TopPAcceptPhase]:
        """Its JIT kernel and scratch for ``max_bs`` requests (an int, or a callable read only where it is
        built), at load; None (logged on TP rank 0) where the device or the block keeps SGLang's sampled
        accept."""
        reason = build_refusal(device, block_size=block_size)
        kernel = None
        if reason is None:
            from ..sm103.draft import topp_accept as kernels

            if callable(max_bs):
                max_bs = max_bs()
            if not kernels.cluster_for(int(vocab)):
                reason = f"a {int(vocab)}-token vocabulary (no cluster holds its rows)"
            else:
                kernel = kernels.TopPAccept(
                    torch.device(device),
                    vocab=int(vocab),
                    max_rows=min(int(max_bs) * int(block_size), MAX_ROWS),
                    max_candidates=MAX_CANDIDATES,
                    seed=int(seed),
                    wide_max_rows=WIDE_MAX_ROWS,
                )
        if reason is not None:
            if int(tp_rank) == 0:
                logger.info(
                    "NVIDIA megakernel: top-p block accept off (%s); sampled rounds keep SGLang's "
                    "sampled accept",
                    reason,
                )
            return None
        if int(tp_rank) == 0:
            logger.info(
                "NVIDIA megakernel: top-p block accept built (vocab %d, cluster %d, cluster 16 up to %d rows, "
                "SMEM %s B/CTA, up to %d rows x %d candidates, %s verification, rank-invariant decision)",
                int(vocab),
                kernel.cluster,
                kernel.wide_rows,
                kernel.smem,
                kernel.max_rows,
                kernel.max_candidates,
                "block" if block_verification else "per-token",
            )
        return cls(
            kernel,
            vocab=vocab,
            block_size=block_size,
            block_verification=block_verification,
            tp_rank=tp_rank,
        )

    def unserved(
        self, sampling_info, logits, candidate_ids, q_rows, *, bs: int
    ) -> Optional[str]:
        """Why this round's accept stays SGLang's, or None; host state only."""
        if sampling_info.facts.need_top_k:
            return "top-k"
        if sampling_info.facts.need_min_p:
            return "min-p"
        rows = int(bs) * self.block
        if (
            not isinstance(logits, torch.Tensor)
            or logits.dtype != torch.float32
            or logits.dim() != 2
            or logits.stride(1) != 1
        ):
            return "verify logits that are not FP32 rows"
        if logits.shape[0] != rows or logits.shape[1] < self.vocab:
            return f"verify logits {tuple(logits.shape)} (it reads [{rows}, >= {self.vocab}])"
        if (
            candidate_ids.dim() != 3
            or tuple(candidate_ids.shape[:2]) != (int(bs), self.block - 1)
            or tuple(q_rows.shape) != tuple(candidate_ids.shape)
            or candidate_ids.dtype.is_floating_point
            or not q_rows.dtype.is_floating_point
        ):
            return "draft candidates or q of a layout it does not read"
        if not self.kernel.fits(rows, int(candidate_ids.shape[-1]), self.block):
            return f"{rows} rows x {int(candidate_ids.shape[-1])} candidates (beyond its scratch)"
        return None

    def serves(self, sampling_info, logits, candidate_ids, q_rows, *, bs: int) -> bool:
        """Whether it runs this round's accept; a reason it does not is logged once on TP rank 0."""
        reason = self.unserved(sampling_info, logits, candidate_ids, q_rows, bs=bs)
        if reason is None:
            return True
        if reason not in self._handed_back:
            self._handed_back.add(reason)
            if self._tp_rank == 0:
                logger.info(
                    "NVIDIA megakernel: top-p block accept hands a sampled round with %s to SGLang's "
                    "sampled accept (logged once per reason)",
                    reason,
                )
        return False

    def run(self, *, logits, sampling_info, candidates, candidate_ids, q_rows):
        """(accept_len int32 [bs], bonus int64 [bs]): the decision every rank makes."""
        out = self.kernel.run(
            logits=logits,
            temperatures=sampling_info.temperatures,
            top_ps=sampling_info.top_ps if sampling_info.facts.need_top_p else None,
            candidates=candidates,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            block_verification=self.block_verification,
            commit=False,
        )
        self.rounds += 1
        if not self._active_logged:
            self._active_logged = True
            if self._tp_rank == 0:
                logger.info(
                    "NVIDIA megakernel: top-p block accept active (softmax, exact top-p, %s verification "
                    "and the bonus in one launch on the gathered logits; SGLang's top-p renorm passes, "
                    "dense q and chain sampling skipped)",
                    "block" if self.block_verification else "per-token",
                )
        return out[0], out[1]
