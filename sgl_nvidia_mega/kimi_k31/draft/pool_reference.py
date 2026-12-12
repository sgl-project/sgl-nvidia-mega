# SPDX-License-Identifier: Apache-2.0
"""Reference: the corrector's block-shared candidate pool built per vocab shard.

SGLang (``domino_utils.corrector_unary_scores``) builds the pool of a block from the
full logits: score_v = max over the corrected slots of logit[slot, v], pool = the K
ids of largest score (``torch.topk(sorted=False)``: order and boundary ties
unspecified), and returns every slot's logit at the pool ids. At batch 1 in the draft
graph it all-gathers the full logits first.

This is the same pool without the full gather, in the two publish phases the MK kernels
use, written for clarity (one process stands in for the TP ranks; ``shards`` are the
ranks' contiguous vocabulary ranges, rank-major):

1. each rank takes its shard's top-K' (K' = min(K, shard width)) of score and
   publishes the values;
2. every rank finds the global K-th value t and how many of the K are ties at t
   (n_tie = K - #{score > t}); ties go to the smallest ids (lower ranks first, smaller
   id first within a rank), so the pool is exact and deterministic: (value desc, id asc);
3. each rank publishes its selected ids (score > t, and its share of the ties) with
   every corrected slot's logit at them; the merge concatenates the ranks in order, so
   ``candidate_ids`` come out ascending.

A rank's selected ids are all in its published top-K' (the global top-K takes at most
K' from one shard), so phase 1 holds everything phase 2 needs.
"""

from __future__ import annotations

from typing import Sequence

import torch


def pool_from_shards(
    shard_logits: Sequence[torch.Tensor], pool_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``shard_logits``: per rank [bs, slots, width_r] (rank-major vocabulary ranges).
    Returns (candidate_ids [bs, K] int64 ascending, scores [bs, slots, K] fp32)."""
    bs, slots = shard_logits[0].shape[:2]
    starts, start = [], 0
    for x in shard_logits:
        starts.append(start)
        start += x.shape[-1]
    k = int(pool_size)
    if not 0 < k <= start:
        raise ValueError(f"pool size {k} for a vocabulary of {start}")
    ids_out = torch.empty((bs, k), dtype=torch.int64)
    scores_out = torch.empty((bs, slots, k), dtype=torch.float32)
    for b in range(bs):
        # phase 1: per-rank top-K' values of the max over slots
        score = [x[b].float().amax(dim=0) for x in shard_logits]
        published = [s.topk(min(k, s.numel())).values for s in score]
        values = torch.cat(published)
        t = values.topk(k).values[-1]
        n_tie = k - int((values > t).sum())
        # phase 3 (2 is the threshold above, the same on every rank)
        picked = []
        for r, s in enumerate(score):
            above = torch.nonzero(s > t).flatten()
            ties = torch.nonzero(s == t).flatten()[:n_tie]
            n_tie -= ties.numel()
            local = torch.sort(torch.cat((above, ties))).values
            picked.append((r, local))
        ids = torch.cat([local + starts[r] for r, local in picked])
        rows = torch.cat(
            [shard_logits[r][b].float()[:, local] for r, local in picked], dim=-1
        )
        ids_out[b], scores_out[b] = ids, rows
    return ids_out, scores_out
