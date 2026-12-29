# SPDX-License-Identifier: Apache-2.0
"""The corrector's candidate pool as an MK pool head (no full-logits gather).

``CorrectorPoolHead.run(hidden)`` returns what SGLang's
``domino_utils.corrector_unary_scores`` returns for a pooled corrector (``unary_picks``
[B, U], ``unary_scores`` [B, C, K] FP32, ``candidate_ids`` [B, K]) from the draft hidden
rows [B * rows_per_request, hidden] (the anchor row first, then the S slots):

1. the rank's shard logits [B * rows_per_request, width] BF16 with MK's
   ``PreparedProjection`` (the draft head's tactic; the anchor rows ride along, the GEMM
   is weight-read-bound);
2. ``pool_head.cuh``: per request one cluster of TP CTAs selects the shard's top K by the
   max over the corrected slots, multicasts the K records (id + every corrected slot's
   logit) to every rank, and merges the TP x K records into the global top K (value
   desc, id asc; ascending ids), the algorithm of ``kimi_k31/draft/pool_reference.py``
   in one exchange.

The pool equals SGLang's full-gather pool as a set (up to boundary ties, which go to the
smallest ids here) with identical per-id slot logits; its order is ascending id where
SGLang's ``topk(sorted=False)`` leaves it unspecified.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional

import sglang
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from sglang.kernels.jit.utils import cache_once, load_jit

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("cache_once", "load_jit"),
    "srt/speculative/domino_corrector.py": (
        "CorrectorDraftSampler",
        "pool_head",
        "hidden_products",
        "corrector",
        "embed_proj",
        "input_hidden",
        "lm_head",
        "tp_group",
        "block_size",
        "num_unary_slots",
        "candidate_pool_size",
        "vocab_size",
    ),
    "srt/layers/vocab_parallel_embedding.py": (
        "org_vocab_start_index",
        "num_org_elements",
    ),
    "srt/distributed/parallel_state.py": (
        "cpu_group",
        "device_group",
        "rank_in_group",
        "world_size",
    ),
}

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "k31_corrector_pool_head",
        cuda_files=[str(Path(__file__).with_suffix(".cuh"))],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
        cuda_wrappers=[
            ("run", "PoolHeadKernel::run"),
            ("box_words", "PoolHeadKernel::box_words"),
            ("fits", "PoolHeadKernel::fits"),
        ],
        extra_cuda_cflags=["-O3"],
    )


class PoolSelect:
    """The pool kernel and its symmetric box on ``group`` (one call per draft block, every
    rank with the same requests)."""

    def __init__(
        self,
        *,
        group,
        rank: int,
        ranks: int,
        width: int,
        vocab_start: int,
        pool: int,
        slots: int,
        unary: int,
        max_requests: int,
        device,
        rows_per_request: int = 8,
        first_row: int = 1,
    ):
        self.rank, self.ranks, self.width, self.vocab_start = (
            rank,
            ranks,
            width,
            vocab_start,
        )
        self.pool, self.slots, self.unary = pool, slots, unary
        self.rows_per_request, self.first_row = rows_per_request, first_row
        module = _jit_module()
        words = module.box_words(max_requests, ranks, pool, slots, unary)
        self.box = symm_mem.empty((words,), dtype=torch.int64, device=device)
        self.mc = int(symm_mem.rendezvous(self.box, group).multicast_ptr or 0)
        if not self.mc:
            raise RuntimeError("the corrector pool head needs multicast memory")
        self.box.zero_()  # tag 0 is never a call's
        self.counters = torch.zeros(max_requests, dtype=torch.int64, device=device)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

    def run(
        self,
        logits: torch.Tensor,
        requests: int,
        out: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ):
        """``logits``: this rank's shard [>= requests * rows_per_request, >= width] BF16 (row
        stride free). Returns (unary_picks [B, U], scores [B, C, K], candidate_ids [B, K])."""
        if out is None:
            dev = logits.device
            out = (
                torch.empty((requests, self.unary), dtype=torch.int64, device=dev),
                torch.empty(
                    (requests, self.slots - self.unary, self.pool),
                    dtype=torch.float32,
                    device=dev,
                ),
                torch.empty((requests, self.pool), dtype=torch.int64, device=dev),
            )
        unary_picks, scores, candidate_ids = out
        _jit_module().run(
            logits,
            self.rows_per_request,
            self.first_row,
            self.slots,
            self.unary,
            self.width,
            self.vocab_start,
            self.box,
            self.mc,
            self.counters,
            self.rank,
            self.ranks,
            candidate_ids,
            scores,
            unary_picks,
        )
        return unary_picks, scores, candidate_ids


class CorrectorPoolHead:
    """The shard GEMM plus ``PoolSelect`` for the draft batch sizes ``batch_sizes``."""

    def __init__(
        self,
        lm_head_shard: torch.Tensor,
        *,
        batch_sizes: Iterable[int],
        rows_per_request: int = 8,
        **select,
    ):
        from ..k3.gemm.projection import PreparedProjection
        from .tactics import draft_tactic

        self.rows_per_request = rows_per_request
        width = lm_head_shard.shape[0]
        self.rows = frozenset(rows_per_request * b for b in batch_sizes)
        device = lm_head_shard.device
        tactic = draft_tactic("head", device)
        rows = sorted({rows_per_request * b for b in batch_sizes})
        self.projection = PreparedProjection(
            lm_head_shard.to(torch.bfloat16).contiguous(), {r: tactic for r in rows}
        ).prepare()
        self.logits = torch.empty(rows[-1], width, dtype=torch.bfloat16, device=device)
        self.select = PoolSelect(
            width=width,
            max_requests=max(batch_sizes),
            device=device,
            rows_per_request=rows_per_request,
            **select,
        )

    def run(self, hidden: torch.Tensor):
        """``hidden``: [B * rows_per_request, hidden] BF16, row-major; None for a batch
        size it was not prepared for (the caller's own scores serve it)."""
        rows = hidden.shape[0]
        if rows not in self.rows or not hidden.is_contiguous():
            why = (
                f"draft rows {rows} not contiguous"
                if rows in self.rows
                else f"draft rows {rows} not among the prepared {sorted(self.rows)}"
            )
            _log_once("DFLASH corrector scores: SGLang's for this batch, %s", why)
            return None
        logits = self.logits[:rows]
        self.projection.run(hidden, logits)
        return self.select.run(logits, rows // self.rows_per_request)

    __call__ = run


class CorrectorHiddenProducts:
    """The corrector rollout's two products over the draft hidden (SGLang's
    ``TransformerCorrector.one_launch_inputs``): ``hidden_part`` = hidden x
    ``embed_proj[0].weight[:, :hidden]``^T in FP32 and ``hidden_query`` = ``input_hidden(hidden)``
    in BF16, as two MK split-K GEMMs (weight-read-bound) in place of SGLang's cast, FP32 SIMT
    GEMM, BF16 GEMM and their two cuBLAS split-K reductions. Both accumulate the exact BF16
    products in FP32; the summation order differs, so the outputs are not bitwise SGLang's.

    The GEMMs run over the rows after the first anchor (B * rows_per_request - 1 rows; the
    later requests' anchor rows ride along), so one request's outputs are contiguous as they
    are stored. The second GEMM does not release its dependents: the head GEMM, the pool head
    and the rollout (which reads both outputs before its PDL wait) launch only once it has
    completed, and it completes only after its own PDL wait, i.e. after the first GEMM."""

    def __init__(self, head_weight, query_weight, *, batch_sizes, rows_per_request):
        from ..k3.gemm.projection import PreparedProjection
        from .tactics import draft_tactic

        device = query_weight.device
        tactic = draft_tactic("corrector_products", device)
        if query_weight.shape[1] % (128 * tactic[2]):
            raise ValueError(
                f"hidden {query_weight.shape[1]} not a whole number of split-K tiles"
            )
        rows = sorted({rows_per_request * b - 1 for b in batch_sizes})
        self.rows_per_request, self.rows = rows_per_request, frozenset(rows)
        policies = {r: tactic for r in rows}
        self.part = PreparedProjection(
            head_weight, policies, output_dtype=torch.float32
        ).prepare()
        self.query = PreparedProjection(query_weight, policies, release=False).prepare()
        self.part_out = torch.empty(
            rows[-1] + 1, head_weight.shape[0], dtype=torch.float32, device=device
        )
        self.query_out = torch.empty(
            rows[-1] + 1, query_weight.shape[0], dtype=torch.bfloat16, device=device
        )

    def run(self, hidden: torch.Tensor):
        """``hidden``: [B * rows_per_request, hidden] BF16, row-major; (hidden_part [B, S, E]
        FP32, hidden_query [B, S, W] BF16) over each block's S = rows_per_request - 1 slots,
        or None for a batch size it was not prepared for."""
        rows, r = hidden.shape[0] - 1, self.rows_per_request
        if rows not in self.rows or not hidden.is_contiguous():
            _log_once(
                "DFLASH corrector hidden products: SGLang's for draft rows %d", rows + 1
            )
            return None
        part, query = self.part_out[:rows], self.query_out[:rows]
        self.part.run(hidden[1:], part)
        self.query.run(hidden[1:], query)
        b = (rows + 1) // r
        if b == 1:
            return part.view(1, r - 1, -1), query.view(1, r - 1, -1)
        # Row b * r + s - 1 holds request b's slot s - 1; the anchor rows drop out in a copy.
        part, query = self.part_out[: b * r], self.query_out[: b * r]
        return (
            part.view(b, r, -1)[:, : r - 1].contiguous(),
            query.view(b, r, -1)[:, : r - 1].contiguous(),
        )

    __call__ = run


def attach_hidden_products(sampler, *, batch_sizes: Iterable[int]) -> Optional[str]:
    """Give the sampler the MK hidden products where the weights allow; returns why not
    otherwise (logged once). Local to the rank: every rank has the same corrector."""
    corrector = getattr(sampler, "corrector", None)
    embed_proj = getattr(sampler, "embed_proj", None)
    query = getattr(getattr(corrector, "input_hidden", None), "weight", None)
    head = getattr(embed_proj[0], "weight", None) if embed_proj is not None else None
    reason = None
    if query is None or head is None:
        reason = "no corrector input_hidden / embed_proj[0] weight"
    elif query.dtype != torch.bfloat16 or head.dtype != torch.bfloat16:
        reason = f"weights {query.dtype} / {head.dtype}, not BF16"
    elif head.shape[0] % 64 or query.shape[0] % 64 or head.shape[1] < query.shape[1]:
        reason = f"weight shapes {tuple(head.shape)} / {tuple(query.shape)}"
    if reason is None:
        try:
            sampler.hidden_products = CorrectorHiddenProducts(
                head[:, : query.shape[1]],
                query,
                batch_sizes=batch_sizes,
                rows_per_request=sampler.block_size,
            )
        except (RuntimeError, ValueError) as error:
            reason = f"the GEMMs did not build: {error}"
    if reason is not None:
        _log_once("DFLASH corrector hidden products: SGLang's, %s", reason)
        return reason
    _log_once(
        "DFLASH corrector hidden products: MK split-K GEMMs (hidden %d, part %d FP32, query %d BF16, "
        "draft batch sizes %s)",
        query.shape[1],
        head.shape[0],
        query.shape[0],
        list(batch_sizes),
    )
    return None


_logged: set = set()


def _log_once(message: str, *args) -> None:
    """Log each distinct message once (by its text with the arguments, so every unserved
    batch size and every decline cause is logged)."""
    key = (message, repr(args))
    if key not in _logged:
        _logged.add(key)
        logger.info(message, *args)


def pool_head_fits(*, width, vocab_start, ranks, pool, slots, unary) -> bool:
    """Whether the pool kernel launches with these sizes on the current device (its
    cluster of ``ranks`` CTAs, their shared memory, 24-bit ids, enough records)."""
    return bool(_jit_module().fits(width, vocab_start, ranks, pool, slots, unary))


def attach_pool_head(sampler, *, batch_sizes: Iterable[int]) -> Optional[str]:
    """Give SGLang's ``CorrectorDraftSampler`` the MK pool head for its scores where it
    applies; returns why not otherwise (logged once, with the real cause). Collective over
    the sampler's TP group: the per-rank checks are agreed over the group before anything
    is built, so every rank decides alike."""
    if sampler is None:
        _log_once("DFLASH corrector scores: SGLang's, no corrector sampler")
        return "no corrector sampler"
    lm_head, group = sampler.lm_head, sampler.tp_group
    weight = getattr(lm_head, "weight", None)
    shard = getattr(lm_head, "shard_indices", None)
    corrected = sampler.block_size - 1 - sampler.num_unary_slots
    pool = min(sampler.candidate_pool_size, sampler.vocab_size)
    batch_sizes = tuple(sorted(set(batch_sizes)))
    reason = None
    if not (corrected > 0 and 0 < pool < sampler.vocab_size):
        reason = "no pooled slot (pool 0 or the whole vocabulary)"
    elif group.world_size < 2:
        reason = "no tensor parallelism (the full logits are local)"
    elif weight is None or shard is None or weight.dtype != torch.bfloat16:
        reason = "lm_head is not a BF16 vocab-parallel weight"
    elif torch.cuda.get_device_capability(weight.device)[0] != 10:
        reason = "not an SM100-family GPU (the head's GEMM is built for it)"
    elif shard.org_vocab_start_index + shard.num_org_elements > sampler.vocab_size:
        reason = (
            "the lm_head shards reach past the vocabulary (padded ids SGLang drops)"
        )
    else:
        with torch.cuda.device(weight.device):
            if not pool_head_fits(
                width=shard.num_org_elements,
                vocab_start=shard.org_vocab_start_index,
                ranks=group.world_size,
                pool=pool,
                slots=sampler.block_size - 1,
                unary=sampler.num_unary_slots,
            ):
                reason = (
                    f"pool_head does not launch at TP {group.world_size}, shard "
                    f"{shard.num_org_elements}, pool {pool} (a cluster of one CTA per rank, "
                    "2..16, and its shared memory per CTA; or ids past 24 bits)"
                )
    reason = _agreed(group, reason, "another rank declines the pool head")
    if reason is None:
        try:
            head = CorrectorPoolHead(
                weight[: shard.num_org_elements],
                batch_sizes=batch_sizes,
                rows_per_request=sampler.block_size,
                group=group.device_group,
                rank=group.rank_in_group,
                ranks=group.world_size,
                vocab_start=shard.org_vocab_start_index,
                pool=pool,
                slots=sampler.block_size - 1,
                unary=sampler.num_unary_slots,
            )
        except RuntimeError as error:  # e.g. no multicast memory on this group
            head, reason = None, f"the pool head's box: {error}"
        reason = _agreed(group, reason, "another rank could not build the pool head")
        if reason is None:
            sampler.pool_head = head
            # The rollout's inputs over the draft hidden, used only beside the pool head.
            attach_hidden_products(sampler, batch_sizes=batch_sizes)
    if reason is not None:
        _log_once("DFLASH corrector scores: SGLang's, %s", reason)
        return reason
    box_mb = head.select.box.numel() * 8 / 2**20
    _log_once(
        "DFLASH corrector scores: MK pool head (TP%d, shard %d, pool %d, draft batch "
        "sizes %s, box %.1f MiB)",
        group.world_size,
        shard.num_org_elements,
        pool,
        list(batch_sizes),
        box_mb,
    )
    return None


def _agreed(group, reason: Optional[str], other: str) -> Optional[str]:
    """``reason``, or ``other`` when this rank has none but another rank has one."""
    declined = torch.tensor([0 if reason is None else 1], dtype=torch.int32)
    dist.all_reduce(declined, op=dist.ReduceOp.MAX, group=group.cpu_group)
    if reason is None and declined.item():
        return other
    return reason
