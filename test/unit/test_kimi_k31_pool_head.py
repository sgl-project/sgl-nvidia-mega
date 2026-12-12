# SPDX-License-Identifier: Apache-2.0
"""The corrector's pool head kernel (``kimi_k31/sm103/draft/pool_head.cuh``) on 2-8
SM100-family GPUs with NVLink multicast, against the per-shard reference
``kimi_k31/draft/pool_reference.pool_from_shards`` (an independent torch implementation of
the same pool: value desc, id asc, ascending ids) and the unary argmax of the full logits:

- every rank's ``PoolSelect`` result equals the reference in ids, order and every corrected
  slot's score, and its unary picks equal ``argmax`` (first index) of the full logits, for:
  a TP16 rank's shard (10240 columns, pool 2048, 7 corrected slots), boundary ties (values
  on a 0.5 grid), 2 unary slots at batch 3 with the batch changing between calls, a pool
  wider than a shard (empty records), one corrected slot;
- more than 255 calls on one box (the 8-bit tags wrap, the parities alternate);
- ``pool_head_fits`` declines what does not launch: the served vocabulary (163840) at 2 or
  4 ranks, whose shared memory per CTA exceeds the opt-in limit, and admits the served
  shard at the test's rank count when it fits;
- the whole head (``CorrectorPoolHead``: the shard GEMM over the draft hidden rows, anchor
  row first, then the select) at batch 1 and 2 equals the reference on the GEMM's own logits
  (all-gathered), and an unprepared batch returns None;
- ``attach_pool_head`` on a sampler stand-in: declines a shape that does not launch, a pool
  of 0 and a padded vocabulary with the cause (and leaves SGLang's scores), and attaches the
  head on a shape that launches, every rank alike.

Run with ``python test/unit/test_kimi_k31_pool_head.py --num-gpu 2`` (or 4 / 8).
"""

import os

import pytest
import torch
import torch.distributed as dist
from sglang.test.kernels.utils import multigpu_pytest_main

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="Requires SM100/SM103 (clusters, NVLink multicast)",
)

ROWS_PER_REQUEST, FIRST_ROW = 8, 1


@pytest.fixture(scope="module")
def world():
    if "LOCAL_RANK" not in os.environ:
        pytest.skip(
            "runs on every rank of a torchrun job (python <this file> --num-gpu N)"
        )
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    return dist.get_rank(), dist.get_world_size(), dist.group.WORLD


@pytest.fixture(scope="module")
def cpu_group(world):
    return dist.new_group(backend="gloo")


def _full_logits(rows, vocab, *, seed, ties):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(rows, vocab, device="cuda", generator=g) * 4
    if ties:
        x = (x * 2).round() / 2
    return x.to(torch.bfloat16)


def _reference(logits, b, slots, unary, pool, ranks, width):
    from sgl_nvidia_mega.kimi_k31.draft.pool_reference import pool_from_shards

    first = b * ROWS_PER_REQUEST + FIRST_ROW
    rows = logits[first : first + slots]
    shards = [
        rows[None, unary:, r * width : (r + 1) * width].cpu() for r in range(ranks)
    ]
    ids, scores = pool_from_shards(shards, pool)
    return rows[:unary].float().argmax(dim=-1).cpu(), scores[0], ids[0]


def _select(world, *, width, pool, slots, unary, requests):
    from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_head import PoolSelect

    rank, ranks, group = world
    try:
        return PoolSelect(
            group=group,
            rank=rank,
            ranks=ranks,
            width=width,
            vocab_start=rank * width,
            pool=pool,
            slots=slots,
            unary=unary,
            max_requests=requests,
            device=torch.device("cuda"),
            rows_per_request=ROWS_PER_REQUEST,
            first_row=FIRST_ROW,
        )
    except RuntimeError as error:  # every rank alike: no multicast memory on this group
        pytest.skip(f"no multicast box: {error}")


# (width, pool, slots, unary, requests, ties)
CASES = {
    "tp16_shard": (10240, 2048, 7, 0, 1, False),
    "ties": (10240, 2048, 7, 0, 1, True),
    "unary_batch": (4096, 1024, 7, 2, 3, True),
    "pool_wider_than_shard": (1000, 1500, 4, 1, 2, False),
    "one_corrected_slot": (640, 100, 1, 0, 2, True),
}


@pytest.mark.parametrize("name", list(CASES))
def test_pool_matches_the_reference(world, name):
    rank, ranks, group = world
    width, pool, slots, unary, requests, ties = CASES[name]
    if pool > width * ranks:
        pytest.skip(f"pool {pool} needs more than {ranks} shards of {width}")
    sel = _select(
        world, width=width, pool=pool, slots=slots, unary=unary, requests=requests
    )
    vocab = width * ranks
    bad = []
    for call in range(3):
        bs = (
            requests - call % 2 if requests > 1 else 1
        )  # the batch changes between calls
        logits = _full_logits(
            requests * ROWS_PER_REQUEST, vocab, seed=97 * call + width, ties=ties
        )
        shard = logits[
            :, rank * width : (rank + 1) * width
        ]  # strided rows, as the GEMM output view
        picks, scores, ids = sel.run(shard, bs)
        torch.cuda.synchronize()
        for b in range(bs):
            # The pool's ids are distinct and ascending: the megakernel sampled accept (draft/sampled.py PoolAccept)
            # relies on distinct ids (one writer per id, one q per id).
            if not bool((ids[b, 1:] > ids[b, :-1]).all()):
                bad.append((call, b, "ids not strictly ascending"))
            ref_picks, ref_scores, ref_ids = _reference(
                logits, b, slots, unary, pool, ranks, width
            )
            if not (
                torch.equal(ids[b].cpu(), ref_ids)
                and torch.equal(scores[b].cpu(), ref_scores)
                and torch.equal(picks[b].cpu(), ref_picks)
            ):
                bad.append((call, b))
    count = torch.tensor([len(bad)], device="cuda")
    dist.all_reduce(count, group=group)
    assert count.item() == 0, f"rank {rank}: mismatching (call, request) {bad}"


def test_tags_wrap(world):
    rank, ranks, group = world
    width, pool, slots, unary = 256, 64, 3, 1
    sel = _select(world, width=width, pool=pool, slots=slots, unary=unary, requests=1)
    vocab = width * ranks
    bad = 0
    for call in range(300):  # past 255 calls: every tag value again, both parities
        logits = _full_logits(
            ROWS_PER_REQUEST, vocab, seed=5000 + call, ties=call % 3 == 0
        )
        picks, scores, ids = sel.run(logits[:, rank * width : (rank + 1) * width], 1)
        if call % 50 == 0 or call >= 254:
            torch.cuda.synchronize()
            ref_picks, ref_scores, ref_ids = _reference(
                logits, 0, slots, unary, pool, ranks, width
            )
            bad += not (
                torch.equal(ids[0].cpu(), ref_ids)
                and torch.equal(scores[0].cpu(), ref_scores)
                and torch.equal(picks[0].cpu(), ref_picks)
            )
    count = torch.tensor([bad], device="cuda")
    dist.all_reduce(count, group=group)
    assert count.item() == 0
    assert int(sel.counters[0]) == 300


def test_fits_declines_what_does_not_launch(world):
    from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_head import pool_head_fits

    _, ranks, _ = world
    # The served vocabulary at 2 and 4 ranks: one CTA stages its columns of the 8 slot rows and
    # one rank's 2048 records, past the opt-in shared memory per CTA.
    for tp in (2, 4):
        assert not pool_head_fits(
            width=163840 // tp, vocab_start=0, ranks=tp, pool=2048, slots=7, unary=0
        )
    # More ranks than one CTA each in a cluster, a pool past the records, ids past 24 bits.
    assert not pool_head_fits(
        width=10240, vocab_start=0, ranks=17, pool=2048, slots=7, unary=0
    )
    assert not pool_head_fits(
        width=100, vocab_start=0, ranks=2, pool=201, slots=7, unary=0
    )
    assert not pool_head_fits(
        width=10240, vocab_start=(1 << 24) - 100, ranks=2, pool=64, slots=7, unary=0
    )
    # The TP16 shard fits at 16 ranks (the served launch).
    assert pool_head_fits(
        width=10240, vocab_start=0, ranks=16, pool=2048, slots=7, unary=0
    )
    assert pool_head_fits(
        width=10240, vocab_start=0, ranks=ranks, pool=2048, slots=7, unary=0
    )


def test_whole_head_matches_the_reference(world):
    from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_head import CorrectorPoolHead

    rank, ranks, group = world
    hidden_size, width, pool, slots = 1024, 4096, 1024, 7
    g = torch.Generator(device="cuda").manual_seed(17)
    weight = (
        torch.randn(width * ranks, hidden_size, device="cuda", generator=g)
        / hidden_size**0.5
    ).to(torch.bfloat16)
    head = CorrectorPoolHead(
        weight[rank * width : (rank + 1) * width].contiguous(),
        batch_sizes=(1, 2),
        group=group,
        rank=rank,
        ranks=ranks,
        vocab_start=rank * width,
        pool=pool,
        slots=slots,
        unary=0,
    )
    bad = 0
    for bs in (1, 2, 1):
        hidden = torch.randn(
            bs * ROWS_PER_REQUEST, hidden_size, device="cuda", generator=g
        ).to(torch.bfloat16)
        picks, scores, ids = head.run(hidden)
        own = [
            torch.empty_like(head.logits[: bs * ROWS_PER_REQUEST]) for _ in range(ranks)
        ]
        dist.all_gather(
            own, head.logits[: bs * ROWS_PER_REQUEST].contiguous(), group=group
        )
        logits = torch.cat(own, dim=1)
        for b in range(bs):
            _, ref_scores, ref_ids = _reference(logits, b, slots, 0, pool, ranks, width)
            bad += not (
                torch.equal(ids[b].cpu(), ref_ids)
                and torch.equal(scores[b].cpu(), ref_scores)
            )
        # The GEMM's logits against F.linear's: last-bit rounding only.
        full = torch.nn.functional.linear(hidden, weight)
        assert (full.float() - logits.float()).abs().max().item() <= 0.0625
    count = torch.tensor([bad], device="cuda")
    dist.all_reduce(count, group=group)
    assert count.item() == 0
    assert (
        head.run(
            torch.zeros(
                3 * ROWS_PER_REQUEST, hidden_size, dtype=torch.bfloat16, device="cuda"
            )
        )
        is None
    )


def _sampler(
    world, cpu_group, *, vocab, width, pool, hidden_size=1024, unary=0, padded=False
):
    """A stand-in for SGLang's CorrectorDraftSampler with the attributes attach_pool_head reads."""
    import types

    rank, ranks, group = world
    weight = torch.empty(
        width, hidden_size, dtype=torch.bfloat16, device="cuda"
    ).normal_()
    shard = types.SimpleNamespace(
        org_vocab_start_index=rank * width, num_org_elements=width
    )
    return types.SimpleNamespace(
        lm_head=types.SimpleNamespace(weight=weight, shard_indices=shard),
        tp_group=types.SimpleNamespace(
            world_size=ranks,
            rank_in_group=rank,
            device_group=group,
            cpu_group=cpu_group,
        ),
        block_size=ROWS_PER_REQUEST,
        num_unary_slots=unary,
        candidate_pool_size=pool,
        vocab_size=vocab - (1 if padded else 0),
        pool_head=None,
    )


def test_attach_declines_with_the_cause_and_attaches_what_launches(world, cpu_group):
    from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_head import attach_pool_head

    _, ranks, _ = world
    # A shard whose shared memory per CTA does not fit at any rank count: 40000 columns per CTA of the 8 slot rows
    # (640 KB) past the opt-in limit.
    wide = 40000 * ranks
    sampler = _sampler(
        world, cpu_group, vocab=wide * ranks, width=wide, pool=2048, hidden_size=64
    )
    reason = attach_pool_head(sampler, batch_sizes=(1,))
    assert (
        reason is not None and "does not launch" in reason and sampler.pool_head is None
    )
    # Pool 0: no pooled slot.
    sampler = _sampler(world, cpu_group, vocab=4096 * ranks, width=4096, pool=0)
    assert (
        "no pooled slot" in attach_pool_head(sampler, batch_sizes=(1,))
        and sampler.pool_head is None
    )
    # The last rank's shard past the vocabulary (padded ids): it declines with the cause, the others because it did.
    rank = world[0]
    sampler = _sampler(
        world, cpu_group, vocab=4096 * ranks, width=4096, pool=1024, padded=True
    )
    reason = attach_pool_head(sampler, batch_sizes=(1,))
    expected = "past the vocabulary" if rank == ranks - 1 else "another rank declines"
    assert expected in reason and sampler.pool_head is None
    # A shape that launches: attached, and it serves the prepared batch.
    sampler = _sampler(world, cpu_group, vocab=4096 * ranks, width=4096, pool=1024)
    assert (
        attach_pool_head(sampler, batch_sizes=(1, 2)) is None
        and sampler.pool_head is not None
    )
    out = sampler.pool_head(
        torch.zeros(2 * ROWS_PER_REQUEST, 1024, dtype=torch.bfloat16, device="cuda")
    )
    assert out is not None and out[2].shape == (2, 1024)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4, 8))
