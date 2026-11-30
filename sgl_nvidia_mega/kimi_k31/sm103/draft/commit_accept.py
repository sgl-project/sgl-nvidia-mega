# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The committed block of a DFlash round in one launch: SGLang's ``_commit_accept`` (dflash_worker_v2.py)
is five dependent device ops on a tiny tensor (the left-shift copy, the last column's fill, two casts, the bonus
scatter, the +1), each a few microseconds of launch gap on a stream the device runs ahead of the host. Same values:

    out_tokens[b, t] = bonus[b]              if t == accept_len[b]
                     = candidates[b, t + 1]   elif t < block - 1
                     = 0                      otherwise
    commit_lens[b]   = accept_len[b] + 1
    new_seq_lens[b]  = prefix_lens[b] + commit_lens[b]     (the runtime's _commit, two more ops)

One CTA per request, one thread per block column; PDL after the accept that wrote ``accept_len`` / ``bonus``."""

import logging
from functools import cache

import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import make_fake_stream

from ..k3.common.host import dynamic_view, fake, stream
from ..k3.common.primitives import launch

logger = logging.getLogger(__name__)
_LOGGED = []


class CommitAccept:
    def __init__(self, block):
        self.block = block

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, (args[0].shape[0], 1, 1), 32)

    @cute.kernel
    def kernel(self, args):
        (
            candidates,
            accept_len,
            bonus,
            out_tokens,
            commit_lens,
            prefix_lens,
            new_seq_lens,
        ) = args[0:7]
        t, _, _ = cute.arch.thread_idx()
        b, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_wait()
        if t < self.block:
            n = accept_len[b]
            value = Int64(0)
            if t == n:
                value = Int64(bonus[b])
            else:
                if t < self.block - 1:
                    value = Int64(candidates[b, t + 1])
            out_tokens[b, t] = value
            if t == 0:
                commit_lens[b] = Int32(n) + 1
                new_seq_lens[b] = Int64(prefix_lens[b]) + Int64(n) + 1
        cute.arch.griddepcontrol_launch_dependents()


@cache
def compile_commit_accept(block, device_index):
    rows = cute.sym_int()
    block_args = (
        fake((rows, block), (block, 1), torch.int64, 8),  # candidates, packed rows
        fake((rows,), (1,), torch.int32, 4),  # accept_len
        fake((rows,), (1,), torch.int64, 8),  # bonus
        fake((rows, block), (block, 1), torch.int64, 8),  # out_tokens
        fake((rows,), (1,), torch.int32, 4),  # commit_lens
        fake((rows,), (1,), torch.int64, 8),  # prefix_lens
        fake((rows,), (1,), torch.int64, 8),  # new_seq_lens
    )
    with torch.accelerator.device_index(device_index):
        return cute.compile(CommitAccept(block), *block_args, make_fake_stream())


def commit_accept(candidates, accept_len, bonus, prefix_lens):
    """(out_tokens int64 [B, block], commit_lens int32 [B]) as ``_commit_accept``, and new_seq_lens int64 [B] =
    ``prefix_lens`` + commit_lens; ``accept_len`` int32 [B] and ``bonus`` int64 [B] as the megakernel sampled accept
    writes them, ``candidates`` int64 [B, block], ``prefix_lens`` int64 [B]."""
    rows, block = candidates.shape
    # The kernel reads packed rows (the runtime's draft tokens are a prefix of a packed [cap, block] buffer); other
    # strides are packed here first (a row-strided candidate view failed the bitwise test with a dynamic stride).
    candidates = candidates.contiguous()
    out_tokens = torch.empty((rows, block), dtype=torch.int64, device=candidates.device)
    commit_lens = torch.empty((rows,), dtype=torch.int32, device=candidates.device)
    new_seq_lens = torch.empty((rows,), dtype=torch.int64, device=candidates.device)
    index = candidates.device.index if candidates.device.index is not None else 0
    code = compile_commit_accept(int(block), index)
    if not _LOGGED:  # engagement, once per process
        _LOGGED.append(True)
        logger.info(
            "NVIDIA megakernel: DFlash committed block in one launch (CommitAccept, block %d)",
            block,
        )
    code(
        dynamic_view(candidates, 8),
        dynamic_view(accept_len, 4),
        dynamic_view(bonus, 8),
        dynamic_view(out_tokens, 8),
        dynamic_view(commit_lens, 4),
        dynamic_view(prefix_lens, 8),
        dynamic_view(new_seq_lens, 8),
        stream(candidates.device),
    )
    return out_tokens, commit_lens, new_seq_lens
