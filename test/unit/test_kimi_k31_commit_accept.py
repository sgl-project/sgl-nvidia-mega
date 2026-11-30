# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 DFlash committed block in one launch (``commit_accept``) against SGLang's ``_commit_accept``:
bitwise equal out_tokens and commit_lens (and new_seq_lens = prefix + commit_lens, the runtime's _commit) for every accept length 0..block-1, batch sizes 1..16, contiguous and
row-strided candidates. Needs a CUDA (SM100+) GPU."""

import unittest

import torch


def blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@unittest.skipUnless(blackwell(), "needs an SM100+ GPU")
class CommitAccept(unittest.TestCase):
    def test_bitwise_vs_sglang(self):
        from sglang.srt.speculative.dflash_worker_v2 import _commit_accept

        from sgl_nvidia_mega.kimi_k31.sm103.draft.commit_accept import commit_accept

        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(0)
        for block in (8, 5):
            for bs in (1, 2, 3, 8, 16):
                wide = torch.randint(
                    0,
                    163840,
                    (bs, block + 3),
                    device=dev,
                    generator=g,
                    dtype=torch.int64,
                )
                for candidates in (
                    wide[:, :block].contiguous(),
                    wide[:, :block],
                ):  # contiguous and row-strided
                    accept_len = torch.randint(
                        0, block, (bs,), device=dev, generator=g, dtype=torch.int32
                    )
                    bonus = torch.randint(
                        0, 163840, (bs,), device=dev, generator=g, dtype=torch.int64
                    )
                    prefix = torch.randint(
                        0, 1 << 20, (bs,), device=dev, generator=g, dtype=torch.int64
                    )
                    ref_tokens, ref_lens = _commit_accept(candidates, accept_len, bonus)
                    out_tokens, commit_lens, new_lens = commit_accept(
                        candidates, accept_len, bonus, prefix
                    )
                    torch.cuda.synchronize()
                    msg = f"block {block} bs {bs} stride {candidates.stride()}"
                    self.assertTrue(torch.equal(ref_tokens, out_tokens), msg)
                    self.assertEqual(ref_lens.dtype, commit_lens.dtype, msg)
                    self.assertTrue(torch.equal(ref_lens, commit_lens), msg)
                    self.assertTrue(
                        torch.equal(prefix + ref_lens.to(torch.int64), new_lens), msg
                    )


if __name__ == "__main__":
    unittest.main()
