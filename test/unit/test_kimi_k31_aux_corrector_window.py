# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 draft MK aux with a corrector attached: ContextInsert's extra layer index copies each
committed row's context columns to its corrector ring slot exactly as CorrectorContext.verify_locs +
write place them (plain ring, DCP 1): committed lengths 0, 1 and the whole block, positions across
the ring, a ring shorter than the block; rows outside the window and other slots untouched. The
draft layers' FP8 inserts run beside it. Needs an SM100+ GPU."""

import unittest

import cutlass
import torch

BLOCK, LAYERS, COLS = 8, 2, 1024


def blackwell():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@unittest.skipUnless(blackwell(), "needs an SM100+ GPU")
class AuxCorrectorWindow(unittest.TestCase):
    def _check(self, ring):
        from sgl_nvidia_mega.kimi_k31.sm103.draft.aux import ROW, compile_insert
        from sgl_nvidia_mega.kimi_k31.sm103.k3.common.host import stream, to_cute

        dev = torch.device("cuda", torch.cuda.current_device())
        g = torch.Generator(device=dev).manual_seed(0)
        req_rows, bs = 5, 3
        rows = bs * BLOCK
        kv = torch.randn(rows, LAYERS * ROW + COLS, device=dev, generator=g).to(
            torch.bfloat16
        )
        norms = torch.ones(LAYERS, 512, device=dev, dtype=torch.bfloat16)
        cos_sin = torch.randn(4096, 64, device=dev, generator=g)
        pool = [
            torch.zeros(64, ROW, dtype=torch.uint8, device=dev) for _ in range(LAYERS)
        ]
        pools = torch.tensor(
            [p.data_ptr() for p in pool], dtype=torch.int64, device=dev
        )
        slots = torch.arange(rows, dtype=torch.int64, device=dev) % 64
        code = compile_insert(rows, LAYERS, cos_sin.shape[0], BLOCK, COLS, ring)
        cases = [
            ((ring - 3, 2 * ring + 1, 5), (0, 1, BLOCK), (2, 4, 1)),
            ((3 * ring - 2, 0, 7), (BLOCK, BLOCK, 1), (3, 1, 2)),
        ]
        for starts, commits, reqs in cases:
            window = torch.zeros(
                1 + req_rows * ring, COLS, dtype=torch.bfloat16, device=dev
            )
            req = torch.tensor(reqs, dtype=torch.int64, device=dev)
            positions = (
                torch.tensor(starts, dtype=torch.int64, device=dev)[:, None]
                + torch.arange(BLOCK, device=dev)
            ).reshape(-1)
            commit = torch.tensor(commits, dtype=torch.int32, device=dev)
            args = (
                to_cute(kv),
                to_cute(norms),
                to_cute(positions, 8),
                to_cute(cos_sin, 4),
            )
            args += (to_cute(slots, 8), to_cute(commit, 4), to_cute(pools, 8))
            args += (cutlass.Float32(1.0), cutlass.Float32(1e-6))
            args += (to_cute(req, 8), cutlass.Int64(window.data_ptr()))
            code(*args, stream(dev))
            torch.cuda.synchronize()
            want = torch.zeros_like(window)
            for r in range(rows):
                b, step = divmod(r, BLOCK)
                end = int(commit[b])
                if end - ring <= step < end:
                    slot = 1 + int(req[b]) * ring + int(positions[r]) % ring
                    want[slot] = kv[r, LAYERS * ROW :]
            self.assertTrue(torch.equal(window, want), f"ring {ring} starts {starts}")

    def test_ring_longer_than_block(self):
        self._check(16)

    def test_ring_shorter_than_block(self):
        self._check(4)


if __name__ == "__main__":
    unittest.main()
