# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
from types import SimpleNamespace

import msgspec
import torch
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.deepseek_v41.dspark.verify import (
    VerifyEpilogue as DsparkVerifyEpilogue,
)

BS, STRIDE, VOCAB = 3, 5, 50


class _RecordingTpSync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


def _greedy_inputs():
    torch.manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    target_predict = torch.randint(0, VOCAB, (BS, STRIDE))
    # Rows match the drafts for 0, 2 and all positions.
    target_predict[1, :2] = candidates[1, 1:3]
    target_predict[2, :-1] = candidates[2, 1:]
    logits = torch.randn(BS * STRIDE, VOCAB)
    logits.scatter_(1, target_predict.view(-1, 1), 100.0)
    prefix_lens = torch.tensor([7, 11, 13], dtype=torch.int64)
    return candidates, logits, prefix_lens


class _NoSiteTpSync(_RecordingTpSync):
    def enabled(self, site):
        return False


def _verify_out(logits):
    # A static verify graph's output always carries the target hidden states.
    return SimpleNamespace(
        next_token_logits=logits,
        hidden_states=logits.new_zeros(logits.shape[0], 4),
    )


def _verify_batch(candidates, prefix_lens):
    rows = candidates.numel()
    return SimpleNamespace(
        batch_size=BS,
        input_ids=candidates.view(-1),
        seq_lens=prefix_lens,
        req_pool_indices=torch.arange(BS, device=candidates.device),
        out_cache_loc=candidates.new_zeros(rows),
        positions=candidates.new_zeros(rows),
    )


class TestFusedStaticAcceptTail(CustomTestCase):
    """fused accept tail: the one-launch accept tail (the Triton kernel on
    CUDA) writes what the static epilogue's separate ops write."""

    def _static_accept(self, *, fused, simulated, tp_sync, device="cpu"):
        candidates, logits, prefix_lens = (t.to(device) for t in _greedy_inputs())
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device=device,
            tp_sync=tp_sync,
            simulated_num_correct_drafts=simulated,
            fused_accept_tail=fused,
        )
        epilogue._static_epilogue(
            _verify_out(logits), _verify_batch(candidates, prefix_lens)
        )
        return epilogue

    def test_fused_matches_separate_ops(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            for simulated in (None, torch.tensor([1], device=device)):
                with self.subTest(device=device, simulated=simulated is not None):
                    kw = dict(simulated=simulated, device=device)
                    fused = self._static_accept(
                        fused=True, tp_sync=_NoSiteTpSync(), **kw
                    )
                    self.assertTrue(fused._fused_accept_tail)
                    separate = self._static_accept(
                        fused=False, tp_sync=_NoSiteTpSync(), **kw
                    )
                    got = msgspec.structs.asdict(fused.read_accept(BS))
                    ref = msgspec.structs.asdict(separate.read_accept(BS))
                    for field, value in ref.items():
                        self.assertTrue(torch.equal(got[field], value), field)
