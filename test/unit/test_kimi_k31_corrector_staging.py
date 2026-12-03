# SPDX-License-Identifier: Apache-2.0
"""The megakernel corrector sampler stages SGLang's sampling params (temperatures, greedy mask) only when the
batch's sampling tensors changed since its last staging (CPU)."""

import types
import unittest

import torch


class _Stock:
    def __init__(self):
        self.staged = []

    def stage_sampling_params(self, *, bs, sampling_info):
        self.staged.append((bs, sampling_info))


def _sampler():
    from sgl_nvidia_mega.kimi_k31.dflash.corrector import (
        MegakernelCorrectorDraftSampler,
    )

    s = object.__new__(MegakernelCorrectorDraftSampler)
    s._stock = _Stock()
    s._staged_key = None
    s._staged_refs = None
    return s


def _info(bs=2):
    return types.SimpleNamespace(
        temperatures=torch.ones(bs, 1), top_ks=torch.full((bs,), 1 << 30)
    )


class CorrectorStaging(unittest.TestCase):
    def test_the_same_batch_is_staged_once(self):
        s, info = _sampler(), _info()
        for _ in range(3):
            s.stage_sampling_params(bs=2, sampling_info=info)
        self.assertEqual(len(s._stock.staged), 1)

    def test_a_changed_batch_is_staged_again(self):
        s, info = _sampler(), _info()
        s.stage_sampling_params(bs=2, sampling_info=info)
        s.stage_sampling_params(bs=1, sampling_info=info)  # another batch size
        info.temperatures.mul_(0.5)  # an in-place update
        s.stage_sampling_params(bs=1, sampling_info=info)
        info.top_ks = torch.full((2,), 1)  # a new tensor
        s.stage_sampling_params(bs=1, sampling_info=info)
        s.stage_sampling_params(bs=1, sampling_info=_info())  # another batch's tensors
        self.assertEqual(len(s._stock.staged), 5)

    def test_without_sampling_tensors_it_always_stages(self):
        s = _sampler()
        s.stage_sampling_params(bs=1, sampling_info=None)
        s.stage_sampling_params(bs=1, sampling_info=None)
        self.assertEqual(len(s._stock.staged), 2)


if __name__ == "__main__":
    unittest.main()
