# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The fused single-request view must respect a deferred EAGLE relay."""

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers import overlap_utils
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sgl_nvidia_mega.spec_step.hooks import around_resolve_spec_extras


@pytest.mark.parametrize("deferred", [False, True])
def test_single_request_relay_prefers_the_current_round(monkeypatch, deferred):
    monkeypatch.setattr(overlap_utils, "_DEBUG_ASSERT", False)
    monkeypatch.setattr(overlap_utils, "_is_cuda", False)
    monkeypatch.setattr(overlap_utils, "_is_npu", False)
    monkeypatch.setattr(
        overlap_utils, "get_spec", lambda: SimpleNamespace(speculative_eagle_topk=1)
    )
    relay = overlap_utils.FutureMap(
        torch.device("cpu"),
        SpeculativeAlgorithm.EAGLE,
        SimpleNamespace(req_to_token=torch.zeros((2, 1), dtype=torch.int32)),
    )
    relay.output_tokens_buf[1] = 11
    # Only the identity and CUDA metadata of this index enter the view path.
    indices = SimpleNamespace(shape=(1,), is_cuda=True)
    draft = SimpleNamespace(
        future_indices=indices,
        future_dsa_topk_indices_available=False,
        bonus_tokens=torch.tensor([41], dtype=torch.int32),
    )
    batch = SimpleNamespace(
        req_pool_indices=indices,
        reqs=[SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1))],
        spec_info=draft,
    )
    if deferred:
        relay.defer_relay(
            indices, overlap_utils.RelayPayload(bonus_tokens=draft.bonus_tokens), draft
        )

    around_resolve_spec_extras(
        overlap_utils.FutureMap._resolve_spec_extras, relay, batch
    )

    assert draft.bonus_tokens.item() == (41 if deferred else 11)
    assert draft.bonus_tokens.dtype == relay.output_tokens_buf.dtype
    assert not relay.takes_deferred_relay(batch)
    if not deferred:
        assert draft.bonus_tokens.data_ptr() == relay.output_tokens_buf[1:].data_ptr()
