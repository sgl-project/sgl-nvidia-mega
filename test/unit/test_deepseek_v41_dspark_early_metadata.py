# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""early verify metadata: verify inputs and their metadata glue
graph staged on a side stream beside the draft graph (waiting only for the head), and
the runner gating that keeps every other configuration and variant on the main path."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.environ import envs
from sglang.srt.layers.attention.graph_variants import (
    DSV41_CANDIDATE_UNFILTERED,
)
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    GraphSlot,
)

from sgl_nvidia_mega.deepseek_v41.dspark.early_verify_metadata import (
    STAGED_SLOTS,
    EarlyVerifyMetadata,
    VerifyInputSources,
)

KEY = (2, "TARGET_VERIFY", "TARGET_VERIFY", DSV41_CANDIDATE_UNFILTERED)
HEAD = object()  # the head's event the side stream waits for


@pytest.mark.parametrize("priority", [0, -1])
def test_early_metadata_stream_uses_configured_priority(monkeypatch, priority):
    device = torch.device("cuda")
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "Stream", stream)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    with envs.SGLANG_PLB_STREAM_PRIORITY.override(priority):
        early = EarlyVerifyMetadata(device=device, log_every=1)
    stream.assert_called_once_with(device=device, priority=priority)
    assert early._stream is stream.return_value


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_early_metadata_stream_carries_priority():
    with envs.SGLANG_PLB_STREAM_PRIORITY.override(-1):
        early = EarlyVerifyMetadata(device=torch.device("cuda"), log_every=1)
    assert early._stream.priority == -1


def _registry(device) -> CudaGraphBufferRegistry:
    registry = CudaGraphBufferRegistry(
        device=torch.device(device), max_bs=4, max_num_tokens=12
    )
    for name in sorted(STAGED_SLOTS):
        tokens = name in ("positions", "out_cache_loc")
        registry.register_slot(
            GraphSlot(
                name,
                (lambda bs, mt: (mt,)) if tokens else (lambda bs, mt: (bs,)),
                torch.int64,
                axis="tokens" if tokens else "bs",
            )
        )
    return registry


def _sources(step: int, device="cpu") -> dict:
    return {
        "positions": torch.arange(6, device=device) + step,
        "out_cache_loc": torch.arange(6, device=device) + 100 + step,
        "req_pool_indices": torch.tensor([3, 1], device=device),
        "seq_lens": torch.tensor([10, 11], device=device) + step,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_side_stream_work_is_visible_after_take():
    """Real streams: what the side stream wrote is what the main stream reads after
    ``take``, step after step, while the main stream is busy past the head event; a
    batch whose tensors are not the staged ones (even with equal values) or another
    key is refused, so the replay refills."""
    device = torch.device("cuda")
    registry = _registry(device)
    out = torch.zeros(2, dtype=torch.int64, device=device)
    seq_lens_buf = registry.get_slot("seq_lens").buffer

    class Glue:
        def replay(self, key):
            torch.mul(seq_lens_buf[:2], 2, out=out)

    early = EarlyVerifyMetadata(device=device, log_every=1000)
    busy = torch.randn(2048, 2048, device=device)
    head = torch.cuda.Event()
    for step in range(5):
        sources = _sources(step, device=device)
        head.record()
        for _ in range(4):
            busy = busy @ busy.T / 2048  # the "draft", after the head
        early.stage(
            glue=Glue(),
            key=KEY,
            registry=registry,
            sources=VerifyInputSources(**sources),
            after=head,
        )
        other = dict(sources, positions=sources["positions"].clone())
        if step == 1:
            assert not early.take(key=KEY, forward_batch=SimpleNamespace(**other))
            continue
        if step == 2:
            key = (4, *KEY[1:])
            assert not early.take(key=key, forward_batch=SimpleNamespace(**sources))
            continue
        assert early.take(key=KEY, forward_batch=SimpleNamespace(**sources))
        assert (out + 0).tolist() == [2 * (10 + step), 2 * (11 + step)]
        positions = registry.get_slot("positions").buffer[:6]
        assert positions.tolist() == list(range(step, step + 6))


# The DSv4 backend side: the captured early metadata is written in place.


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
