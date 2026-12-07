# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Pure-BF16 low-M LM head (sm103/lm_head_bf16.py) on SM100-family GPUs (GB300).

- Fused RMSNorm + BF16 LM head (``rmsnorm_matmul``) and standalone BF16 LM head
  (``matmul``) across 1-8 rows on TP8 (N=16160, tail-split 554 CTAs), TP4 (N=32320,
  tail-split 1108 CTAs), and small (N=256) shards match FP32 torch reference well
  inside ``LM_HEAD_LOGITS_REL``.
- Repeated CUDA graph replays (32 back-to-back launches) are bitwise deterministic,
  verifying self-resetting tail-split counters and PDL ordering.
- Strided inputs and caller-provided output buffers work identically.

Run with ``python -m pytest test/kernels/test_deepseek_v41_lm_head_bf16.py -s``.
"""

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41.sampler import LM_HEAD_LOGITS_REL
from sgl_nvidia_mega.deepseek_v41.sm103 import lm_head_bf16 as lh

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="needs an SM100-family GPU",
)

K = 5120
SHARDS = (16160, 32320, 256)


def _weight(n, k=K, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(n, k, generator=g, device="cuda") * 0.02).to(torch.bfloat16)


def _norm_weight(k=K, seed=2):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(k, generator=g, device="cuda") * 0.1 + 1.0).to(torch.bfloat16)


def _rows(rows, k=K, seed=1):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(rows, k, generator=g, device="cuda").to(torch.bfloat16)


@pytest.fixture(scope="module", params=SHARDS, ids=lambda n: f"n{n}")
def shard(request):
    return _weight(request.param), _norm_weight()


@pytest.mark.parametrize("rows", range(1, lh.MAX_ROWS + 1))
def test_rmsnorm_matmul_matches_fp32_reference(shard, rows):
    w, nw = shard
    x = _rows(rows)
    eps = 1e-6
    ours = lh.rmsnorm_matmul(x, nw, w, eps=eps)
    rstd = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    ref = (x.float() * rstd * nw.float()) @ w.float().t()
    rel = ((ours.float() - ref).norm() / ref.norm()).item()
    assert rel < LM_HEAD_LOGITS_REL, f"n={w.shape[0]} rows={rows} rel={rel:.6f}"
    torch.testing.assert_close(ours.float(), ref, rtol=LM_HEAD_LOGITS_REL, atol=3e-2)


@pytest.mark.parametrize("rows", (1, 5, 8))
def test_standalone_matmul_matches_fp32_reference(shard, rows):
    w, _ = shard
    x = _rows(rows)
    ours = lh.matmul(x, w)
    ref = x.float() @ w.float().t()
    rel = ((ours.float() - ref).norm() / ref.norm()).item()
    assert rel < LM_HEAD_LOGITS_REL, f"n={w.shape[0]} rows={rows} rel={rel:.6f}"
    torch.testing.assert_close(ours.float(), ref, rtol=LM_HEAD_LOGITS_REL, atol=2e-2)


def test_cuda_graph_repeated_replay_is_bitwise_deterministic():
    """Verify tail-split counter reset and PDL safety over 32 back-to-back graph replays."""
    n = 16160
    w = _weight(n)
    nw = _norm_weight()
    x = _rows(5)
    lh.precompile(n, K, x.device, fuse_norm=True)
    ref_out = lh.rmsnorm_matmul(x, nw, w, eps=1e-6).clone()

    out = torch.empty((5, n), dtype=torch.bfloat16, device=x.device)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(32):
            lh.rmsnorm_matmul(x, nw, w, eps=1e-6, out=out)
    for _ in range(4):
        out.zero_()
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, ref_out)


def test_strided_input_and_caller_out():
    n = 16160
    w = _weight(n)
    nw = _norm_weight()
    x_big = _rows(10)
    x_strided = x_big[::2]  # 5 non-contiguous rows
    assert not x_strided.is_contiguous()
    out = torch.empty((5, n), dtype=torch.bfloat16, device=w.device)
    res = lh.rmsnorm_matmul(x_strided, nw, w, eps=1e-6, out=out)
    assert res.data_ptr() == out.data_ptr()
    assert torch.equal(res, lh.rmsnorm_matmul(x_strided.contiguous(), nw, w, eps=1e-6))
