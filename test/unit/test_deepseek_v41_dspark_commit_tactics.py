# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import pytest

from sgl_nvidia_mega.deepseek_v41.sm103 import mxfp8_ll


@pytest.mark.parametrize(
    "n,k,pin", [(5120, 15360, (128, 12, 1, 2)), (1536, 5120, (128, 12, 1, 4))]
)
def test_dspark_commit_tactic(monkeypatch, n, k, pin):
    default = (128, 4, 1, 1)
    offered = [default, pin]
    monkeypatch.setattr(mxfp8_ll, "offered_tactics", lambda *_: offered)
    select = mxfp8_ll.select_tactic.__wrapped__
    for rows in range(1, 9):
        bucket = mxfp8_ll.row_bucket(rows)
        assert select(103, n, k, bucket) == (pin if rows > 4 else default)
    assert select(103, n, k, 16) == default
    assert select(100, n, k, 8) == default
    offered.remove(pin)
    assert select(103, n, k, 8) == default
