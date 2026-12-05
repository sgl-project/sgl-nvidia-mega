# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""A draft metadata fork with a single join owned by its captured graph."""

from typing import Callable

import torch


class MetadataPrepFork:
    def __init__(self, *, device):
        self.stream = torch.cuda.Stream(device=device)
        self.done = torch.cuda.Event()
        self._pending_join = None

    def fork(self, prep: Callable[[], None]) -> None:
        assert self._pending_join is None, (
            "previous forked metadata prep was never joined"
        )
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            prep()
            self.done.record()
        self._pending_join = self.done

    def join(self) -> bool:
        if self._pending_join is None:
            return False
        torch.cuda.current_stream().wait_event(self._pending_join)
        self._pending_join = None
        return True


SGLANG_MOVED = {
    "srt/model_executor/runner_utils/forked_metadata_prep.py:fork_in_graph_metadata_prep": "46c37c3d77a8ed5a",
    "srt/model_executor/runner_utils/forked_metadata_prep.py:join_in_graph_metadata_prep": "1336040849cff47d",
}


SGLANG_MOVED_TO = {
    "srt/model_executor/runner_utils/forked_metadata_prep.py:fork_in_graph_metadata_prep": "MetadataPrepFork.fork",
    "srt/model_executor/runner_utils/forked_metadata_prep.py:join_in_graph_metadata_prep": "MetadataPrepFork.join",
}
