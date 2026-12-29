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
