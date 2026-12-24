# SPDX-License-Identifier: Apache-2.0
"""Run provider launch checks on CPU with a fixed GPU target."""

from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def admission(target):
    from sgl_nvidia_mega.binding import BINDING

    with patch.object(BINDING, "get_device_target", return_value=target):
        yield BINDING.resolve
