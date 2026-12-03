# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 DCP sparse verify q mailbox (sm103/dsa/mailbox.py) on CPU: the setups the
mailbox refuses (every reason), and the rank agreement of ``create_box``: the box is armed
on every rank or on none, and a declined box leaves the verify on the query gather and
SGLang's all-to-all reduce. The kernels themselves are checked on GPUs in serving, where
the layer output must equal the former path's bit for bit."""

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from sgl_nvidia_mega.kimi_k31.sm103.dsa import mailbox
except ImportError as error:  # CuTe DSL or SGLang missing on this runner
    mailbox = None
    SKIP = str(error)
else:
    SKIP = ""


@unittest.skipIf(mailbox is None, f"mailbox module unavailable: {SKIP}")
class MailboxReasons(unittest.TestCase):
    def test_served_setups(self):
        self.assertEqual(mailbox.mailbox_reasons(8, 3, 8, 3, 12, 40), [])
        self.assertEqual(mailbox.mailbox_reasons(8, 0, 8, 0, 12, mailbox.CAP), [])
        self.assertEqual(mailbox.mailbox_reasons(16, 5, 16, 5, 6, 8), [])

    def test_every_reason_is_listed(self):
        reasons = mailbox.mailbox_reasons(8, 1, 16, 9, 17, mailbox.CAP + 1)
        self.assertEqual(len(reasons), 3, reasons)
        joined = "; ".join(reasons)
        self.assertIn("is not TP 16", joined)
        self.assertIn("exceed the core's 128", joined)
        self.assertIn(f"exceed the mailbox's {mailbox.CAP}", joined)

    def test_rank_mismatch_alone(self):
        self.assertEqual(len(mailbox.mailbox_reasons(8, 1, 8, 2, 12, 8)), 1)


@unittest.skipIf(mailbox is None, f"mailbox module unavailable: {SKIP}")
class CreateBox(unittest.TestCase):
    def group(self, rank=0):
        return types.SimpleNamespace(
            world_size=8,
            rank_in_group=rank,
            device=torch.device("cpu"),
            device_group="device-group",
            cpu_group="cpu-group",
        )

    def run_create(self, *, multicast=1, peers_ok=True, tp=(8, 0), rank=0):
        built, armed = [], []

        class Box:
            def __init__(self, group, device, size, r, heads):
                built.append((group, size, r, heads))
                self.q_mc = multicast
                self.q = torch.empty(2, 64, 128, 576, dtype=torch.uint8)
                self.partial = torch.empty(2, 8, 64, 12, 512)

            def arm(self):
                armed.append(True)

        def all_reduce(tensor, op=None, group=None):
            self.assertEqual(group, "cpu-group")
            if not peers_ok:
                tensor.zero_()

        with (
            patch.object(mailbox, "DcpQueryBox", Box),
            patch.object(torch.distributed, "all_reduce", all_reduce),
            self.assertLogs(mailbox.logger, "INFO") as logs,
        ):
            box = mailbox.create_box(self.group(rank), 12, 40, *tp)
            mailbox.logger.info("end")
        return box, built, armed, logs.output

    def test_served(self):
        box, built, armed, logs = self.run_create()
        self.assertIsNotNone(box)
        self.assertEqual(built, [("device-group", 8, 0, 12)])
        self.assertEqual(armed, [True])
        self.assertTrue(any("DCP q mailbox on" in m for m in logs))

    def test_no_multicast_declines_without_arming(self):
        box, built, armed, logs = self.run_create(multicast=0)
        self.assertIsNone(box)
        self.assertEqual(armed, [])
        self.assertTrue(any("no NVLink multicast" in m for m in logs))

    def test_a_declining_peer_declines_every_rank(self):
        box, _, armed, logs = self.run_create(peers_ok=False)
        self.assertIsNone(box)
        self.assertEqual(armed, [])
        self.assertTrue(any("another DCP rank cannot run it" in m for m in logs))

    def test_refused_setup_builds_nothing(self):
        box, built, armed, logs = self.run_create(tp=(16, 0))
        self.assertIsNone(box)
        self.assertEqual(built, [])
        self.assertTrue(any("is not TP 16" in m for m in logs))

    def test_only_rank_zero_logs(self):
        _, _, _, logs = self.run_create(multicast=0, rank=3)
        self.assertEqual(logs, ["INFO:%s:end" % mailbox.logger.name])


if __name__ == "__main__":
    unittest.main()
