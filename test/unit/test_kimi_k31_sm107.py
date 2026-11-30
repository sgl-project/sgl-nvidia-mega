# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 on Rubin (SM107): the architecture directory the selector picks, the TP
sizes it serves, and the values Rubin's own kernels (``kimi_k31/sm107``) carry."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import torch

from sgl_nvidia_mega.kimi_k31 import targets
from sgl_nvidia_mega.kimi_k31.sm103.k3.common.policy import batch_table

K31 = Path(targets.__file__).parent
PACKAGE = "sgl_nvidia_mega.kimi_k31"


def _defined(node):
    """The names a top-level statement defines: a def, a class or an assignment."""
    names = getattr(node, "targets", [getattr(node, "target", None)])
    names = {n.id for t in names if t for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names | {getattr(node, "name", None)}


def _load(path, names, **scope):
    """Run the named top-level definitions of ``path`` without its GPU imports."""
    body = ast.parse((K31 / path).read_text()).body
    body = [n for n in body if _defined(n) & set(names)]
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), scope)
    return scope


class Targets(unittest.TestCase):
    def test_the_directory_by_architecture(self):
        cases = (((10, 7), "sm107"), ((10, 3), "sm103"), ((10, 0), "sm103"))
        for sm, directory in cases:
            target = targets.select(sm)
            self.assertEqual(target.package, f"{PACKAGE}.{directory}")
            self.assertTrue((K31 / directory / "k3/moe/experts_runtime.py").is_file())
        for sm in ((9, 0), (12, 0), (10, 1)):
            self.assertIsNone(targets.select(sm))

    def test_rubin_serves_tp8_only(self):
        # The spec turns these into startup refusals, before the weights load.
        (reason,) = targets.tp_reasons((10, 7), 16)
        self.assertIn("serves TP [8], not TP16", reason)
        self.assertEqual(targets.tp_reasons((10, 7), 8), [])
        for tp in (8, 16):
            self.assertEqual(targets.tp_reasons((10, 3), tp), [])
            self.assertEqual(targets.tp_reasons((10, 0), tp), [])
        self.assertEqual(
            targets.tp_reasons((9, 0), 16), []
        )  # no target: not a TP matter

    def test_rubin_serves_verify_at_five_draft_tokens_only(self):
        # The spec turns these into startup refusals, before the weights load.
        for q in (8, 16):
            (reason,) = targets.verify_reasons((10, 7), q)
            self.assertIn(f"serves TARGET_VERIFY at Q5, not Q{q}", reason)
        self.assertEqual(targets.verify_reasons((10, 7), 5), [])
        for q in (5, 8, 16):
            self.assertEqual(targets.verify_reasons((10, 3), q), [])
            self.assertEqual(targets.verify_reasons((10, 0), q), [])
        self.assertEqual(targets.verify_reasons((9, 0), 8), [])  # no target

    @unittest.skipIf(torch.cuda.is_available(), "the process has a GPU")
    def test_without_a_gpu_the_modules_are_gb300s(self):
        self.assertIs(targets.current(), targets.GB300)


class RubinKernels(unittest.TestCase):
    """What ``sm107/`` changes against ``sm103/``."""

    def _schedule(self, directory, capability=(10, 7)):
        scope = _load(
            f"{directory}/k3/kda/verify.py",
            {"TP8_VERIFY", "SM103_TP8_HEADS", "SM103_TP8_VERIFY"} | {"verify_schedule"},
            torch=type("T", (), {"cuda": type("C", (), {})})(),
        )
        scope["torch"].cuda.get_device_capability = lambda device: capability
        return scope["verify_schedule"]

    def test_kda_verify_schedules(self):
        rubin, default = self._schedule("sm107"), (0, 8, 2, 8)
        # the default faults on SM107 at 5 rows a request from 4 requests
        want = {b: (0, 8, 2, 4) for b in (4, 5, 6, 7)} | {8: (0, 8, 3, 4)}
        for requests in range(1, 9):
            got = rubin(requests, 5, None)
            self.assertEqual(got, want.get(requests, default), requests)
            self.assertEqual(rubin(requests, 8, None), default)  # Q8: no table
        # GB300 keeps its own table, GB200 the default
        self.assertEqual(self._schedule("sm103", (10, 3))(3, 5, None, 12), (0, 8, 2, 4))
        self.assertEqual(self._schedule("sm103", (10, 0))(3, 5, None, 12), default)

    def _down_sms(self, directory, verify):
        """SMs of the shared expert's down rows by batch at 9-64 rows, at TP8."""
        front = _load(f"{directory}/k3/moe/front.py", {"FUSED", "SPLIT", "SPLITS"})
        splits = front["SPLITS"]
        splits = splits[8] if directory == "sm103" else splits  # GB300's are by TP
        table = batch_table(front["SPLIT"] + "," + splits[verify])
        return {b: table.get(b, 0) for b in range(9, 65)}

    def test_verify_down_rows_take_more_sms(self):
        want = {b: 12 for b in range(9, 13)}
        want |= {b: 6 for b in range(13, 17)} | {b: 4 for b in range(17, 25)}
        want |= {b: 8 for b in range(25, 65)}
        self.assertEqual(self._down_sms("sm107", True), want)
        # q = 1 steps are as on GB300
        self.assertEqual(self._down_sms("sm107", False), self._down_sms("sm103", False))

    def test_the_plan_copy_rows(self):
        rubin = _load("sm107/k3/moe/experts.py", {"plan_b8"})["plan_b8"]
        gb300 = _load("sm103/k3/moe/experts.py", {"plan_b8"})["plan_b8"]
        self.assertEqual([b for b in range(1, 65) if rubin(b)], [5, 6, 7, 8])
        self.assertEqual([b for b in range(1, 65) if gb300(8, b)], [8])

    def _workspace(self, directory):
        """The geometry and the first workspace fill of ``directory``'s experts at TP8."""
        names = {
            "ExpertsGeometry",
            "MAX_CTAS",
            "HIDDEN_ARMED",
            "PLAN_XSF",
            "PLAN_BYTES",
        }
        sentinel = _load(f"{directory}/k3/common/primitives.py", {"CHECKED_SENTINEL"})
        experts = _load(
            f"{directory}/k3/moe/experts.py",
            names,
            CHECKED_SENTINEL=sentinel.get("CHECKED_SENTINEL"),
        )
        scratch = _load(
            f"{directory}/k3/moe/experts_runtime.py",
            {"scratch"},
            torch=torch,
            ExpertsGeometry=experts["ExpertsGeometry"],
            PLAN_BYTES=experts["PLAN_BYTES"],
        )["scratch"]
        tp = (8,) if directory == "sm103" else ()  # Rubin's experts are TP8 only
        return experts["ExpertsGeometry"](*tp), scratch(*tp, "cpu")["workspace"]

    def test_the_experts_workspace_is_armed_for_the_checked_copies(self):
        geometry, workspace = self._workspace("sm107")
        size, image = geometry.h_compact_bytes, geometry.h_image_bytes
        self.assertEqual((size, image), (3200, 3072))
        other = torch.ones(workspace.numel(), dtype=torch.bool)
        # 1-8 rows, every byte checked: the K fragments 0xFF; of a token's 16 scale
        # bytes the 12 that are written (two a tile) 0xFF, the other four zero
        start, units = 0, 2 * 128
        images = workspace[start : start + units * size].view(units, size)
        self.assertTrue((images[:, :image] == 0xFF).all())
        scales = images[:, image:].view(units, 8, 16)
        self.assertTrue((scales[:, :, :12] == 0xFF).all())
        self.assertTrue((scales[:, :, 12:] == 0).all())
        other[start : start + units * size] = False
        # 9+ rows, word 0 of a K fragment checked
        start, units = geometry.ws_units, 2 * 1024
        images = workspace[start : start + units * size].view(units, size)
        armed = torch.zeros(16, dtype=torch.uint8)
        armed[3] = 0x80  # little-endian word 0 = 0x80000000 over three zero words
        self.assertTrue((images[:, :image].reshape(-1, 16) == armed).all())
        # the scale row is polled: 0xFF bytes
        self.assertTrue((images[:, image:] == 0xFF).all())
        other[start : start + units * size] = False
        # the partial slots, counters and stage rows keep their 0xFF fill
        self.assertTrue((workspace[other] == 0xFF).all())
        # GB300's experts poll: an all-0xFF workspace
        self.assertTrue((self._workspace("sm103")[1] == 0xFF).all())


if __name__ == "__main__":
    unittest.main()
