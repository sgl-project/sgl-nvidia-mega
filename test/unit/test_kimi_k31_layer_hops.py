# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The Rubin layer's hand-off order: where the routing kernel takes its dependency wait and releases its
dependents, and what the o-projection consumer's build hands its kernel class."""

from __future__ import annotations

import ast
import functools
import unittest
from pathlib import Path
from unittest import mock

from sgl_nvidia_mega.kimi_k31 import targets

K31 = Path(targets.__file__).parent


def _defined(node):
    names = getattr(node, "targets", [getattr(node, "target", None)])
    names = {n.id for t in names if t for n in ast.walk(t) if isinstance(n, ast.Name)}
    return names | {getattr(node, "name", None)}


def _load(path, names, **scope):
    """Run the named top-level definitions of ``path`` without its GPU imports."""
    body = ast.parse((K31 / path).read_text()).body
    body = [n for n in body if _defined(n) & set(names)]
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), scope)
    return scope


def _dsl():
    """Stand-ins for the CuTe DSL names a kernel class needs to be defined (not compiled)."""
    cute = mock.MagicMock()
    cute.jit = cute.kernel = lambda f: f
    return dict(c=mock.MagicMock(), cutlass=mock.MagicMock(), cute=cute)


class RoutingKernel(unittest.TestCase):
    def kernel(self, batch, early=False, roles=(True, True, False), polled=True):
        scope = _load("sm107/k3/moe/front.py", ["RouteSitu"], **_dsl())
        return scope["RouteSitu"](batch, 768, True, early, roles, polled)

    def test_the_late_wait_is_the_polled_role_at_eight_rows_and_fewer(self):
        self.assertTrue(self.kernel(5).late_wait)
        self.assertTrue(self.kernel(8).late_wait)
        # above eight rows the role has no dependency wait to move
        self.assertFalse(self.kernel(10).late_wait)
        # local logits are read after the wait: it stays where it is
        self.assertFalse(
            self.kernel(5, roles=(False, False, True), polled=False).late_wait
        )

    def test_the_first_release_is_a_late_releasing_polled_kernel(self):
        for batch in (5, 10, 40):
            self.assertTrue(self.kernel(batch).release_first)
        self.assertFalse(self.kernel(5, early=True).release_first)
        self.assertFalse(
            self.kernel(5, roles=(False, False, True), polled=False).release_first
        )

    def test_a_situ_role_cannot_release_first(self):
        with self.assertRaisesRegex(ValueError, "SiTU role"):
            self.kernel(5, roles=(True, True, True))


class OprojConsumerBuild(unittest.TestCase):
    def build(self, *args):
        made = []

        def consumer(*a, **kwargs):
            made.append(kwargs)
            return mock.MagicMock()

        scope = _load(
            "sm107/k3/oproj/prepared.py",
            ["compile_oproj"],
            cache=functools.cache,
            OprojConsumer=consumer,
            fake=mock.MagicMock(),
            dynamic_fake=mock.MagicMock(),
            torch=mock.MagicMock(),
            make_fake_stream=mock.MagicMock(),
            TP=_load("sm107/__init__.py", ["TP"])["TP"],
            **_dsl(),
        )
        scope["compile_oproj"]("consumer", 1536, 5, 3, True, *args)
        (kwargs,) = made
        return kwargs

    def test_the_consumer_polls_in_four_groups_and_the_two_shot_one_in_one(self):
        expected = dict(groups=4, twoshot=False, deadline_ns=0, has_delta=True)
        self.assertEqual(self.build(), expected)
        # the kernel takes its fence placement from the x_moe operand, not from the build
        self.assertEqual(self.build(True, 64, False, 0), expected)
        self.assertEqual(
            self.build(False, 64, True, 0), dict(expected, groups=1, twoshot=True)
        )


if __name__ == "__main__":
    unittest.main()
