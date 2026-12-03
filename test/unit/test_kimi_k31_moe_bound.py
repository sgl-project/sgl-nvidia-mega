# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""What the builds of the Rubin MoE half's hand-off kernels hand their kernel classes: the WaveMoeTail, the
routing kernel and the front GEMM."""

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


class Tail(unittest.TestCase):
    def build(self, mode="publish", **extra):
        made = []

        def tail(*args, **kwargs):
            made.append((args, kwargs))
            return mock.MagicMock(reduce=False)

        scope = _load(
            "sm107/k3/moe/tail_runtime.py",
            ["compile_tail", "CAP", "POLL_CAP"],
            cache=functools.cache,
            WaveMoeTail=tail,
            MoeTail=tail,
            fake=mock.MagicMock(),
            torch=mock.MagicMock(),
            make_fake_stream=mock.MagicMock(),
            prepare_shared_carveout=lambda code, device, value: code,
            TP=_load("sm107/__init__.py", ["TP"])["TP"],
            BFloat16=1, Float32=mock.MagicMock(), Int32=mock.MagicMock(), Int64=mock.MagicMock(), Uint8=2,
            **_dsl(),
        )  # fmt: skip
        scope["compile_tail"](5, 0, mode, **extra)
        (call,) = made
        return call

    def test_a_published_batch_builds_the_wave_tail(self):
        args, kwargs = self.build(early=False, umma=False, deadline_ns=7)
        self.assertEqual(args, (5, False, False, 7))
        self.assertEqual(kwargs, {})

    def test_a_front_batch_builds_the_folded_tail(self):
        args, kwargs = self.build("front", deadline_ns=7, fold=True)
        self.assertEqual(args, (5,))
        self.assertEqual(kwargs, dict(mode="front", deadline_ns=7, fold=True))


class RoutingKernel(unittest.TestCase):
    def test_the_build_is_early_at_two_rows_and_fewer(self):
        made = []

        def route_situ(*args, **kwargs):
            made.append((args, kwargs))
            return mock.MagicMock()

        scope = _load(
            "sm107/k3/moe/front.py",
            ["compile_route"],
            functools=functools,
            RouteSitu=route_situ,
            fake=mock.MagicMock(),
            torch=mock.MagicMock(),
            make_fake_stream=mock.MagicMock(),
            PLAN_BYTES=1,
            **_dsl(),
        )
        roles = (True, True, False)
        for batch in (2, 5):
            scope["compile_route"](batch, 768, True, roles, 0, True, True, 0)
        self.assertEqual(
            made,
            [
                ((batch, 768, True, batch <= 2, roles, True, True, 0, False), {})
                for batch in (2, 5)
            ],
        )


class FrontGemm(unittest.TestCase):
    def test_the_build_hands_the_geometry_to_the_fp32_kernel(self):
        made = []

        def gemm(*args):
            made.append(args)
            return mock.MagicMock(grid=112)

        scope = _load(
            "sm107/k3/moe/front.py",
            ["compile_publish"],
            functools=functools,
            Fp32FrontGemm=gemm,
            front_geometry=lambda batch, ks: (5, 2, 0, 16, 2),
            fake=mock.MagicMock(),
            torch=mock.MagicMock(),
            make_fake_stream=mock.MagicMock(),
            **_dsl(),
        )
        scope["compile_publish"](560, 112, 112, 5, 0, 16)
        self.assertEqual(made, [(560, 7168, 5, 5, 2, 0, 112, 112, 16, 16, 2)])


if __name__ == "__main__":
    unittest.main()
