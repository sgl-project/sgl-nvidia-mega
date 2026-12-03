# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 verify projections' cp.async warp split-K GEMM (sm103/k3/gemm/cpasync_splitk) on CPU: the switch, the
row caps per projection kind, and that only the opted-in verify projections (MLA / KDA, BF16 out) take it. The kernel
is checked on a GB300 against the FP64 / BF16-rounded reference and SplitKGemm (declared: one BF16 rounding of an
FP32 sum in a fixed warp order; <= 1 BF16 ulp from SplitKGemm)."""

import importlib
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm import projection
except ImportError as error:  # CuTe DSL missing on this runner
    projection = None
    SKIP = str(error)
else:
    SKIP = ""


@unittest.skipIf(projection is None, f"projection unavailable: {SKIP}")
class CpAsyncDispatch(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK", None)
        importlib.reload(projection)

    def _prepared(
        self, kind, *, k=7168, dtype=torch.bfloat16, out=torch.bfloat16, cap=(10, 3)
    ):
        weight = torch.empty(64, k, dtype=dtype)
        with patch("torch.cuda.get_device_capability", return_value=cap):
            return projection.PreparedProjection(
                weight, {5: (64, 8, 4, 8)}, output_dtype=out, cpasync=kind
            )

    def test_default_off(self):
        os.environ.pop("SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK", None)
        importlib.reload(projection)
        self.assertFalse(projection.CPASYNC)
        self.assertEqual(self._prepared("mla").cpasync_rows, 0)

    def test_on_with_caps(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK"] = "1"
        importlib.reload(projection)
        self.assertTrue(projection.CPASYNC)
        self.assertEqual(projection.CPASYNC_ROWS, {"mla": 8, "kda": 5})
        self.assertEqual(self._prepared("mla").cpasync_rows, 8)
        self.assertEqual(self._prepared("kda").cpasync_rows, 5)

    def test_coschedule_mode(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK"] = "2"
        importlib.reload(projection)
        self.assertTrue(projection.CPASYNC and projection.CPASYNC_COSCHEDULE)
        self.assertEqual(projection.CPASYNC_ROWS, {"mla": 8, "kda": 8})
        self.assertEqual(projection.CPASYNC_LATE_CTAS_PER_ROW, 0)

    def test_switch_off(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK"] = "0"
        importlib.reload(projection)
        self.assertEqual(self._prepared("mla").cpasync_rows, 0)

    def test_only_opted_in_bf16_sm103_k7168(self):
        os.environ["SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK"] = "1"
        importlib.reload(projection)
        self.assertEqual(self._prepared(None).cpasync_rows, 0)
        self.assertEqual(self._prepared("draft").cpasync_rows, 0)
        self.assertEqual(self._prepared("mla", out=torch.float32).cpasync_rows, 0)
        self.assertEqual(self._prepared("mla", k=4096).cpasync_rows, 0)
        self.assertEqual(self._prepared("mla", cap=(10, 0)).cpasync_rows, 0)

    def test_header_is_beside_the_loader(self):
        from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm import cpasync_splitk

        self.assertTrue(Path(cpasync_splitk.__file__).with_suffix(".cuh").is_file())


if __name__ == "__main__":
    unittest.main()
