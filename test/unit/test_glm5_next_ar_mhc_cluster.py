# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-5.3-Flash SM103 cluster AR+mHC boundary: the runtime's deferred-Sinkhorn routing, on CPU.

With SGLANG_NVIDIA_MEGA_ARMHC_DEFER_SINKHORN=1 a boundary that runs the cluster kernel leaves
raw comb logits and the next boundary finishes Sinkhorn under its all-reduce. The runtime
tracks raw outputs by identity, arms the next launch's flags (bit 0: input raw, bit 1:
output raw), and converts a raw comb for any reader that is not a cluster launch. The
extension is replaced by a recorder; no kernel runs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.glm5_next.sm103.mhc import api as mhc_api

M = 2
HID = mhc_api.ONESHOT_AR_MHC_HIDDEN
HC = mhc_api.ONESHOT_AR_MHC_HC_MULT


class _Ext:
    """Records launches and the deferred-Sinkhorn flags armed before each one."""

    def __init__(self, cluster_max_m: int):
        self.cluster_max_m = cluster_max_m
        self.armed = 0
        self.launches = []
        self.finalized = []

    def ar_mhc_cluster_will_run(self, m, world_size, use_pdl):
        return use_pdl and m <= self.cluster_max_m

    def set_ar_mhc_next_comb_flags(self, flags):
        self.armed = int(flags)

    def finalize_raw_comb(self, raw, out, hc_eps):
        self.finalized.append(raw)
        out.copy_(raw + 1.0)

    def _launch(self, name, args):
        comb_in = args[4]
        args[12].fill_(0.25)  # next_comb
        self.launches.append((name, self.armed, comb_in))
        self.armed = 0

    def oneshot_ar_mhc_run(self, *args):
        self._launch("cluster_or_k1", args)

    def oneshot_tp8_ar_mhc_run(self, *args):
        args[13].fill_(0.25)  # next_comb
        self.launches.append(("tp8_stock", self.armed, args[5]))


def _runtime(ext, *, tp_size=4, defer=True, tp8_cluster=False):
    rt = object.__new__(mhc_api.OneshotArMhcRuntime)
    rt.tp_size = tp_size
    rt.tp_rank = 0
    rt.max_m = mhc_api.ONESHOT_AR_MHC_MAX_M
    rt.deadline_ns = 10**9
    rt.ring_id = 0
    rt.use_pdl = True
    rt.defer_sinkhorn = defer
    rt._raw_combs = {}
    rt._hc_eps = None
    rt.is_tp8 = tp_size == 8
    rt.tp8_mode = 0
    rt.tp8_cluster = tp8_cluster
    rt.ring_cl = 1
    rt.ext = ext
    rt.ext_cl = ext if tp8_cluster else None
    rt.part_ws = torch.zeros(1)
    rt.tickets = torch.zeros(1, dtype=torch.int32)
    rt.row_steps = torch.zeros(1, dtype=torch.int32)
    rt.row_steps_cl = torch.zeros(1, dtype=torch.int32) if tp8_cluster else None
    return rt


def _boundary(rt, prev_comb, *, m=M, raw_ok=True):
    return rt.run_ar_mhc(
        x_local=torch.zeros(m, HID, dtype=torch.bfloat16),
        residual=torch.zeros(m, HC * HID, dtype=torch.bfloat16),
        prev_post=torch.zeros(m, HC),
        prev_comb=prev_comb,
        hc_fn=torch.zeros(24, HC * HID),
        hc_scale=torch.zeros(3),
        hc_base=torch.zeros(24),
        norm_weight=torch.zeros(HID, dtype=torch.bfloat16),
        rms_eps=1e-6,
        hc_eps=1e-6,
        norm_eps=1e-5,
        next_comb_raw_ok=raw_ok,
    )


def test_cluster_chain_leaves_raw_comb_and_finishes_it_in_the_next_boundary():
    ext = _Ext(cluster_max_m=8)
    rt = _runtime(ext)
    comb0 = torch.zeros(M, HC * HC)
    _, _, comb1, _ = _boundary(rt, comb0)
    assert ext.launches[-1][1] == 2  # output raw only
    assert rt.is_raw_comb(comb1) and not rt.is_raw_comb(comb0)
    _, _, comb2, _ = _boundary(rt, comb1)
    assert ext.launches[-1][1] == 3  # input raw + output raw
    assert ext.launches[-1][2] is comb1  # the raw logits go to the kernel as they are
    assert rt.is_raw_comb(comb2)
    assert not ext.finalized


def test_finalize_comb_converts_only_tracked_raw_outputs():
    ext = _Ext(cluster_max_m=8)
    rt = _runtime(ext)
    plain = torch.zeros(M, HC * HC)
    assert rt.finalize_comb(plain) is plain
    assert rt.finalize_comb(None) is None
    _, _, raw, _ = _boundary(rt, plain)
    done = rt.finalize_comb(raw)
    assert done is not raw and torch.equal(done, raw + 1.0)
    assert ext.finalized == [raw]


def test_raw_comb_is_finalized_before_a_boundary_off_the_cluster_path():
    ext = _Ext(cluster_max_m=8)
    rt = _runtime(ext)
    _, _, raw, _ = _boundary(rt, torch.zeros(M, HC * HC))
    ext.cluster_max_m = 0  # the next boundary runs KERNEL 1
    _, _, comb, _ = _boundary(rt, raw)
    name, flags, comb_in = ext.launches[-1]
    assert flags == 0 and comb_in is not raw and torch.equal(comb_in, raw + 1.0)
    assert not rt.is_raw_comb(comb)


def test_terminal_boundary_keeps_its_comb_final():
    ext = _Ext(cluster_max_m=8)
    rt = _runtime(ext)
    _, _, raw, _ = _boundary(rt, torch.zeros(M, HC * HC))
    _, _, comb, _ = _boundary(rt, raw, raw_ok=False)
    assert ext.launches[-1][1] == 1  # input raw only
    assert not rt.is_raw_comb(comb)


def test_defer_off_arms_nothing():
    ext = _Ext(cluster_max_m=8)
    rt = _runtime(ext, defer=False)
    _, _, comb, _ = _boundary(rt, torch.zeros(M, HC * HC))
    assert ext.launches[-1][1] == 0 and not rt.is_raw_comb(comb)


@pytest.mark.parametrize("tp8_cluster", [False, True])
def test_tp8_routes_by_cluster_path(tp8_cluster):
    ext = _Ext(cluster_max_m=8)
    rt = _runtime(ext, tp_size=8, tp8_cluster=tp8_cluster)
    _, _, comb, _ = _boundary(rt, torch.zeros(M, HC * HC))
    if tp8_cluster:
        assert ext.launches[-1][:2] == ("cluster_or_k1", 2) and rt.is_raw_comb(comb)
    else:
        assert ext.launches[-1][0] == "tp8_stock" and not rt.is_raw_comb(comb)


@pytest.mark.parametrize("value", ["", "0", "1"])
def test_parallel_poll_is_a_separate_build(monkeypatch, value):
    built = {}

    def fake_load(**kwargs):
        built.update(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(mhc_api, "load_sm103_cpp_extension", fake_load)
    monkeypatch.setenv("SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_POLL", value)
    mhc_api._build_ext("oneshot_ar_mhc_sm103_ext", "oneshot_ar_mhc_sm103.cu")
    on = value == "1"
    assert ("-DARMHC_PARALLEL_POLL" in built["extra_cuda_cflags"]) is on
    assert (
        built["name"]
        == built["build_subdir"]
        == "oneshot_ar_mhc_sm103_ext" + ("_ppoll" if on else "")
    )
    built.clear()
    mhc_api._build_ext("oneshot_mnnvl_tp8_sm103_ext", "oneshot_mnnvl_tp8_sm103.cu")
    assert "-DARMHC_PARALLEL_POLL" not in built["extra_cuda_cflags"]


def test_parallel_tail_is_refused_without_its_prerequisites():
    from pathlib import Path

    cu = (
        Path(mhc_api.__file__).resolve().parent / "oneshot_ar_mhc_sm103.cu"
    ).read_text()
    assert (
        "SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL=1 needs SGLANG_NVIDIA_MEGA_ARMHC_EARLY_PDL=1"
        in cu
    )
    assert (
        "the parallel tail (SGLANG_NVIDIA_MEGA_ARMHC_PARALLEL_TAIL) needs world size 4 or 8"
        in cu
    )
