# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The GB300 (sm103) schedules and kernel options of the shared modules stay off Rubin
(sm107), where the order and kernels the Rubin defaults were measured with run: the
low-ratio prepare's launch order and top-k stream, the fused wo_a's RoPE after the
lean attention core, the early router's 2-stage load option (whose build failure
must not silently drop slot gate_route_early) and the final RMSNorm fold into the
last hop B."""

import logging
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import arch
from sgl_nvidia_mega.deepseek_v41.attention import attnE, chain, indexer, prepare
from sgl_nvidia_mega.deepseek_v41.boundary import boundaries
from sgl_nvidia_mega.deepseek_v41.moe import routed
from sgl_nvidia_mega.deepseek_v41.sm107.moe import router_mma as sm107_router_mma


class _Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_stream(self, other):
        self.log.append(("wait", self.name, other.name))

    def wait_event(self, event):
        self.log.append(("wait_event", self.name))

    def record_event(self):
        return "event"


def _low_ratio_log(directory):
    """The launches and joins of one low-ratio prepare with a compressor on the
    priority stream, the plugin indexer and slot attn_index_q_first."""
    log = []
    current = _Stream("main", log)
    streams = [_Stream(n, log) for n in ("kv", "query", "sources")]
    on = {"stream": current}

    def at(tag):
        return lambda *a, **k: log.append((tag, on["stream"].name))

    def query(*a):
        log.append(("pack", on["stream"].name))
        return indexer.Query(torch.zeros(1), torch.zeros(1), torch.zeros(1))

    attn = SimpleNamespace(
        alt_streams=streams,
        compressor=object(),
        indexer=SimpleNamespace(
            wq_b=SimpleNamespace(weight="w", weight_scale_inv_swizzled="ws")
        ),
        fuse_wqa_wkv=True,
        compress_ratio=2,
    )
    plugin = SimpleNamespace(
        check=False,
        serves=lambda *a: True,
        head_weights=lambda *a: log.append(("hw", on["stream"].name)) or "hw",
        pack=query,
        topk=at("topk"),
        query_early=lambda *a: False,
    )
    q_ops = SimpleNamespace(
        compressor_stream=_Stream("hi", log),
        indexer=plugin,
        wq_b_ll=True,
        index_q_first=True,
        qkv_a=lambda *a: log.append(("qkv_a", on["stream"].name)) or "qkv_a",
        compute_q_a=lambda *a, **k: (
            "q_lora",
            chain.Mxfp8Rows(torch.zeros(6, 4), torch.zeros(4)),
        ),
        index_q_b=lambda *a: ("raw", "q_for_wqb"),
        compute_q_b=lambda *a: torch.zeros(1),
        kv_to_cache=at("kv"),
    )
    view = SimpleNamespace(metadata=SimpleNamespace(), low_ratio_sources=at("comp"))

    class _On:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.prev, on["stream"] = on["stream"], self.stream

        def __exit__(self, *a):
            on["stream"] = self.prev

    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    with (
        mock.patch.object(arch, "directory", lambda: directory),
        mock.patch.object(torch.cuda, "current_stream", lambda: on["stream"]),
        mock.patch.object(torch.cuda, "stream", _On),
        mock.patch.object(torch.Tensor, "record_stream", lambda self, s: None),
        mock.patch.object(indexer, "request_rows", lambda v, f, r: (None, None)),
        mock.patch.object(indexer, "positions_for", lambda p, q: p),
        mock.patch.object(attnE, "after_kv_store", lambda *a: None),
        mock.patch.object(attnE, "after_sources", lambda *a: None),
    ):
        prepare.low_ratio(attn, torch.zeros(6, 4), None, fb, view, None, None, q_ops)
    return [e for e in log if e[0] != "wait"], log


def test_rubin_keeps_the_low_ratio_order_it_was_measured_with():
    """sm107: the compressor after the head weights and wqkv_a, the top-k on the
    sources stream ahead of the window store."""
    launches, log = _low_ratio_log("sm107")
    tags = [t for t, *_ in launches]
    assert tags.index("hw") < tags.index("qkv_a") < tags.index("comp")
    assert ("topk", "sources") in launches
    assert tags.index("topk") < tags.index("kv")
    assert ("wait", "main", "sources") in log


def test_gb300_takes_the_compressor_first_order():
    """sm103 (Mega main): the compressor first, the window store ahead of the top-k,
    which stays on the compressor's priority stream."""
    launches, log = _low_ratio_log("sm103")
    tags = [t for t, *_ in launches]
    assert tags.index("comp") < tags.index("hw") < tags.index("qkv_a")
    assert ("topk", "hi") in launches
    assert tags.index("kv") < tags.index("topk")
    assert ("wait", "sources", "hi") not in log


@pytest.mark.parametrize("directory", ["sm103", "sm107"])
def test_the_lean_core_wo_a_rope_follows_the_directory(directory):
    with (
        mock.patch.object(arch, "directory", lambda: directory),
        mock.patch.object(
            chain.core_lean_kernel, "identity_rope", lambda rows, device: ("id", rows)
        ),
    ):
        kw = chain.core_lean_wo_a_rope(6, "cpu")
    if directory == "sm103":
        assert kw == {"skip_rope": True}
    else:
        assert kw == {"rope": ("id", 6)}


def _router_slot():
    gemm = SimpleNamespace(
        gate_route_kernel=object(),
        bind_early_release=lambda release: None,
        top_k=6,
        gate_route_quant_kernel=None,
        router_experts=256,
    )
    return SimpleNamespace(gate=True, gemm=gemm, mlp=SimpleNamespace(gate="g"))


def _sm107_router_mma(build):
    return SimpleNamespace(
        EarlyRouter=SimpleNamespace(build=build),
        gate_route_release=lambda: "release",
        TILE_N=sm107_router_mma.TILE_N,
    )


def test_the_early_router_binds_with_sm107s_router():
    """sm107's EarlyRouter.build takes no 2-stage load option: slot gate_route_early
    stays bound on every layer (no TypeError swallowed into a skip)."""
    router = SimpleNamespace(n=256, k=5120, weight=torch.zeros(1))
    build = mock.create_autospec(
        sm107_router_mma.EarlyRouter.build, return_value=(router, "")
    )
    modules = {
        "moe.router_mma": _sm107_router_mma(build),
        "moe.routed_expert_gemm": SimpleNamespace(HIDDEN=5120),
    }
    slots = {3: _router_slot(), 4: _router_slot()}
    with mock.patch.object(arch, "kernel_module", lambda path: modules[path]):
        why = routed._bind_router(slots, router_2stage=False)
    assert why == ""
    assert all(slot.router is router for slot in slots.values())
    assert [c.args for c in build.call_args_list] == [("g",), ("g",)]


def test_a_router_build_failure_warns_once(caplog, monkeypatch):
    def build(gate):
        raise RuntimeError("no router")

    modules = {
        "moe.router_mma": _sm107_router_mma(build),
        "moe.routed_expert_gemm": SimpleNamespace(HIDDEN=5120),
    }
    monkeypatch.setattr(routed, "_ROUTER_BIND_WARNED", set())
    slots = {3: _router_slot(), 4: _router_slot()}
    with (
        mock.patch.object(arch, "kernel_module", lambda path: modules[path]),
        caplog.at_level(logging.WARNING, logger=routed.__name__),
    ):
        why = routed._bind_router(slots)
    assert why == "layer 3: RuntimeError: no router; layer 4: RuntimeError: no router"
    warned = [r for r in caplog.records if "gate_route_early not bound" in r.message]
    assert len(warned) == 1 and warned[0].levelno == logging.WARNING
    assert all(slot.router is None for slot in slots.values())


@pytest.mark.parametrize("directory", ["sm103", "sm107"])
def test_the_final_norm_folds_on_sm103_only(directory):
    norm = SimpleNamespace(weight=torch.ones(8, dtype=torch.bfloat16))
    with mock.patch.object(arch, "directory", lambda: directory):
        folded = boundaries.final_norm_fold(norm)
        fp32 = boundaries.final_norm_fold(SimpleNamespace(weight=torch.ones(8)))
    assert folded is (norm if directory == "sm103" else None)
    assert fp32 is None and boundaries.final_norm_fold(None) is None
