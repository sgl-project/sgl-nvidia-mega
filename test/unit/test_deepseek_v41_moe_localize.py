# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The MoE bind's placement of the target's w13 by locality domain
(moe/routed.py ``localize``), on CPU: it places where the wide pair serves (slots
moe_persistent and moe_seam at the decode shape), every rank agreeing and no SGLang
feature holding the weights' addresses (weight cache, memory saver, CPU backup,
remote-instance transfer, DWDP, elastic expert backup); one log line either way, and
nothing on an architecture without the localized build. A decline leaves every
layer's w13 parameters (objects and addresses) as they were. The localized GEMM1's
shared-memory lists fit the TP4 wide calls (``localized_fits``)."""

import logging
from types import SimpleNamespace

import pytest
import torch

from sgl_nvidia_mega.deepseek_v41 import runtime
from sgl_nvidia_mega.deepseek_v41.moe import routed

LOGGER = "sgl_nvidia_mega.deepseek_v41.moe.routed"


def _layers():
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        Mxfp4FlashinferTrtllmMoEMethod,
    )

    method = object.__new__(Mxfp4FlashinferTrtllmMoEMethod)

    def layer(i, alt=True, fused=0, quant=method):
        experts = SimpleNamespace(
            quant_method=quant,
            name=f"experts {i}",
            w13_weight=torch.nn.Parameter(torch.zeros(8, dtype=torch.uint8), False),
            w13_weight_scale_inv=torch.nn.Parameter(
                torch.zeros(4, dtype=torch.uint8), False
            ),
        )
        mlp = SimpleNamespace(
            experts=experts,
            alt_stream=object() if alt else None,
            num_fused_shared_experts=fused,
        )
        return SimpleNamespace(layer_id=i, mlp=mlp)

    dense = SimpleNamespace(layer_id=9, mlp=SimpleNamespace(alt_stream=None))
    return [
        layer(0),
        layer(1),
        layer(2, alt=False),  # SGLang's dual-stream order does not apply
        layer(3, fused=1),
        layer(4, quant=object()),
        dense,
    ]


class _Gemms:
    """The arch's routed_expert_gemm module: the localized build's two entries."""

    def __init__(self, reason=""):
        self.reason, self.placed = reason, []

    def localize_reason(self, experts):
        return self.reason

    def localize_w13(self, experts):
        self.placed.append([e.name for e in experts])
        gib = 1 << 30
        return {
            "layers": len(experts),
            "bytes": len(experts) * gib,
            "free": (100 * gib, 99 * gib, 100 * gib),
            "reserved": (2 * gib, 2 * gib),
        }


@pytest.fixture
def env(monkeypatch):
    """Every rank agreeing, the wide pair serving, no SGLang feature in the way."""
    gemms = _Gemms()
    monkeypatch.setattr(routed.arch, "kernel_module", lambda name: gemms)
    monkeypatch.setattr(runtime, "default_takes", lambda slot, *shape: True)
    monkeypatch.setattr(runtime, "decode_shape", lambda layers: (16, 640))
    model = SimpleNamespace(weight_cache_mode="off")
    features = SimpleNamespace(
        enable_memory_saver=False, enable_weights_cpu_backup=False
    )
    exec_ = SimpleNamespace(
        features=features, moe=SimpleNamespace(enable_elastic_expert_backup=False)
    )
    parallel = SimpleNamespace(dwdp_size=1)
    remote = SimpleNamespace(enabled=False)
    import sglang.srt.runtime_context as context

    monkeypatch.setattr(context, "get_model", lambda: model)
    monkeypatch.setattr(context, "get_exec", lambda: exec_)
    monkeypatch.setattr(context, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        context, "remote_instance_transfer_engine_enabled", lambda *a: remote.enabled
    )
    others = []  # the other ranks' reasons

    def all_gather_object(out, obj, group=None):
        values = [obj, *others]
        out[:] = values[: len(out)]

    monkeypatch.setattr(
        routed.torch.distributed, "all_gather_object", all_gather_object
    )
    group = SimpleNamespace(world_size=4, cpu_group=None)
    return SimpleNamespace(
        gemms=gemms,
        group=group,
        others=others,
        model=model,
        features=features,
        exec_=exec_,
        parallel=parallel,
        remote=remote,
        monkeypatch=monkeypatch,
    )


def _addresses(layers):
    """Each layer's w13 parameters: the objects and their addresses."""
    return [
        (id(p), p.data_ptr())
        for layer in layers
        if getattr(layer.mlp, "experts", None) is not None
        for p in (layer.mlp.experts.w13_weight, layer.mlp.experts.w13_weight_scale_inv)
    ]


def _localize(env, caplog):
    """``routed.localize`` over ``_layers()``; its log lines. ``env.untouched``: every
    layer's w13 parameters are the same objects at the same addresses after it."""
    env.others[:] = env.others or [""] * (env.group.world_size - 1)
    layers = _layers()
    before = _addresses(layers)
    with caplog.at_level(logging.INFO, logger=LOGGER):
        routed.localize(layers, env.group)
    env.untouched = _addresses(layers) == before
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


def test_places_the_bound_layers_where_the_wide_pair_serves(env, caplog):
    logged = _localize(env, caplog)
    assert env.gemms.placed == [["experts 0", "experts 1"]]
    assert len(logged) == 1
    assert "w13 of 2 layers (2.00 GiB) placed by locality domain" in logged[0]
    assert "free 100.00 -> lowest 99.00 -> 100.00 GiB" in logged[0]
    assert "reserved 2.00 -> 2.00 GiB" in logged[0]


@pytest.mark.parametrize("slot", ["moe_persistent", "moe_seam"])
def test_declines_without_the_wide_pair(env, caplog, slot):
    env.monkeypatch.setattr(runtime, "default_takes", lambda s, *shape: s != slot)
    logged = _localize(env, caplog)
    assert env.gemms.placed == [] and env.untouched
    assert (
        len(logged) == 1 and "not placed" in logged[0] and "no wide pair" in logged[0]
    )


FEATURES = {
    "weight cache": lambda env: setattr(env.model, "weight_cache_mode", "client"),
    "memory saver": lambda env: setattr(env.features, "enable_memory_saver", True),
    "CPU backup": lambda env: setattr(env.features, "enable_weights_cpu_backup", True),
    "remote-instance": lambda env: setattr(env.remote, "enabled", True),
    "DWDP": lambda env: setattr(env.parallel, "dwdp_size", 4),
    "elastic expert backup": lambda env: setattr(
        env.exec_.moe, "enable_elastic_expert_backup", True
    ),
}


@pytest.mark.parametrize("feature", sorted(FEATURES))
def test_declines_where_sglang_holds_the_addresses(env, caplog, feature):
    FEATURES[feature](env)
    logged = _localize(env, caplog)
    assert env.gemms.placed == [] and env.untouched
    assert len(logged) == 1 and "not placed" in logged[0] and feature in logged[0]


def test_declines_the_kernel_reason(env, caplog):
    env.gemms.reason = "1 locality domain(s)"
    logged = _localize(env, caplog)
    assert env.gemms.placed == [] and env.untouched
    assert len(logged) == 1 and "1 locality domain(s)" in logged[0]


def test_no_rank_places_unless_all_agree(env, caplog):
    env.others[:] = ["", "the memory saver", ""]
    logged = _localize(env, caplog)
    assert env.gemms.placed == [] and env.untouched
    assert len(logged) == 1 and "the memory saver" in logged[0]


def test_an_error_declines_on_every_rank(env, caplog):
    def broken(*a):
        raise RuntimeError("no context")

    env.monkeypatch.setattr(runtime, "decode_shape", lambda layers: (16, 640))
    import sglang.srt.runtime_context as context

    env.monkeypatch.setattr(context, "get_model", broken)
    logged = _localize(env, caplog)
    assert env.gemms.placed == [] and env.untouched
    assert len(logged) == 1 and "RuntimeError: no context" in logged[0]


def test_nothing_without_the_localized_build(env, caplog):
    gathered = []
    env.monkeypatch.setattr(
        routed.torch.distributed,
        "all_gather_object",
        lambda *a, **k: gathered.append(a),
    )
    env.monkeypatch.setattr(
        routed.arch, "kernel_module", lambda name: SimpleNamespace()
    )
    logged = _localize(env, caplog)
    assert logged == [] and gathered == []


def test_the_build_places_before_it_binds(monkeypatch):
    order = []
    monkeypatch.setattr(routed, "localize", lambda layers, group: order.append("place"))
    monkeypatch.setattr(
        routed, "build_layers", lambda layers, group, **kw: order.append("bind")
    )
    m = SimpleNamespace(layers=[object()] * 3, start_layer=0, end_layer=3)
    routed.build(SimpleNamespace(model=m), None, gate_topk=True)
    assert order == ["place", "bind"]


def test_the_localized_lists_fit_the_tp4_wide_calls():
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import persistent_pair as ppm
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import persistent_pair_src as src
    from sgl_nvidia_mega.deepseek_v41.sm107.moe import routed_expert_gemm as reg

    slice_, padded = ppm.SHAPES[ppm.SEAM_WIDE_SHAPE]
    grid = 212 - ppm.WIDE_GEMM1_RESERVE  # Rubin's SMs less GEMM1's reserve
    assert reg.max_ctas(48, 6, 384) <= src.DOMAIN_TILES
    most = ppm.most_domain_m_tiles(384, slice_, padded)
    assert 0 < most <= ppm.m_tiles(slice_)
    for rows in range(9, 49):
        assert ppm.localized_fits(rows, grid, 6, 384, slice_, padded)
    # too few CTAs for the items of 48 rows
    assert not ppm.localized_fits(48, 8, 6, 384, slice_, padded)
