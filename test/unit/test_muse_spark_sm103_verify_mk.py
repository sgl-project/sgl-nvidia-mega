# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU contracts for Muse Spark's verify_mk on GB300 (``muse_spark/sm103``: TensorRT-LLM's decode megakernel ported to
sm_103a, on SGLang), and the component loader's choice of it on compute capability 10.3.

The vendored TensorRT-LLM host code needs a GPU, so it is replaced, for this module only, by small stand-ins with
the names verify_mk reads; the SGLang modules verify_mk imports are stand-ins too. The component's modules are imported
fresh on top of them and dropped again afterwards, so other tests see the real modules.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
import types
from enum import Enum
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

import sgl_nvidia_mega
import sgl_nvidia_mega.muse_spark.sm103  # noqa: F401 - the real package, so the stand-ins below go inside it
from sgl_nvidia_mega.muse_spark.spec import (  # before the SGLang stand-ins below: the loader reads it
    COMPONENT_ISAS,
)

COMPONENTS = "sgl_nvidia_mega.muse_spark.components"
VERIFY_MK = "sgl_nvidia_mega.muse_spark.sm103.verify_mk"
MEGAKERNEL = "sgl_nvidia_mega.muse_spark.sm103.trtllm_ab93b78.megakernel"
VENDOR = (
    Path(sgl_nvidia_mega.__file__).resolve().parent / "muse_spark/sm103/trtllm_ab93b78"
)
ROWS, HIDDEN = 8, 8192
RANKS = 8  # verify_mk tp16: the TEP group (geometry.configure: the TP size)
OC = HIDDEN // RANKS  # verify_mk tp16: o_proj input / unpool columns
KVH = 16 // RANKS  # verify_mk tp16: KV heads a rank (2 / 1)
QKVC = (
    2 * (OC // 64) + 2 * KVH
) * 64  # verify_mk tp16: QKV columns a rank (2304 / 1152)


# ---- stand-ins for the vendored host code: the names verify_mk reads ----
class _ServedMegakernel:
    def __init__(self, layers, mapping, comm, **kwargs):
        self.layers, self.mapping, self.comm, self.kwargs = (
            list(layers),
            mapping,
            comm,
            kwargs,
        )
        self.rank = int(mapping.tp_rank)
        self.kernels = None
        self.current = None
        self.refused_bindings = 0
        self.forwards = 0
        self.indices = list(range(1, len(self.layers) - 1))
        self.sliding = [True] * len(self.layers)


class _Base:  # the vendored workspace classes verify_mk's subclasses extend
    pass


def _real_geometry() -> dict:
    """verify_mk tp16: the vendored ``geometry`` module (pure Python, no GPU) as it is, for the stand-in package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_sm103_mk_geometry", VENDOR / "megakernel" / "geometry.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.configure(RANKS)
    return {k: v for k, v in vars(mod).items() if not k.startswith("__")}


def _vendor_modules() -> dict:
    return {
        "geometry": _real_geometry(),
        "serving": dict(
            ServedMegakernel=_ServedMegakernel,
            DEFAULT_MODE="lean_icfpoxaft_rt16_ld479_ue10_et5_nb3_bh11_pb15_rp1_rl1_ah903_xp40_km8_lm2_s4",
            DEFAULT_I2B_FLAGS=0,
            DEFAULT_CAP_MOE="0x0",
            DEFAULT_W1_PLAN=(),
            FA_FLAGS=0,
            FA_LATE_FIRST=0,
            FH_PLAN=(),
            ROWS=ROWS,
            HIDDEN=HIDDEN,
            MAX_BINDINGS=4,
            _log=lambda *a, **k: None,
            refusals=lambda capability, mapping, layers: [],
        ),
        "layer_mk": dict(
            HopWorkspace=_Base,
            HEADS_FIRST_BLOCKS=[
                2 * h for h in range(OC // 64)
            ]  # verify_mk tp16: the rank's heads
            + list(range(2 * (OC // 64), 2 * (OC // 64) + 2 * KVH))
            + [2 * h + 1 for h in range(OC // 64)],
            capture_layers=lambda: [1, 16, 30, 44, 59],
        ),
        "library": dict(KernelIo=lambda **kw: types.SimpleNamespace(**kw)),
        "rl": dict(
            RlWorkspace=_Base, RANKS=RANKS, COPY_BYTES=RANKS * 16 * 1024, apply=None
        ),
        "moe_hops": dict(
            RANKS=RANKS,
            OUTPUTS={  # moe_hops.OUTPUTS
                "MhOutRes1": ((ROWS, HIDDEN), torch.float32),
                "MhOutRes2": ((ROWS, HIDDEN), torch.float32),
                "MhOutXffn": ((ROWS, HIDDEN), torch.bfloat16),
                "MhOutPool": ((ROWS, 4096), torch.bfloat16),
                "MhOutLogits": ((256, ROWS), torch.float32),
                "MhOutM": ((ROWS, 4096), torch.bfloat16),
                "MhOutB": ((ROWS, HIDDEN), torch.bfloat16),
                "MhOutXattn": ((ROWS, HIDDEN), torch.bfloat16),
            },
        ),
        "experts": dict(EXPERTS=256),
        "qkv": {},
    }


# ---- stand-ins for the SGLang modules verify_mk imports ----
class HookType(Enum):
    BEFORE = "before"
    AFTER = "after"
    AROUND = "around"
    REPLACE = "replace"


class HookRegistry:
    hooks: list = []

    @classmethod
    def register(cls, target, hook, hook_type=HookType.AFTER, **kwargs):
        cls.hooks.append((target, hook, hook_type))


class TRTLLMHAAttnBackend:
    def __init__(self):
        self.page_size = 128
        self.target_verify_metadata = {}
        self.forward_metadata = None
        self.token_to_kv_pool = None


def _sglang_modules() -> dict:
    forward = types.SimpleNamespace(backend=None)
    return {
        "sglang.srt.plugins.hook_registry": dict(
            HookRegistry=HookRegistry, HookType=HookType
        ),
        "sglang.srt.layers.attention.trtllm_mha_backend": dict(
            TRTLLMHAAttnBackend=TRTLLMHAAttnBackend
        ),
        "sglang.srt.model_executor.forward_context": dict(
            get_attn_backend=lambda: forward.backend,
            get_req_to_token_pool=lambda: (
                sys.modules["sglang.srt.model_executor.forward_context"]
                .get_attn_backend()
                .req_to_token_pool
            ),
        ),
        "sglang.srt.runtime_context": dict(
            get_parallel=None,
            get_server_args=None,
            # nothing published: no decision before a build (gate.decided() is None)
            get_context=lambda: types.SimpleNamespace(
                is_config_namespace_published=lambda name: False
            ),
        ),
        "sglang.srt.environ": dict(
            envs=types.SimpleNamespace(
                SGLANG_USE_HND_KVCACHE=types.SimpleNamespace(
                    get=lambda: os.environ.get("SGLANG_USE_HND_KVCACHE") == "1"
                )
            )
        ),
        "sglang.srt.distributed.parallel_state": dict(get_tp_group=None),
    }


def _stub(mp: pytest.MonkeyPatch, name: str, **attrs) -> types.ModuleType:
    """A stand-in module in ``sys.modules``, with stand-in packages for the parents not imported yet."""
    parts = name.split(".")
    for k in range(1, len(parts)):
        parent = ".".join(parts[:k])
        if parent not in sys.modules:
            package = types.ModuleType(parent)
            package.__path__ = []
            mp.setitem(sys.modules, parent, package)
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    mp.setitem(sys.modules, name, mod)
    return mod


def _drop_verify_mk() -> None:
    for name in [
        n for n in sys.modules if n == VERIFY_MK or n.startswith(VERIFY_MK + ".")
    ]:
        del sys.modules[name]


@pytest.fixture(scope="module")
def mods():
    """verify_mk's modules imported on the stand-ins; dropped (and the real modules back) after this module."""
    _drop_verify_mk()
    with pytest.MonkeyPatch.context() as mp:
        vendor = {
            name: _stub(mp, f"{MEGAKERNEL}.{name}", **attrs)
            for name, attrs in _vendor_modules().items()
        }
        package = _stub(mp, MEGAKERNEL, **vendor)
        package.__path__ = []
        for name, attrs in _sglang_modules().items():
            _stub(mp, name, **attrs)
        ns = types.SimpleNamespace(
            plugin=importlib.import_module(VERIFY_MK),
            runtime=importlib.import_module(f"{VERIFY_MK}.runtime"),
            kv=importlib.import_module(f"{VERIFY_MK}.kv"),
            comm=importlib.import_module(f"{VERIFY_MK}.comm"),
        )
        yield ns
        _drop_verify_mk()


class Mode:
    def __init__(self, name):
        self.name = name

    def is_target_verify(self):
        return self.name == "TARGET_VERIFY"


# ---- the entry point: refusals, registration, layer wraps ----
@pytest.fixture
def server(mods, monkeypatch):
    """A TP8 = EP8 GB300 server with FP8 KV pages of 128 and 8 draft tokens."""
    rc = sys.modules["sglang.srt.runtime_context"]
    state = types.SimpleNamespace(
        par=types.SimpleNamespace(
            tp_size=RANKS,  # verify_mk tp16: the build's TEP group (MSO_MK_RANKS)
            moe_ep_size=RANKS,
            attn_tp_size=RANKS,
            pp_size=1,
            tp_rank=3,
            moe_ep_rank=3,
        ),
        args=types.SimpleNamespace(
            page_size=128, kv_cache_dtype="fp8_e4m3", speculative_num_draft_tokens=8
        ),
        device=types.SimpleNamespace(capability=(10, 3), sms=152),
    )
    monkeypatch.setattr(rc, "get_parallel", lambda: state.par)
    monkeypatch.setattr(rc, "get_server_args", lambda: state.args)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *a: state.device.capability
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: types.SimpleNamespace(multi_processor_count=state.device.sms),
    )
    monkeypatch.delenv("SGLANG_USE_HND_KVCACHE", raising=False)
    return state


def lm(mods, n=None):
    return types.SimpleNamespace(
        layers=[object()] * (mods.plugin.LAYERS if n is None else n)
    )


def test_refusals_none(mods, server):
    assert mods.plugin.refusals(lm(mods)) == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("par.tp_size", 4),
        ("par.moe_ep_size", 1),
        ("par.attn_tp_size", 1),
        ("par.moe_ep_rank", 5),
        ("args.page_size", 64),
        ("args.kv_cache_dtype", "bfloat16"),
        ("args.speculative_num_draft_tokens", 16),
        ("args.enable_unified_memory", True),
    ],
)
def test_refusals_server(mods, server, field, value):
    obj, name = field.split(".")
    setattr(getattr(server, obj), name, value)
    assert len(mods.plugin.refusals(lm(mods))) == 1


def test_refusals_hnd_kv_pages(mods, server, monkeypatch):
    monkeypatch.setenv("SGLANG_USE_HND_KVCACHE", "1")
    (reason,) = mods.plugin.refusals(lm(mods))
    assert "SGLANG_USE_HND_KVCACHE" in reason, reason


def test_refusals_device_and_model(mods, server):
    server.device.capability = (10, 0)
    assert len(mods.plugin.refusals(lm(mods, 61))) == 2
    assert "no MuseSpark1xModel" in mods.plugin.refusals(None)[-1]


@pytest.mark.parametrize(
    "capability,sms,refused",
    [
        ((10, 3), 152, False),  # GB300
        ((10, 3), 148, True),  # another SM count than the sm_103a build's plan
        ((10, 7), 212, True),  # Rubin: not this copy's target
        ((9, 0), 132, True),
    ],
)
def test_refusals_arch(mods, server, capability, sms, refused):
    server.device.capability, server.device.sms = capability, sms
    reasons = mods.plugin.refusals(lm(mods))
    assert len(reasons) == int(refused), reasons
    if refused:
        assert "SMs" in reasons[0] or "compute capability" in reasons[0], reasons


def test_register(mods, monkeypatch):
    """The replay, layer-loop and tap hooks and RWP's register on every GB300; the slot runs only through the build,
    so ``register`` says False."""
    plugin = mods.plugin
    rwp = importlib.import_module(f"{VERIFY_MK}.rwp")
    monkeypatch.setattr(HookRegistry, "hooks", [])
    monkeypatch.setattr(rwp, "HOOK_REFUSAL", rwp.HOOK_REFUSAL)
    assert rwp.HOOK_REFUSAL
    assert plugin.register() is False
    model = "sglang.srt.models.muse_spark.MuseSpark1xModel"
    assert HookRegistry.hooks == [
        (plugin.EXECUTE, plugin._execute_around, HookType.AROUND),
        (model + ".run_layers", plugin._run_layers_around, HookType.AROUND),
        (model + ".pack_taps", plugin._pack_taps_around, HookType.AROUND),
        (rwp.ROUTE, rwp._route_around, HookType.AROUND),
        (rwp.FP4_PREPARE_INPUT, rwp._prepare_input_around, HookType.AROUND),
        (rwp.FP4_FORWARD, rwp._forward_around, HookType.AROUND),
    ]
    assert rwp.HOOK_REFUSAL == ""
    assert not hasattr(plugin, "SGLANG_MIRRORS")  # the kernel copies no SGLang code


@pytest.fixture
def flag_build():
    """The flag's Muse Spark build ran in this process with verify_mk (gate), reset after the test."""
    from sgl_nvidia_mega.muse_spark import gate

    gate.activate({"verify_mk"})
    yield gate
    gate.reset()


@pytest.fixture
def planned_step(flag_build):
    """Inside a target-verify step the build planned for verify_mk (its plan holds the slot)."""
    from sgl_nvidia_mega.muse_spark import plan

    token = flag_build.STEP_PLAN.set(plan.Slots(on=frozenset({"verify_mk"})))
    yield
    flag_build.STEP_PLAN.reset(token)


def test_refusals_take_the_tep_group_from_the_tp_size(mods, server):
    for tp in (8, 16):
        server.par.tp_size = server.par.moe_ep_size = server.par.attn_tp_size = tp
        assert mods.plugin.refusals(lm(mods)) == []
    server.par.tp_size = server.par.moe_ep_size = server.par.attn_tp_size = 4
    (reason,) = mods.plugin.refusals(lm(mods))
    assert "TP4" in reason and "[8, 16]" in reason


class Stream(tuple):
    """A fake residual stream: ``.to(dtype)`` is the loop's tap copy."""

    def to(self, dtype):
        return ("cast", tuple(self), dtype)


class FakeDecoderLayer:
    def __init__(self, index, order=None):
        self.index = index
        self.order = order if order is not None else []

    def forward(self, positions, stream, attn_input, forward_batch):
        self.order.append(("stock", self.index))
        return Stream(("stock", self.index)), "x"


class FakeMk:
    def __init__(self):
        self.indices = list(range(1, 61))
        self.position_of = {index: index - 1 for index in self.indices}
        self.current = None
        self.calls = []

    def begin_sg(self, forward_batch, positions, stream, attn_input):
        self.calls.append("begin")
        self.current = {} if forward_batch == "verify" else None
        return self.current is not None

    def run_layer(self, index, x, res):
        self.calls.append((index, x, res))
        if index == self.indices[-1]:
            self.current = None
        return Stream(("mk", index)), "x"


class Positions(str):
    """The fake positions: layer 0 reads the row count (``positions.shape[0]``)."""

    shape = (ROWS,)


class Batch(str):
    """The fake forward batch ("verify", "prefill", ...): layer 0 reads its forward mode."""

    @property
    def forward_mode(self):
        return Mode("TARGET_VERIFY" if self == "verify" else self.upper())


@pytest.fixture(autouse=True)
def no_capture(monkeypatch):
    """Layer 0 asks whether a CUDA graph is being captured; the CPU build of torch cannot answer."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


class FakeTextModel:
    """``MuseSpark1xModel``'s layer loop (``run_layers``), DFlash capture and ``pack_taps``, and its ``forward``'s calls
    to them through verify_mk's hooks."""

    operator_dtype = "bf16"

    def __init__(self, layers):
        self.order = []
        self.layers = [FakeDecoderLayer(i, self.order) for i in range(layers)]
        self.layers_to_capture = []
        self.copies = []
        self.runs = []

    def run_layers(self, positions, layer_input, forward_batch, *, start=0, stop):
        self.runs.append((start, stop))
        stream, attn_input = layer_input
        layer_input.clear()
        aux = []
        for index in range(start, stop):
            stream, attn_input = self.layers[index].forward(
                positions, stream, attn_input, forward_batch
            )
            if index in self.layers_to_capture:
                self.copies.append(index)
                aux.append(("copy", index))
        return stream, attn_input, aux

    def pack_taps(self, aux):
        return ("packed", tuple(aux))

    def forward(self, plugin, forward_batch, start=0):
        stream, x, aux = plugin._run_layers_around(
            FakeTextModel.run_layers,
            self,
            Positions("pos"),
            ["stream", "x"],
            Batch(forward_batch),
            start=start,
            stop=len(self.layers),
        )
        if aux:
            return "hidden", plugin._pack_taps_around(
                FakeTextModel.pack_taps, self, aux
            )
        return "hidden"


@pytest.fixture
def installed(mods):
    """Text models armed with a kernel (``_INSTALLED``), dropped after the test."""
    yield lambda model, mk: mods.plugin._INSTALLED.__setitem__(
        id(model), mods.plugin._Installed(mk)
    )
    mods.plugin._INSTALLED.clear()


def test_run_layers(mods, planned_step, installed):
    """In a step the build planned for verify_mk, layer 0's input asks the kernel (begin_sg); layers 1-60 are its
    launches, layers 0 and 61 SGLang's loop."""
    layers = mods.plugin.LAYERS
    model, mk = FakeTextModel(layers), FakeMk()
    installed(model, mk)
    model.forward(mods.plugin, "verify")
    assert model.runs == [(0, 1), (61, 62)]
    assert model.order == [("stock", 0), ("stock", 61)]
    assert mk.calls[0] == "begin" and len(mk.calls) == 61
    # x = the attention input, res = the stream layer 0 returned; then each launch's own
    assert mk.calls[1] == (1, "x", ("stock", 0)) and mk.calls[2] == (2, "x", ("mk", 1))
    assert [c[0] for c in mk.calls[1:]] == list(range(1, 61))
    model.runs.clear(), model.order.clear(), mk.calls.clear()
    model.forward(mods.plugin, "prefill")
    assert model.runs == [(0, layers)] and len(model.order) == layers
    assert mk.calls == ["begin"]


def test_run_layers_passes_through(mods, planned_step, installed):
    """A text model without the kernel, and a call that does not start at layer 0, run SGLang's loop as given."""
    layers = mods.plugin.LAYERS
    model, mk = FakeTextModel(layers), FakeMk()
    model.forward(mods.plugin, "verify")
    assert model.runs == [(0, layers)] and mk.calls == []
    installed(model, mk)
    model.runs.clear()
    model.forward(mods.plugin, "verify", start=5)
    assert model.runs == [(5, layers)] and mk.calls == []


def test_run_layers_under_the_flag_run_only_the_planned_step(
    mods, flag_build, installed
):
    """With the flag's build the kernel runs only inside a step whose plan holds verify_mk (STEP_PLAN), and is not
    even asked (begin_sg) elsewhere."""
    from sgl_nvidia_mega.muse_spark import plan

    layers = mods.plugin.LAYERS
    model, mk = FakeTextModel(layers), FakeMk()
    installed(model, mk)
    model.forward(mods.plugin, "verify")
    assert model.runs == [(0, layers)]
    assert mk.calls == [] and mk.last_refusal == "not a planned step"
    token = flag_build.STEP_PLAN.set(plan.Slots(on=frozenset({"verify_mk"})))
    try:
        model.runs.clear()
        model.forward(mods.plugin, "verify")
    finally:
        flag_build.STEP_PLAN.reset(token)
    assert model.runs == [(0, 1), (61, 62)] and mk.calls[0] == "begin"
    token = flag_build.STEP_PLAN.set(plan.Slots())  # a planned width without the slot
    try:
        mk.calls.clear(), model.runs.clear()
        model.forward(mods.plugin, "verify")
        assert model.runs == [(0, layers)] and mk.calls == []
    finally:
        flag_build.STEP_PLAN.reset(token)


def test_run_layers_counts_eager_verify_forwards(mods, planned_step, installed):
    layers = mods.plugin.LAYERS
    model, mk = FakeTextModel(layers), FakeMk()
    installed(model, mk)
    model.forward(mods.plugin, "verify")
    model.forward(mods.plugin, "prefill")
    eng = mk.engage
    assert (eng.eager_kernel, eng.eager_stock) == (1, 0)
    mk.begin_sg = lambda *a: False
    model.forward(mods.plugin, "verify")
    assert (eng.eager_kernel, eng.eager_stock) == (1, 1)


class FakeRunner:
    def __init__(self, draft=False):
        self.model_runner = types.SimpleNamespace(is_draft_worker=draft)


@pytest.fixture
def engage(mods, monkeypatch):
    """The replay hook's install state, reset around each test."""
    monkeypatch.setattr(
        mods.plugin,
        "_ENGAGE",
        types.SimpleNamespace(mk=None, rank=0, eng=None, tick=None),
    )
    return mods.plugin


def test_execute_hook_passes_through_before_install(engage):
    seen = []

    def original(*args, **kwargs):
        seen.append((args, kwargs))
        return "out"

    runner, batch = (
        FakeRunner(),
        types.SimpleNamespace(forward_mode=Mode("TARGET_VERIFY"), batch_size=1),
    )
    assert engage._execute_around(original, runner, batch, 7, key="k") == "out"
    assert seen == [((runner, batch, 7), {"key": "k"})]


def test_execute_hook_ticks_then_replays_then_counts(engage, caplog):
    order = []
    mk = types.SimpleNamespace()
    engage._count_engagement(
        types.SimpleNamespace(), 5, tick=lambda: order.append("old")
    )
    # a later install (a reloaded model) takes over: one rwp entry per replay, the new kernel's counts
    engage._count_engagement(mk, 0, tick=lambda: order.append("tick"))
    assert engage._ENGAGE.mk is mk and engage._ENGAGE.rank == 0

    def original(runner, forward_batch):
        order.append("replay")
        return "out"

    verify1 = types.SimpleNamespace(forward_mode=Mode("TARGET_VERIFY"), batch_size=1)
    verify4 = types.SimpleNamespace(forward_mode=Mode("TARGET_VERIFY"), batch_size=4)
    decode = types.SimpleNamespace(forward_mode=Mode("DECODE"), batch_size=1)
    assert engage._execute_around(original, FakeRunner(), verify1) == "out"
    assert order == ["tick", "replay"]
    eng = mk.engage
    assert (eng.graph_bs1, eng.graph_other) == (
        0,
        1,
    )  # the bs-1 graph was not captured with the kernel
    eng.graph_ok = True
    with caplog.at_level(logging.INFO, logger=engage.__name__):
        engage._execute_around(original, FakeRunner(), verify1)
    assert (
        eng.graph_bs1 == 1
        and "engaged: first one-request verify graph replay" in caplog.text
    )
    engage._execute_around(original, FakeRunner(), verify4)
    engage._execute_around(original, FakeRunner(), decode)  # not a verify forward
    engage._execute_around(
        original, FakeRunner(draft=True), verify1
    )  # the draft's runner
    assert (eng.graph_bs1, eng.graph_other) == (1, 2)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=engage.__name__):
        for _ in range(engage.ENGAGE_EVERY - 3):
            engage._execute_around(original, FakeRunner(), verify4)
    assert "rank 0: engaged on 1 of 200 target-verify forwards" in caplog.text


class FakeTapMk(FakeMk):
    def __init__(self):
        super().__init__()
        self.taps = {}
        self.tap_buf = None
        self.rank = 3

    def enable_taps(self):
        self.taps = {index: k for k, index in enumerate([1, 16, 30, 44, 59])}
        self.tap_buf = types.SimpleNamespace(shape=(ROWS, 5 * HIDDEN))
        return sorted(self.taps)

    def tap(self, index):
        return ("tap", index)


def tapped(plugin, capture):
    model, mk = FakeTextModel(plugin.LAYERS), FakeTapMk()
    mk.enable_taps()
    plugin._INSTALLED[id(model)] = plugin._Installed(mk)
    # set_dflash_layers_to_capture assigns a plain list, after the install
    model.layers_to_capture = list(capture)
    return model, mk


def test_taps_verify(mods, planned_step, installed):
    # every capture is a kernel tap: tap_buf itself (their concatenation), not a list
    model, mk = tapped(mods.plugin, [1, 16, 30, 44, 59])
    out = model.forward(mods.plugin, "verify")
    assert out[0] == "hidden" and out[1] is mk.tap_buf
    assert model.copies == []  # no copy kernel between the launches
    copies = tuple(("copy", i) for i in (1, 16, 30, 44, 59))
    assert model.forward(mods.plugin, "prefill") == ("hidden", ("packed", copies))
    assert model.copies == [1, 16, 30, 44, 59]
    assert model.forward(mods.plugin, "verify")[1] is mk.tap_buf
    assert list(model.layers_to_capture) == [1, 16, 30, 44, 59]


def test_taps_packed_logged_once(mods, caplog, planned_step, installed):
    model, mk = tapped(mods.plugin, [1, 16, 30, 44, 59])
    with caplog.at_level("INFO", logger=mods.plugin.logger.name):
        for _ in range(3):
            assert model.forward(mods.plugin, "verify")[1] is mk.tap_buf
    lines = [
        r.getMessage()
        for r in caplog.records
        if "packed DFlash capture" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "rank 3" in lines[0] and "[1, 16, 30, 44, 59]" in lines[0]


def test_taps_mixed_and_none(mods, planned_step, installed):
    # layers 0 and 61 stay stock: the loop's copies, in layer order, packed by SGLang
    model, mk = tapped(mods.plugin, [0, 16, 61])
    assert model.forward(mods.plugin, "verify") == (
        "hidden",
        ("packed", (("copy", 0), ("tap", 16), ("copy", 61))),
    )
    assert model.copies == [0, 61]
    # kernel taps, but not all of tap_buf's blocks: SGLang packs the tap views
    model, mk = tapped(mods.plugin, [16, 30])
    assert model.forward(mods.plugin, "verify") == (
        "hidden",
        ("packed", (("tap", 16), ("tap", 30))),
    )
    # a layer of 1-60 the kernel does not tap: the loop's copy of the stream the launch returned
    model, mk = tapped(mods.plugin, [2, 16])
    assert model.forward(mods.plugin, "verify") == (
        "hidden",
        ("packed", (("cast", ("mk", 2), "bf16"), ("tap", 16))),
    )
    model, mk = tapped(mods.plugin, [])
    assert model.forward(mods.plugin, "verify") == "hidden"


def test_pack_taps_passes_through_off_the_kernel(mods, planned_step, installed):
    """A ``pack_taps`` call that no kernel forward set up runs SGLang's own."""
    model, mk = tapped(mods.plugin, [1, 16, 30, 44, 59])
    aux = [("tap", 1)]
    assert mods.plugin._pack_taps_around(FakeTextModel.pack_taps, model, aux) == (
        "packed",
        (("tap", 1),),
    )


class RealTapMk(FakeMk):
    """FakeMk with the runtime's own ``enable_taps`` / ``tap`` (a real ``tap_buf`` on the CPU)."""

    def __init__(self, runtime):
        super().__init__()
        self.enable_taps = types.MethodType(runtime.SgMegakernel.enable_taps, self)
        self.tap = types.MethodType(runtime.SgMegakernel.tap, self)
        self.sg_bindings = {}
        self.kernels = types.SimpleNamespace(
            ws=types.SimpleNamespace(arena=torch.empty(0))
        )
        self.position_of = {index: index - 1 for index in range(1, 61)}
        self.taps = {}
        self.tap_buf = None
        self.rank = 0


def sglang_pack(aux):
    """SGLang's ``pack_aux_hidden_states`` (sglang/srt/layers/aux_hidden_states.py)."""
    if isinstance(aux, torch.Tensor):
        return aux
    if len(aux) == 1:
        return aux[0]
    return torch.cat(aux, dim=-1)


def test_packed_capture_equals_concatenation(mods, planned_step, installed):
    """What reaches the LM head's caller is bit-identical to SGLang's concatenation of the tap views; the packed form
    is ``tap_buf`` itself."""
    model, mk = FakeTextModel(mods.plugin.LAYERS), RealTapMk(mods.runtime)
    mk.enable_taps()
    installed(model, mk)
    model.layers_to_capture = [1, 16, 30, 44, 59]
    assert mk.tap_buf.shape == (8, 5 * 8192) and mk.tap_buf.dtype == torch.bfloat16
    g = torch.Generator().manual_seed(7)
    mk.tap_buf.copy_(torch.randn(mk.tap_buf.shape, generator=g).to(torch.bfloat16))
    special = [float("nan"), float("inf"), -float("inf"), -0.0, 0.0]
    mk.tap_buf[0, :5] = torch.tensor(special)  # special values travel
    want = torch.cat([mk.tap(i) for i in (1, 16, 30, 44, 59)], -1)
    hidden, aux = model.forward(mods.plugin, "verify")
    got = sglang_pack(aux)
    assert got is mk.tap_buf
    assert got.shape == want.shape and got.stride() == want.stride()
    assert got.is_contiguous()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


# ---- the per-forward binding and the launches (runtime) ----
def metadata(pages=4):
    return types.SimpleNamespace(
        is_ragged_verify=False,
        max_seq_len_q=ROWS,
        page_table=torch.zeros(1, pages, dtype=torch.int32),
        swa_page_table=torch.zeros(1, pages, dtype=torch.int32),
        cache_seqlens_int32=torch.zeros(1, dtype=torch.int32),
    )


@pytest.fixture
def env(mods, monkeypatch):
    """A built SgMegakernel (``_build`` recorded), a trtllm_mha backend on the bs-1 verify graph's metadata."""
    backend = TRTLLMHAAttnBackend()
    md = metadata()
    backend.target_verify_metadata.update({"page_table": md.page_table, 1: md})
    backend.forward_metadata = md
    backend.token_to_kv_pool = "pool"
    monkeypatch.setattr(
        sys.modules["sglang.srt.model_executor.forward_context"],
        "get_attn_backend",
        lambda: backend,
    )
    capturing = types.SimpleNamespace(on=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing.on)
    mk = mods.runtime.SgMegakernel([object()] * 62, tp_rank=3, local_rank=3, comm=None)
    mk.kernels = types.SimpleNamespace(ws=types.SimpleNamespace(plan_pos=0))
    builds = []

    def build(sg_md, pos32, spec):
        builds.append(sg_md)
        return {"md": sg_md}

    mk._build = build
    batch = types.SimpleNamespace(forward_mode=Mode("TARGET_VERIFY"), batch_size=1)
    positions = torch.arange(1000, 1000 + ROWS, dtype=torch.int64)
    stream = torch.zeros(ROWS, HIDDEN, dtype=torch.float32)
    x = torch.zeros(ROWS, HIDDEN, dtype=torch.bfloat16)
    return types.SimpleNamespace(
        mods=mods,
        mk=mk,
        backend=backend,
        md=md,
        builds=builds,
        capturing=capturing,
        args=[batch, positions, stream, x],
    )


def test_mapping(mods):
    runtime = mods.runtime
    m = runtime.SgMegakernel(
        [object()] * 62, tp_rank=5, local_rank=1, comm=None
    ).mapping
    assert (m.tp_rank, m.local_rank, m.tp_size, m.moe_ep_size, m.pp_size) == (
        5,
        1,
        RANKS,
        RANKS,
        1,
    )
    assert runtime.MODE.endswith("_lm2_sg_s4") and not hasattr(runtime, "CHECK_MODE")


def test_bind_once(env):
    mk = env.mk
    assert mk.begin_sg(*env.args) and mk.last_refusal == ""
    (sg_md,) = env.builds
    assert (
        sg_md.kv_lens_cuda_runtime is env.md.cache_seqlens_int32
        and sg_md.pool == "pool"
    )
    assert (
        sg_md.page_table.shape == (1, 4)
        and sg_md.swa_page_table.data_ptr() == env.md.swa_page_table.data_ptr()
    )
    assert mk.current == {"md": sg_md}
    assert mk.positions32.dtype == torch.int32 and mk.positions32.tolist() == list(
        range(1000, 1000 + ROWS)
    )
    env.args[1].add_(8)  # the next step's positions, same buffer
    env.capturing.on = True  # a capture reuses the warm-ups' binding
    assert mk.begin_sg(*env.args) and len(env.builds) == 1
    assert mk.positions32.tolist() == list(range(1008, 1008 + ROWS))


def test_taps_off_by_default(env):
    specs = []
    env.mk._build = lambda sg_md, pos32, spec: specs.append(spec) or {"md": sg_md}
    assert env.mk.begin_sg(*env.args) and specs == [None] and env.mk.taps == {}


def test_taps(env):
    mk = env.mk
    mk.kernels.ws.arena = torch.empty(1)
    specs = []
    mk._build = lambda sg_md, pos32, spec: specs.append(spec) or {"md": sg_md}
    assert mk.enable_taps() == [1, 16, 30, 44, 59]
    assert mk.tap_buf.shape == (ROWS, 5 * HIDDEN)
    assert mk.tap_buf.dtype == torch.bfloat16
    mk.tap_buf[:, HIDDEN : 2 * HIDDEN] = 1.0
    assert mk.tap(16).shape == (ROWS, HIDDEN) and bool((mk.tap(16) == 1).all())
    assert not bool((mk.tap(1) == 1).any()) and not bool((mk.tap(30) == 1).any())
    assert mk.tap(59).data_ptr() == mk.tap_buf.data_ptr() + 4 * HIDDEN * 2
    assert mk.begin_sg(*env.args)
    (spec,) = specs  # the vendored _build's capture: cap_buf[:8, idx * 8192 : + 8192]
    assert spec.captured_hidden_states is mk.tap_buf
    assert spec._layer_to_idx == {1: 0, 16: 1, 30: 2, 44: 3, 59: 4}


@pytest.mark.parametrize(
    "change,reason",
    [
        (lambda e: setattr(e.mk.kernels.ws, "plan_pos", 3), "copy plan"),
        (lambda e: setattr(e.args[0], "forward_mode", Mode("EXTEND")), "EXTEND batch"),
        (lambda e: setattr(e.args[0], "batch_size", 2), "batch of 2"),
        (lambda e: e.args.__setitem__(2, torch.zeros(16, HIDDEN)), "stream (16, 8192)"),
        (lambda e: e.args.__setitem__(3, torch.zeros(ROWS, HIDDEN)), "bf16"),
        (
            lambda e: setattr(e.backend, "forward_metadata", metadata()),
            "verify graph's metadata",
        ),
        (lambda e: setattr(e.md, "is_ragged_verify", True), "ragged True"),
        (lambda e: setattr(e.md, "swa_page_table", None), "SWA page table False"),
        (lambda e: setattr(e.backend, "page_size", 64), "page size 64"),
        (lambda e: setattr(e.capturing, "on", True), "inside a capture"),
    ],
)
def test_refused(env, change, reason):
    change(env)
    assert not env.mk.begin_sg(*env.args)
    assert reason in env.mk.last_refusal and env.mk.current is None and env.builds == []


def test_backend_type(env, monkeypatch):
    other = types.SimpleNamespace(forward_metadata=env.md)
    monkeypatch.setattr(
        sys.modules["sglang.srt.model_executor.forward_context"],
        "get_attn_backend",
        lambda: other,
    )
    assert (
        not env.mk.begin_sg(*env.args)
        and "attention backend SimpleNamespace" in env.mk.last_refusal
    )


def test_binding_limit(env):
    # A new positions buffer each time: a new binding. Bindings are keyed by buffer address, so every buffer stays
    # alive: a freed buffer's address can come back for the next one and match an earlier binding.
    held = []
    for _ in range(4):
        held.append(torch.arange(ROWS, dtype=torch.int64))
        env.args[1] = held[-1]
        assert env.mk.begin_sg(*env.args)
    held.append(torch.arange(ROWS, dtype=torch.int64))
    env.args[1] = held[-1]
    assert not env.mk.begin_sg(*env.args) and "binding limit" in env.mk.last_refusal
    assert env.mk.refused_bindings == 1 and len(env.builds) == 4


def test_run_layer(env):
    mk, launches = env.mk, []
    mk.kernels.run_swa = lambda blocks, x, res, pdl: launches.append(
        ("swa", blocks, x, res)
    )
    mk.kernels.run_full = lambda blocks, x, res, pdl: launches.append(
        ("full", blocks, x, res)
    )
    mk.sliding = [i % 4 != 3 for i in range(62)]
    mk.x_out = [f"x{p}" for p in range(60)]
    mk.res_out = [f"res{p}" for p in range(60)]
    assert mk.begin_sg(*env.args)
    mk.current = {i: f"blocks{i}" for i in range(1, 61)}
    x, res = torch.zeros(2), torch.ones(2)
    assert mk.run_layer(1, x, res) == ("res0", "x0")
    assert mk.run_layer(3, x, res) == ("res2", "x2")
    assert [(kind, blocks) for kind, blocks, _, _ in launches] == [
        ("swa", "blocks1"),
        ("full", "blocks3"),
    ]
    assert launches[0][2] is x and launches[0][3] is res
    assert mk.current is not None and mk.forwards == 0
    mk.run_layer(60, x, res)
    assert mk.current is None and mk.forwards == 1


def test_layer_kv(env, monkeypatch):
    maps = []
    kv = env.mods.kv
    monkeypatch.setattr(
        kv,
        "tensor_maps",
        lambda lib, k, v, swizzle64: maps.append(swizzle64) or torch.zeros(256),
    )
    mk = env.mk
    mk.kernels.lib = None
    mk.sliding = [i % 4 != 3 for i in range(62)]
    bufs = {
        i: (
            torch.zeros(256, 2, 64, dtype=torch.uint8),
            torch.zeros(256, 2, 64, dtype=torch.uint8),
        )
        for i in (1, 3)
    }
    pool = types.SimpleNamespace(
        layers_mapping={1: (1, True), 3: (0, False)},
        get_key_buffer=lambda i: bufs[i][0],
        get_value_buffer=lambda i: bufs[i][1],
    )
    md = types.SimpleNamespace(
        pool=pool, page_table=torch.zeros(1, 4, dtype=torch.int32)
    )
    md.swa_page_table = torch.zeros(1, 4, dtype=torch.int32)
    swa, full = mk._layer_kv(1, md), mk._layer_kv(3, md)
    assert swa.fields()["AhBlockTable"] == md.swa_page_table.data_ptr()
    assert full.fields()["FaTable"] == md.page_table.data_ptr() and maps == [
        False,
        True,
    ]
    md2 = types.SimpleNamespace(
        pool=pool, page_table=torch.zeros(1, 8, dtype=torch.int32)
    )
    md2.swa_page_table = torch.zeros(1, 8, dtype=torch.int32)
    assert (
        mk._layer_kv(1, md2) is swa
        and swa.table is md2.swa_page_table
        and len(maps) == 2
    )  # maps kept
    pool.layers_mapping[1] = (1, False)
    with pytest.raises(AssertionError):
        mk._layer_kv(1, md)


# ---- SGLang's KV buffers as the kernel's fields (kv) and the TP group (comm) ----
class FakeFn:
    def __init__(self, fn):
        self.fn, self.restype, self.argtypes = fn, None, None

    def __call__(self, *args):
        return self.fn(*args)


def test_check_build(mods):
    lib = types.SimpleNamespace(
        mode="m", lib=types.SimpleNamespace(msoMkSgKv=FakeFn(lambda: 128))
    )
    mods.kv.check_build(lib)
    lib.lib.msoMkSgKv = FakeFn(lambda: 0)  # a build without MSO_MK_SG_KV
    with pytest.raises(RuntimeError, match="page 0"):
        mods.kv.check_build(lib)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float8_e4m3fn])
def test_check_buffer_accepts_sglang_layout(mods, dtype):
    mods.kv.check_buffer(torch.zeros(3 * 128, KVH, 64, dtype=dtype))


@pytest.mark.parametrize(
    "buf",
    [
        torch.zeros(256, KVH * 64, dtype=torch.uint8),  # flattened rows
        torch.zeros(200, KVH, 64, dtype=torch.uint8),  # not whole pages
        torch.zeros(256, KVH, 64, dtype=torch.bfloat16),  # BF16 cache
        torch.zeros(256, KVH, 128, dtype=torch.uint8)[:, :, :64],  # strided
    ],
)
def test_check_buffer_rejects(mods, buf):
    with pytest.raises(AssertionError):
        mods.kv.check_buffer(buf)


def test_placeholder(mods):
    pool, table = mods.kv.placeholder(torch.device("cpu"))
    assert pool.shape == (1, KVH, 32, 64) and pool.dtype == torch.float8_e4m3fn
    assert table.shape == (2, 1) and table.dtype == torch.int32


def test_tensor_map_calls(mods):
    calls = []

    def encode(ptr, slots, out, swizzle):
        calls.append((ptr, slots, swizzle))
        return 0

    lib = types.SimpleNamespace(
        lib=types.SimpleNamespace(msoMkSgKvTensorMap=FakeFn(encode))
    )
    k, v = (
        torch.zeros(256, KVH, 64, dtype=torch.uint8),
        torch.zeros(256, KVH, 64, dtype=torch.uint8),
    )
    try:
        mods.kv.tensor_maps(lib, k, v, swizzle64=True)
    except (
        AssertionError
    ):  # the 128-B alignment of the device copy: CPU allocations may be 64-B aligned
        pass
    assert calls == [(k.data_ptr(), 256, 1), (v.data_ptr(), 256, 1)]


def test_layer_kv_fields(mods, monkeypatch):
    kv = mods.kv
    monkeypatch.setattr(
        kv,
        "tensor_maps",
        lambda lib, k, v, swizzle64: torch.zeros(256, dtype=torch.uint8),
    )
    k, v = (
        torch.zeros(256, KVH, 64, dtype=torch.uint8),
        torch.zeros(256, KVH, 64, dtype=torch.uint8),
    )
    table = torch.zeros(1, 4, dtype=torch.int32)
    swa = kv.LayerKv(None, k, v, table, sliding=True).fields()
    assert swa == dict(
        AhPool=k.data_ptr(),
        AhVPool=v.data_ptr(),
        AhBlockTable=table.data_ptr(),
        AhBtStride=0,
        AhTmap=swa["AhTmap"],
    )
    full = kv.LayerKv(None, k, v, table, sliding=False).fields()
    assert (
        set(full) == {"FaPool", "FaVPool", "FaTable", "FaTableStride", "FaTmap"}
        and full["FaTableStride"] == 0
    )
    with pytest.raises(AssertionError):
        kv.LayerKv(None, k, v, torch.zeros(1, 4, dtype=torch.int64), sliding=True)


@pytest.fixture(scope="module")
def group():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield dist.group.WORLD
    dist.destroy_process_group()


def test_tp_comm(mods, group):
    comm = mods.comm
    c = comm.TpComm(group)
    assert (c.Get_size(), c.Get_rank()) == (1, 0)
    assert c.allgather(("mode", 3)) == [("mode", 3)]
    c.Barrier()
    comm._agree(c, "", "nothing")
    with pytest.raises(RuntimeError, match=r"x failed on ranks \[0\]"):
        comm._agree(c, "out of memory", "x")


def test_mc_view(mods):
    buf = object.__new__(mods.comm.SymmMcastBuffer)
    buf.nbytes, buf.mc_ptr = 4096, 0xABC000
    assert buf.get_mc_buffer((1024,), torch.float32, 0).data_ptr() == 0xABC000
    with pytest.raises(AssertionError):
        buf.get_mc_buffer((1025,), torch.float32, 0)


def test_expert_relocation_goes_through_sglang(mods, monkeypatch):
    """The window stacks take SGLang's experts through SGLang's own relocation (``relocate_local_experts``, which
    re-aliases the MegaMoE views) and its MegaMoE rebind; this package moves no parameter storage itself."""
    rwp = importlib.import_module(f"{VERIFY_MK}.rwp")
    calls = []
    _stub(
        monkeypatch,
        "sglang.srt.layers.muse_spark.muse_spark_megamoe",
        rebind_megamoe_shared_weights=lambda layer: calls.append(("rebind", layer)),
    )
    stacks = {"gate_up_proj": torch.zeros(3, 4)}
    ex = types.SimpleNamespace(
        relocate_local_experts=lambda st: calls.append(("relocate", st))
    )
    rwp.relocate_experts(ex, stacks)
    rwp.rebind_megamoe(ex)
    assert calls == [("relocate", stacks), ("rebind", ex)]
    facades = importlib.import_module(f"{VERIFY_MK}.facades")
    source = Path(facades.__file__).read_text()
    assert ".data =" not in source and "_megamoe_weights_built" not in source


# ---- the vendored TensorRT-LLM files (sm103/README.md) ----
#: TensorRT-LLM's kernels/{megakernel,replicated_experts} files in the copy: all 39 but the four verify_mk never
#: imports (megakernel/check.py; replicated_experts/hot_census.py, hot_replicas.py, ring_buddy.py)
COPIED = 35
MODIFIED = {
    "megakernel/library.py",
    "megakernel/serving.py",
    "megakernel/msoMegakernel.cu",
    "megakernel/stages/attnHalf.cuh",
    "megakernel/stages/fullAttention.cuh",
    # GB300: the plans at 212 CTAs, folded onto the build's (fold.py)
    "megakernel/schedule.py",
    "megakernel/layer_mk.py",
    "megakernel/attn_half.py",
    "megakernel/full_half.py",
    "megakernel/qkv.py",
    # verify_mk tp16: the TEP group as MSO_MK_RANKS (geometry.py)
    "megakernel/experts.py",
    "megakernel/moe_hops.py",
    "megakernel/rl.py",
    "megakernel/schedule_attn.py",
    "megakernel/schedule_fa.py",
    "megakernel/schedule_moe_hops.py",
    "megakernel/full_attention.py",
    "megakernel/stages/experts_defs.cuh",
    "megakernel/stages/experts.cuh",
    "megakernel/stages/fullAttentionConfig.cuh",
    "megakernel/stages/moe_hops.cuh",
    "megakernel/stages/moe_hops_layout.cuh",
}
#: sgl-nvidia-mega's own files in the vendored tree (not from TensorRT-LLM)
ADDED = {"megakernel/fold.py", "megakernel/geometry.py"}


def test_vendored_files_name_their_origin():
    files = sorted(
        p
        for p in VENDOR.rglob("*")
        if p.suffix in (".py", ".cu", ".cuh")
        and p.parent != VENDOR
        and "__pycache__" not in p.parts
    )
    assert len(files) == COPIED + len(ADDED)
    for path in files:
        rel = path.relative_to(VENDOR).as_posix()
        head = path.read_text().split("\n")[:30]
        text = " ".join(line.lstrip("#/ ") for line in head)
        if rel in ADDED:
            assert (
                "a new file, not from TensorRT-LLM" in text and "at commit" not in text
            ), rel
            continue
        assert (
            f"kernels/{rel} at commit ab93b785a476f01d2f1e1907c930780fc6d7832e" in text
        ), rel
        assert ("Modified by NVIDIA" in text) == (rel in MODIFIED), rel
    assert (
        (VENDOR / "LICENSE.tensorrt_llm")
        .read_text()
        .startswith("Copyright (c) 2011-2026 NVIDIA CORPORATION")
    )


# ---- the component loader: verify_mk is the sm103 set, registered on sm_103 only ----


def test_verify_mk_is_the_sm103_set():
    components = importlib.import_module(COMPONENTS)
    assert components.SM103 == frozenset(
        {
            "verify_mk",
            "selector_proj_overlap",
        }
    )
    assert "verify_mk" in components.COMPONENTS
    assert COMPONENT_ISAS["sm103"] == frozenset({"sm_103"})
    assert components.ARCH_SETS["sm103"][1] == "sgl_nvidia_mega.muse_spark.sm103"
    here = Path(components.__file__).resolve().parents[1]
    assert (here / "sm103" / "verify_mk" / "__init__.py").is_file()
    assert not (here / "components" / "verify_mk.py").exists()


@pytest.mark.parametrize(
    "capability, admitted", [((10, 3), True), ((10, 7), False), (None, False)]
)
def test_sm103_set_registers_only_on_its_architecture(
    monkeypatch, capability, admitted
):
    components = importlib.import_module(COMPONENTS)
    monkeypatch.setattr(components, "_capability", lambda: capability)
    reason = components._set_refusal("sm103")
    if admitted:
        assert reason is None
    else:
        assert reason is not None and "sm_103" in reason


@pytest.fixture
def lone_loader(monkeypatch, tmp_path):
    """The component loader with verify_mk as its only component (the one-time SGLang setup done) and the sm103 set's
    package replaced by ``_sm103_test_pkg`` (written by each test), recording what it reports."""
    components = importlib.import_module(COMPONENTS)
    bed = importlib.import_module(f"{COMPONENTS}.bed")
    reports = []
    monkeypatch.setattr(
        bed,
        "report",
        lambda name, engaged, **info: reports.append((name, engaged, info)),
    )
    monkeypatch.setattr(components, "COMPONENTS", ("verify_mk",))
    monkeypatch.setattr(components, "_registered", None)
    monkeypatch.setitem(components._state, "engaged", True)
    monkeypatch.setitem(
        components.ARCH_SETS, "sm103", (components.SM103, "_sm103_test_pkg", "sm103")
    )
    pkg = tmp_path / "_sm103_test_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield components, reports, pkg
    for name in [n for n in sys.modules if n.startswith("_sm103_test_pkg")]:
        del sys.modules[name]


def test_loader_takes_verify_mk_from_sm103_on_gb300(lone_loader, monkeypatch):
    components, reports, pkg = lone_loader
    (pkg / "verify_mk.py").write_text("def register():\n    return True\n")
    monkeypatch.setattr(components, "_capability", lambda: (10, 3))
    assert components.register_hooks() == {"verify_mk": True}
    assert reports == []  # the one architecture set is admitted


@pytest.mark.parametrize("capability", [None])
def test_loader_leaves_verify_mk_off_elsewhere(lone_loader, monkeypatch, capability):
    # not imported at all: an import would fail here
    components, reports, pkg = lone_loader
    (pkg / "verify_mk.py").write_text("raise AssertionError('imported')\n")
    monkeypatch.setattr(components, "_capability", lambda: capability)
    assert components.register_hooks() == {"verify_mk": False}
    refused = {name: info["reason"] for name, engaged, info in reports if not engaged}
    assert "sm_103" in refused["sm103"] and "verify_mk" not in refused


def test_loader_runs_the_rubin_loader_on_sm107(lone_loader, monkeypatch):
    # Rubin runs the Rubin line's loader instead: no slot hook (verify_mk is not imported: an import would fail here),
    # no msfp plugin
    from sgl_nvidia_mega.muse_spark.sm103 import msfp

    components, reports, pkg = lone_loader
    (pkg / "verify_mk.py").write_text("raise AssertionError('imported')\n")
    monkeypatch.setattr(components, "_capability", lambda: (10, 7))
    monkeypatch.setattr(components, "_register_all_sm107", lambda: {"rubin": True})
    monkeypatch.setattr(
        msfp, "register_all", lambda: pytest.fail("msfp registered on sm_107")
    )
    assert components.register_all() == {"rubin": True}
    assert reports == []


def test_loader_reports_an_installed_folder_that_fails(lone_loader, monkeypatch):
    # an installed package that fails on import is a failure, reported as such
    components, reports, pkg = lone_loader
    (pkg / "verify_mk.py").write_text("import _sm103_test_missing_dependency\n")
    monkeypatch.setattr(components, "_capability", lambda: (10, 3))
    assert components.register_hooks() == {"verify_mk": False}
    ((name, engaged, info),) = [r for r in reports if r[0] == "verify_mk"]
    assert (name, engaged) == ("verify_mk", False)
    assert info["reason"] == (
        "registration failed: ModuleNotFoundError: "
        "No module named '_sm103_test_missing_dependency'"
    )
