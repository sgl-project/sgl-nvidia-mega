# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fake pieces of SGLang's MiniMax M3.1 MoE for the CPU checks of the MoE slots
(test_minimax_m31_moe_lowbatch_slot.py, test_minimax_m31_moe_nofill_slot.py).

SGLang's own MoE code runs on them: MiniMaxM3MoE.forward_normal, the experts'
deferred-finalize path, the compressed-tensors method, MiniMaxM3Nvfp4MoE's
apply_weights, the runner and fused_experts_none_to_flashinfer_trtllm_fp4 are SGLang's;
the shared expert, router, top-k and dispatcher record their calls; FlashInfer is a CPU
fake whose per-token quantize host code mirrors FlashInfer 0.7.4 and whose kernels
compute deterministic bytes from all their inputs.
"""

import contextlib
import enum
import importlib.machinery
import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

# The quantization package before the MoE runner module (the gate imports it): the
# reverse order is a circular import on CUDA.
pytest.importorskip("sglang.srt.layers.quantization.minimax_m3_nvfp4")

# isort: off
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE  # noqa: E402
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm as fit  # noqa: E402

# isort: on
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE  # noqa: E402
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner  # noqa: E402
from sglang.srt.layers.moe.token_dispatcher.standard import (  # noqa: E402
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput  # noqa: E402
from sglang.srt.layers.moe.utils import MoeA2ABackend  # noqa: E402
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E402
    CompressedTensorsFusedMoEMethod,
)
from sglang.srt.models import minimax_m3 as m3  # noqa: E402
from sglang.srt.models.minimax_m3 import (  # noqa: E402
    MiniMaxM3MoE,
)

H, E, I, TOP_K = 64, 8, 32, 4  # noqa: E741
ENVS = (
    "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
    "FLASHINFER_NVFP4_4OVER6",
    "FLASHINFER_NVFP4_4OVER6_E4M3_USE_256",
)


class Trace:
    def __init__(self):
        self.calls = []

    def add(self, *call):
        self.calls.append(call)


class Stream:
    def __init__(self, name, trace):
        self.name, self.trace = name, trace

    def wait_stream(self, other):
        self.trace.add("wait_stream", self.name, other.name)

    def record_event(self):
        self.trace.add("record_event", self.name)
        return self.name

    def wait_event(self, event):
        self.trace.add("wait_event", self.name, event)


class Streams:
    """torch.cuda's current stream and stream context, on CPU."""

    def __init__(self, trace):
        self.trace = trace
        self.main, self.alt = Stream("main", trace), Stream("alt", trace)
        self.current = self.main

    def current_stream(self, device=None):
        return self.current

    @contextlib.contextmanager
    def stream(self, s):
        self.trace.add("enter", s.name)
        prev, self.current = self.current, s
        try:
            yield
        finally:
            self.current = prev
            self.trace.add("leave", s.name)


# ------------------------------------------------------------------ fake FlashInfer


class SfLayout(enum.IntEnum):
    layout_128x4 = 0
    layout_8x4 = 1
    layout_linear = 2


class ActivationType(enum.IntEnum):
    Gelu = 0
    Relu = 1
    Silu = 2
    Swiglu = 3
    Geglu = 4
    Relu2 = 6
    Situ = 10


def _module(name, *, package=False, **attrs):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=package)
    if package:
        mod.__path__ = []
    mod.__dict__.update(attrs)
    return mod


def _unexpected(*args, **kwargs):
    raise AssertionError("the routed chain must not reach this FlashInfer entry")


# FlashInfer's "argument not given" marker for nvfp4_4over6 (read the environment)
_UNSET = object()


class FakeFlashInfer:
    """FlashInfer's entry points the routed chain reaches. The host code of
    nvfp4_quantize's per-token CuTe-DSL path is FlashInfer 0.7.4's; the kernels write
    deterministic bytes from every input and the key's numerics flags (PDL, the CTA
    width and the grid, as in FlashInfer's kernel, change no byte)."""

    SMS = 148

    def __init__(self, trace, streams, *, pdl=True):
        self.trace, self.streams = trace, streams
        self.compiled, self.launches, self.moe_calls = [], [], []
        self.nq = _module(
            "flashinfer.quantization.kernels.nvfp4_quantize",
            SF_LAYOUT_LINEAR=2,
            _env_flag_enabled=lambda name: os.environ.get(name) == "1",
            resolve_nvfp4_4over6=self._resolve_4over6,
            _per_token_cta_threads=self._cta_threads,
            _get_compiled_kernel_nvfp4_per_token=self._compile,
            nvfp4_quantize_per_token_cute_dsl=self._per_token_cute_dsl,
            get_device_sm_count=lambda device: self.SMS,
            _MAX_THREADS_PER_BLOCK=1024,
        )
        kernels = _module(
            "flashinfer.quantization.kernels", package=True, nvfp4_quantize=self.nq
        )
        quantization = _module("flashinfer.quantization", package=True, kernels=kernels)
        self.utils = _module("flashinfer.utils", device_support_pdl=lambda device: pdl)
        core = _module("flashinfer.fused_moe.core", ActivationType=ActivationType)
        fused_moe = _module(
            "flashinfer.fused_moe",
            package=True,
            core=core,
            trtllm_fp4_block_scale_routed_moe=self._routed_moe,
            trtllm_fp4_block_scale_moe=_unexpected,
        )
        root = _module(
            "flashinfer",
            package=True,
            SfLayout=SfLayout,
            nvfp4_quantize=self._nvfp4_quantize,
            utils=self.utils,
            quantization=quantization,
            fused_moe=fused_moe,
        )
        mods = (root, self.utils, quantization, kernels, self.nq, fused_moe, core)
        self.modules = {m.__name__: m for m in mods}

    def installed(self):
        return patch.dict(sys.modules, self.modules)

    @staticmethod
    def _resolve_4over6(setting=_UNSET):
        """resolve_nvfp4_4over6: omitted reads the environment, a config is itself."""
        if setting is not _UNSET:
            return setting
        if os.environ.get("FLASHINFER_NVFP4_4OVER6") != "1":
            return None
        use_256 = os.environ.get("FLASHINFER_NVFP4_4OVER6_E4M3_USE_256") == "1"
        return ("4over6", 256 if use_256 else 448, "MAE", False)

    @staticmethod
    def _cta_threads(k, m):
        """_per_token_cta_threads: the CTA width for a row of k elements (few rows)."""
        blocks = k // 16
        threads = min(128, max(1, (blocks + 31) // 32) * 32)
        while threads < 512 and threads < blocks:
            threads *= 2
        return threads

    def _compile(
        self,
        dtype_key,
        K,
        sf_layout=0,
        enable_pdl=False,
        disable_fp4_quant_fast_math=False,
        nvfp4_4over6_config=None,
        fold_out_scale=False,
        threads=None,
        has_valid_rows=False,
        rows_per_group=0,
        sf_rows_per_group=0,
    ):
        key = tuple(v for name, v in locals().items() if name != "self")
        self.compiled.append(key)

        def launch(x, fp4, sf, pts, m, padded_m, gsi, out_scale, num_blocks, *rows):
            self.trace.add("quant_kernel", self.streams.current.name, key, m)
            self.launches.append(
                dict(key=key, x=x, fp4=fp4, sf=sf, pts=pts, m=m, gsi=gsi)
                | dict(padded_m=padded_m, num_blocks=num_blocks, rows=rows)
            )
            xf = x.float()
            bias = 2 * disable_fp4_quant_fast_math
            bias += 0 if nvfp4_4over6_config is None else nvfp4_4over6_config[1]
            pts.copy_(xf.abs().amax(1) * gsi[0])
            fp4.copy_(
                ((xf[:, ::2] * 4).round() + bias).long().remainder(256).to(torch.uint8)
            )
            blocks = xf.reshape(m, K // 16, 16).abs().amax(-1)
            sf.copy_(
                ((blocks * 8).round() + bias)
                .long()
                .remainder(256)
                .to(torch.uint8)
                .reshape(-1)
            )

        return launch

    def _per_token_cute_dsl(
        self, input, global_scale_inv, sf_layout=0, enable_pdl=None, nvfp4_4over6=_UNSET
    ):
        """nvfp4_quantize_per_token_cute_dsl of FlashInfer 0.7.4 as SGLang's call
        reaches it (the linear layout, every row, no folded output scale), on CPU."""
        nq = self.nq
        assert sf_layout == nq.SF_LAYOUT_LINEAR
        if enable_pdl is not False:
            enable_pdl = self.utils.device_support_pdl(input.device)
        input = input.contiguous()
        m, k = input.shape
        gsi = global_scale_inv.float().reshape(1).contiguous()
        threads = nq._per_token_cta_threads(k, m)
        sms = nq.get_device_sm_count(input.device)
        kernel_fn = nq._get_compiled_kernel_nvfp4_per_token(
            {torch.float16: "float16", torch.bfloat16: "bfloat16"}[input.dtype],
            k,
            sf_layout,
            enable_pdl,
            nq._env_flag_enabled("FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH"),
            nq.resolve_nvfp4_4over6(nvfp4_4over6),
            False,
            threads,
            False,
            0,
            0,
        )
        fp4_output = torch.empty(m, k // 2, dtype=torch.uint8)
        scale_output = torch.empty(m * (k // 16), dtype=torch.uint8)
        per_token_scale = torch.empty(m, dtype=torch.float32)
        num_blocks = min(m, sms * (nq._MAX_THREADS_PER_BLOCK // threads))
        kernel_fn(
            input,
            fp4_output,
            scale_output,
            per_token_scale,
            m,
            m,
            gsi,
            gsi,
            num_blocks,
            None,
            None,
        )
        return fp4_output, scale_output.reshape(m, k // 16), per_token_scale

    def _nvfp4_quantize(
        self,
        a,
        a_global_sf,
        sfLayout=SfLayout.layout_128x4,
        backend="cuda",
        per_token_activation=False,
        nvfp4_4over6=_UNSET,
    ):
        self.trace.add("nvfp4_quantize", self.streams.current.name)
        assert per_token_activation and backend == "cute-dsl"
        assert sfLayout == SfLayout.layout_linear
        return self.nq.nvfp4_quantize_per_token_cute_dsl(
            a,
            a_global_sf,
            sf_layout=self.nq.SF_LAYOUT_LINEAR,
            nvfp4_4over6=self.nq.resolve_nvfp4_4over6(nvfp4_4over6),
        )

    def _routed_moe(self, **kw):
        self.trace.add("routed_moe", self.streams.current.name)
        self.moe_calls.append(kw)
        ids, weights = kw["topk_ids"]
        hs, sf, pts = (
            kw["hidden_states"],
            kw["hidden_states_scale"],
            kw["per_token_scale"],
        )
        m, top_k = ids.shape
        rows = hs.float().repeat_interleave(2, 1)
        rows = (rows + sf.view(torch.uint8).float().repeat_interleave(16, 1)) * pts[
            :, None
        ]
        w = kw["gemm1_weights"].float().mean() + kw["gemm2_weights"].float().mean()
        w = w + kw["output1_scale_scalar"].sum() + kw["gemm1_clamp_limit"].sum()
        gemm2 = rows.repeat_interleave(top_k, 0) + ids.reshape(-1, 1).float() + w
        idx = torch.arange(m * top_k, dtype=torch.int32).flip(0)
        return [gemm2.to(torch.bfloat16), weights, idx]


# ------------------------------------------------------------ fake MoE pieces


class Shared(torch.nn.Module):
    def __init__(self, trace, streams):
        super().__init__()
        self.trace, self.streams = trace, streams

    def forward(self, x):
        self.trace.add("shared", self.streams.current.name, tuple(x.shape))
        return x * 0.25 + 1


class TopK(torch.nn.Module):
    def __init__(self, trace, streams):
        super().__init__()
        self.trace, self.streams = trace, streams

    def forward(self, x, router_logits):
        self.trace.add("topk", self.streams.current.name)
        weights, ids = router_logits.topk(TOP_K, dim=-1)
        return StandardTopKOutput(
            topk_weights=weights.softmax(-1) * 2,
            topk_ids=ids.to(torch.int32),
            router_logits=router_logits,
        )


class Dispatcher:
    def __init__(self, trace, streams):
        self.trace, self.streams = trace, streams

    def dispatch(self, hidden_states, topk_output):
        self.trace.add("dispatch", self.streams.current.name)
        return StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=None,
            topk_output=topk_output,
        )

    def combine(self, combine_input):
        self.trace.add("combine", self.streams.current.name)
        (hidden_states,) = combine_input
        return hidden_states


class Scheme(MiniMaxM3Nvfp4MoE):
    """MiniMaxM3Nvfp4MoE on the TRT-LLM routed runner, without its platform checks."""

    def __init__(self, runner):
        self.use_marlin, self.use_flashinfer_trtllm = False, True
        self.use_mega_moe_prefill = False
        self.requantizes_experts = False
        self.runner = runner


class Experts(FusedMoE):
    """A FusedMoE as MiniMaxM3Nvfp4MoE's TRT-LLM processing leaves it (no
    FusedMoE.__init__)."""

    def __init__(self, trace, streams, *, seed=0, weight_hidden=H):
        torch.nn.Module.__init__(self)
        g = torch.Generator().manual_seed(seed)

        def p(t):
            return torch.nn.Parameter(t, requires_grad=False)

        def u8(*shape):
            return torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)

        self.w13_weight = p(u8(E, 2 * I, weight_hidden // 2))
        self.w2_weight = p(u8(E, weight_hidden, I // 2))
        self.w13_weight_scale = p(
            torch.rand(E, 2 * I, weight_hidden // 16, generator=g).to(
                torch.float8_e4m3fn
            )
        )
        self.w2_weight_scale = p(
            torch.rand(E, weight_hidden, I // 16, generator=g).to(torch.float8_e4m3fn)
        )
        for name in ("g1_scale_c", "g1_alphas", "g2_alphas", "w13_input_scale_quant"):
            setattr(self, name, p(torch.rand(E, generator=g)))
        self.gemm1_alpha = torch.rand(E, generator=g) + 1
        self.gemm1_beta = torch.rand(E, generator=g)
        self.gemm1_clamp_limit = torch.rand(E, generator=g) * 7
        self.num_experts = self.num_local_experts = E
        self.moe_ep_size, self.moe_ep_rank = 1, 0
        self.hidden_size = H
        self.intermediate_size_per_partition = I
        self.routing_method_type = None
        self.supports_deferred_finalize = True
        self.moe_runner_config = MoeRunnerConfig(
            num_experts=E,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size_per_partition=I,
            top_k=TOP_K,
            activation="silu",
            is_gated=True,
            gemm1_alpha=1.702,
            gemm1_beta=1.0,
            gemm1_clamp_limit=7.0,
            layer=self,
        )
        runner = object.__new__(MoeRunner)
        runner.config = self.moe_runner_config
        runner.fused_func = fit.fused_experts_none_to_flashinfer_trtllm_routed
        runner.lora_enabled = False
        self.quant_method = CompressedTensorsFusedMoEMethod(None)
        self.scheme = Scheme(runner)
        self.dispatcher = Dispatcher(trace, streams)


class Moe(MiniMaxM3MoE):
    """A MiniMaxM3MoE (no MiniMaxM3MoE.__init__): SGLang's forward over fakes."""

    def __init__(
        self, trace, streams, *, alt=True, overlap=False, seed=0, **experts_kw
    ):
        torch.nn.Module.__init__(self)
        self.trace, self.streams = trace, streams
        self.alt_stream = streams.alt if alt else None
        self.moe_a2a_backend = MoeA2ABackend.NONE
        self.num_fused_shared_experts = 0
        self.shared_experts = Shared(trace, streams)
        self.experts = Experts(trace, streams, seed=seed, **experts_kw)
        self.topk = TopK(trace, streams)
        self.supports_deferred_finalize = True
        self.router_quant_overlap = overlap
        g = torch.Generator().manual_seed(seed + 1)
        self.router = torch.randn(H, E, generator=g)

    def _compute_router_logits(self, x):
        self.trace.add("router", self.streams.current.name)
        return x.float() @ self.router


class Dense(torch.nn.Module):
    def forward(self, x, forward_batch=None):
        return x + 1


def fake_model(trace, streams, *, layers=4, dense=1, **moe_kw):
    mods = [
        SimpleNamespace(
            layer_id=i,
            is_layer_sparse=i >= dense,
            mlp=Moe(trace, streams, seed=i, **moe_kw) if i >= dense else Dense(),
        )
        for i in range(layers)
    ]
    return SimpleNamespace(
        model=SimpleNamespace(layers=mods, start_layer=0, end_layer=layers)
    )


def rows(m, seed=0, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(m, H, generator=g) * 3).to(dtype)


@contextlib.contextmanager
def runtime(streams, *, capturing=True, defer=True, env=None):
    """The queries SGLang's MoE and the slot both make, faked alike; ``env`` the only
    FlashInfer NVFP4 variables set."""
    environ = {k: v for k, v in os.environ.items() if k not in ENVS}
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.dict(os.environ, {**environ, **(env or {})}, clear=True)
        )
        for target, name, value in (
            (m3, "get_is_capture_mode", lambda: capturing),
            (m3, "is_in_breakable_cuda_graph", lambda: False),
            (m3, "is_in_tc_piecewise_cuda_graph", lambda: False),
            (torch.Tensor, "record_stream", lambda self, stream: None),
            (
                m3,
                "get_forward",
                lambda: SimpleNamespace(defer_moe_finalize=defer),
            ),
            (fit, "trtllm_moe_enable_pdl", lambda n: n <= 8192),
            (torch.cuda, "current_stream", streams.current_stream),
            (torch.cuda, "stream", streams.stream),
        ):
            stack.enter_context(patch.object(target, name, value))
        yield
