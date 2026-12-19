# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""verify_mk: TensorRT-LLM's Muse Spark decode megakernel on layers 1-60 of the one-request target-verify step.

TensorRT-LLM wrote the kernel for Rubin (sm_107a); this copy builds it for GB300 (sm_103a, ``ARCHS``): one CTA per SM
of its 152, every launch planned for Rubin's 212 CTAs and folded onto them (sm103/README.md).

It is the ``verify_mk`` slot of ``--enable-nvidia-megakernel``: the Muse Spark build installs it when its rule takes the
setup (``runtime/slots.py``, ``install_slot``) and plans the one-request verify width for it, and the layers run the
kernel only in that planned step (``gate.in_step``). The kernel and its host code are TensorRT-LLM's
(``sm103/trtllm_ab93b78``, sm103/README.md); this package runs them on SGLang's model, KV cache and TP group:

* ``facades``: TensorRT-LLM-shaped views of SGLang's decoder layers, and the replicated expert stacks;
* ``comm``: the cross-GPU workspaces on SGLang's TP group (torch symmetric memory with multicast) in place of
  TensorRT-LLM's ``McastGPUBuffer`` and MPI communicator;
* ``kv``: SGLang's paged FP8 KV buffers and page tables as the kernel's TMA maps and parameters;
* ``runtime``: ``SgMegakernel``, TensorRT-LLM's ``ServedMegakernel`` with SGLang's buffers and per-forward decision.

The build calls ``install_slot`` inside SGLang's ``install_megakernel``, after the model and its post-load transforms
load and before the KV cache is sized, so the weight packs come out of the KV budget. ``install``:

1. checks the server (``refusals``: device, parallelism, KV cache, draft width, the model) and builds the layer
   facades, then agrees with every rank: any refusal or error fails the boot on every rank (a setup the rule admitted
   never runs these layers stock);
2. builds the kernels, the workspaces and the weight packs (``runtime.SgMegakernel.prepare``, collective);
3. arms the text model (``_INSTALLED``, this package's state; nothing is written on SGLang's modules).

``register`` adds, with the flag (``register_hooks``), class-level AROUND hooks that pass through for a text model
``install`` did not take:

* ``MuseSpark1xModel.run_layers`` (``_run_layers_around``): on a call from layer 0, decides whether the forward runs the
  kernel (a step the build planned for it, then ``begin_sg``), arms RWP (``rwp.arm``) and counts eager verify
  forwards; on such a forward it runs layer 0 and the layers after the kernel's through SGLang's own loop and layers
  1-60 as the kernel, and returns the DFlash taps in layer order: the kernel writes those of layers 1-60
  (TensorRT-LLM's capture), so no copy kernel runs between two launches;
* ``MuseSpark1xModel.pack_taps`` (``_pack_taps_around``): when every capture of such a forward is a kernel tap, the
  taps' buffer itself, which is their concatenation, so no copy runs before the LM head either;
* ``DecodeCudaGraphRunner.execute`` (``_execute_around``): once installed, rwp's replay entry (``rwp.replay_tick``)
  before each replay and the count of the target-verify forwards that run the kernel after it;
* and RWP's own hooks (``rwp.register``).

The kernel computes layers 1-60 in place of SGLang's decoder layers and reads SGLang's FP8 KV pool through the
trtllm_mha backend's verify-graph metadata; it is TensorRT-LLM's arithmetic, checked against SGLang's by the E2E
accuracy tests.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Callable, Dict, List

import torch

from ...components import bed

# The SGLang names this module reads (test/unit/test_contract.py pins them against the supported SGLang)
SGLANG_READS = {
    "srt/plugins/hook_registry.py": ("HookRegistry", "HookType", "register", "AROUND"),
    "srt/runtime_context.py": ("get_parallel", "get_server_args"),
    "srt/model_executor/runner/__init__.py": ("get_is_capture_mode",),
    "srt/environ.py": ("envs", "SGLANG_USE_HND_KVCACHE"),
    "srt/arg_groups/fields/*.py": (
        "page_size",
        "kv_cache_dtype",
        "speculative_num_draft_tokens",
        "enable_unified_memory",
    ),
    "srt/distributed/parallel_state.py": ("get_tp_group",),
    "srt/models/muse_spark.py": (
        "MuseSpark1xModel",
        "run_layers",
        "run_layers(start)",
        "run_layers(stop)",
        "pack_taps",
        "layers_to_capture",
        "operator_dtype",
        "layers",
    ),
    "srt/model_executor/runner/decode_cuda_graph_runner.py": (
        "DecodeCudaGraphRunner",
        "execute",
    ),
}

logger = logging.getLogger(__name__)

NAME = "verify_mk"
#: rank 0 logs the engagement count every this many target-verify forwards
ENGAGE_EVERY = 200
EXECUTE = "sglang.srt.model_executor.runner.decode_cuda_graph_runner.DecodeCudaGraphRunner.execute"
_MODEL = "sglang.srt.models.muse_spark.MuseSpark1xModel"
RUN_LAYERS = _MODEL + ".run_layers"
PACK_TAPS = _MODEL + ".pack_taps"
LAYERS = 62
DRAFT_TOKENS = 8
#: Compute capability -> (build target, SMs), GB300 only: the kernel launches one CTA per SM, and the build is laid out
#: for that SM count (the vendored ``library.ARCH_CTAS``).
ARCHS = {(10, 3): ("sm_103a", 152)}


def register() -> bool:
    """The hooks register on every GB300 and pass through until the build installs the kernel on this rank (RWP's
    until it installs); the slot itself runs only through the build (``install_slot``), so this returns False."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import rwp

    HookRegistry.register(EXECUTE, _execute_around, HookType.AROUND)
    HookRegistry.register(RUN_LAYERS, _run_layers_around, HookType.AROUND)
    HookRegistry.register(PACK_TAPS, _pack_taps_around, HookType.AROUND)
    rwp.register()
    return False


def install_slot(model: torch.nn.Module):
    """The flag's ``verify_mk`` slot: install the kernel and return it (raises on every rank when it cannot be
    installed: a setup the rule admitted never runs these layers stock)."""
    install(model)
    mk = _INSTALLED[id(_text_model(model))].mk
    mk.__dict__.setdefault("engage", _Engage())
    return mk


def planned_step_ran(mk) -> None:
    """A planned verify step ran the kernel (the build's capture check, ``BuiltMuseSpark.forward``): the one-request
    graph holds it, so its replays count as engaged (``_execute_around``)."""
    from sglang.srt.model_executor.runner import get_is_capture_mode

    if get_is_capture_mode():
        mk.__dict__.setdefault("engage", _Engage()).graph_ok = True


def refusals(lm) -> List[str]:
    """Why this server cannot take the kernel (empty: it can). Host-only and the same on every rank."""
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel, get_server_args

    reasons = []
    cap = tuple(torch.cuda.get_device_capability())
    if cap not in ARCHS:
        reasons.append(
            f"compute capability {cap} (the kernel is built for "
            + " and ".join(target for target, _ in ARCHS.values())
            + ")"
        )
    else:
        target, sms = ARCHS[cap]
        got = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).multi_processor_count
        if got != sms:  # one CTA per SM: the build's plan holds exactly this many
            reasons.append(f"{got} SMs (the {target} build is laid out for {sms})")
    par = get_parallel()
    sizes = dict(
        tp=par.tp_size, ep=par.moe_ep_size, attn_tp=par.attn_tp_size, pp=par.pp_size
    )
    # verify_mk tp16: the build's TEP group is the TP group (geometry.configure at install)
    from ..trtllm_ab93b78.megakernel import geometry

    ranks = int(par.tp_size)
    if ranks not in geometry.RANKS_BUILT:
        reasons.append(
            f"TP{ranks} (the kernel is built for TEP groups of {list(geometry.RANKS_BUILT)})"
        )
    elif sizes != dict(tp=ranks, ep=ranks, attn_tp=ranks, pp=1):
        reasons.append(
            f"parallelism {sizes} (the kernel runs TP{ranks} = EP{ranks}, no attention DP, no PP)"
        )
    elif (
        par.moe_ep_rank != par.tp_rank
    ):  # the own expert window is the TP rank's (facades.fill_expert_stacks)
        reasons.append(f"EP rank {par.moe_ep_rank} on TP rank {par.tp_rank}")
    args = get_server_args()
    page, kv_dtype = (
        getattr(args, "page_size", None),
        str(getattr(args, "kv_cache_dtype", None)),
    )
    if page != 128 or kv_dtype != "fp8_e4m3":
        reasons.append(
            f"KV cache {kv_dtype} with pages of {page} (the kernel reads fp8_e4m3 pages of 128)"
        )
    if getattr(args, "enable_unified_memory", False):
        reasons.append(
            "unified memory (its pool interleaves the layers in each token row; the kernel reads each layer's pages)"
        )
    if envs.SGLANG_USE_HND_KVCACHE.get():
        reasons.append(
            "HND KV pages, SGLANG_USE_HND_KVCACHE (the kernel stores and reads [slots][heads][64] rows)"
        )
    draft = getattr(args, "speculative_num_draft_tokens", None)
    if draft != DRAFT_TOKENS:
        reasons.append(
            f"{draft} draft tokens (the kernel verifies {DRAFT_TOKENS} rows)"
        )
    if lm is None:
        reasons.append("no MuseSpark1xModel in the model")
    elif len(lm.layers) != LAYERS:
        reasons.append(f"{len(lm.layers)} decoder layers")
    return reasons


def _text_model(model: torch.nn.Module):
    for module in model.modules():
        if type(module).__name__ == "MuseSpark1xModel":
            return module
    return None


def install(model: torch.nn.Module) -> None:
    """Build the kernel for ``model``'s text decoder on every TP rank and route its verify forward through it, or
    raise on every rank. Collective over the TP group; the build checks each planned step itself
    (``planned_step_ran``)."""
    from sglang.srt.distributed.parallel_state import get_tp_group
    from sglang.srt.runtime_context import get_parallel

    from ..trtllm_ab93b78.megakernel import geometry

    lm = _text_model(model)
    if lm is not None and id(lm) in _INSTALLED:
        return
    # Host-only and alike on every rank: a refusal raises on every rank before any collective. The host code's shapes
    # follow the TP group (geometry), so they are laid out before its modules are imported.
    _raise_on(refusals(lm))
    geometry.configure(get_parallel().tp_size)
    from ..trtllm_ab93b78.megakernel import library, serving
    from . import comm as sg_comm
    from . import facades, runtime

    group = get_tp_group()
    comm = sg_comm.TpComm(group.cpu_group)
    rank = comm.Get_rank()
    mode = runtime.MODE

    # Each phase ends in an agreement, so a rank that fails alone raises with all the others, and the collective phases
    # (the expert stacks, the build) start only when every rank is ready for them.
    layers = _phase(comm, rank, "checks", lambda: _checked_facades(lm, facades))
    free_before = torch.cuda.mem_get_info()[0]
    stacks = _phase(
        comm,
        rank,
        "expert stacks",
        lambda: facades.fill_expert_stacks(layers, group.device_group, rank),
    )
    capability = tuple(torch.cuda.get_device_capability())
    mapping = runtime.mapping_of(rank, group.local_rank)
    _phase(
        comm,
        rank,
        "kernel checks",
        lambda: _raise_on(serving.refusals(capability, mapping, layers)),
    )
    # Every rank loads the library before the vendored prepare (rank 0 builds there, then a barrier): one rank builds
    # under torch's file lock in TORCH_EXTENSIONS_DIR while the others wait outside any collective (gloo times out).
    _phase(comm, rank, "compile", lambda: library.library(mode))
    mk = runtime.SgMegakernel(layers, rank, group.local_rank, comm, mode=mode)
    mk.prepare()  # collective; it raises alike on every rank or hangs in the vendored barrier
    used = (free_before - torch.cuda.mem_get_info()[0]) / 2**30
    _phase(
        comm,
        rank,
        "build",
        lambda: _raise_on([] if mk.kernels is not None else ["not built"]),
    )
    mk.enable_taps()
    from . import (
        rwp,  # msfp MEGA-4: replica-window placement on the stock multi-request verify steps
    )

    if rwp.enabled():
        _phase(comm, rank, "rwp", lambda: rwp.install(layers, rank))
    # last: from here the replay hook runs rwp's replay entry and counts, and the layer hooks run the kernel
    _count_engagement(mk, rank, rwp.replay_tick if rwp.enabled() else None)
    _INSTALLED[id(lm)] = _Installed(mk)
    bed.report(
        NAME + ":install",
        True,
        layers=f"{mk.indices[0]}-{mk.indices[-1]}",
        mode=mode,
        taps=sorted(mk.taps),
    )
    logger.info(
        "[verify_mk] rank %d: installed on layers %d-%d (%s, kernel taps %s): %.2f GiB device memory, "
        "expert replicas %.2f GiB (%.2f expected)",
        rank,
        mk.indices[0],
        mk.indices[-1],
        mode,
        sorted(mk.taps),
        used,
        stacks["grown_gib"],
        stacks["expected_gib"],
    )


def _raise_on(reasons: List[str]) -> None:
    if reasons:
        raise ValueError("; ".join(reasons))


def _checked_facades(lm, facades):
    _raise_on(refusals(lm))
    return facades.text_layers(lm)


def _phase(comm, rank: int, what: str, fn: Callable):
    """``fn()`` on every rank, then an agreement: any rank's exception raises on every rank."""
    from . import comm as sg_comm

    out, error = None, ""
    try:
        out = fn()
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        logger.exception("[verify_mk] rank %d: %s", rank, what)
    sg_comm._agree(comm, error, f"[verify_mk] {what}")
    return out


class _Installed:
    """A text model's kernel and its per-forward state: whether this forward runs the kernel (``on``, set on the call
    from layer 0) and how many times the taps' buffer was handed over (``packed``)."""

    def __init__(self, mk):
        self.mk = mk
        self.on = False
        self.packed = 0


#: id(text model) -> its ``_Installed`` (a model the build installed the kernel on)
_INSTALLED: Dict[int, _Installed] = {}


def _decide(st: _Installed, positions, stream, attn_input, forward_batch) -> bool:
    """Whether this forward runs layers 1-60 as the kernel, at layer 0's input; RWP is armed and the eager verify
    forwards counted on the same decision."""
    from ... import gate
    from . import rwp

    mk = st.mk
    if not gate.in_step(NAME):
        # the build runs the kernel only in the step it planned for it
        mk.current, mk.last_refusal, ran = None, "not a planned step", False
    else:
        ran = mk.begin_sg(forward_batch, positions, stream, attn_input)
    st.on = bool(ran)
    rwp.arm(
        forward_batch, ran, positions.shape[0]
    )  # msfp MEGA-4 (a no-op unless installed)
    if (
        forward_batch.forward_mode.is_target_verify()
        and not torch.cuda.is_current_stream_capturing()
    ):  # msfp: an eager verify forward (the capture's warm-ups, or a batch no graph takes)
        eng = mk.__dict__.setdefault("engage", _Engage())
        if ran:
            eng.eager_kernel += 1
        else:
            eng.eager_stock += 1
    return st.on


def _run_layers_around(
    original: Callable, lm, positions, layer_input, forward_batch, **kwargs
):
    """AROUND ``MuseSpark1xModel.run_layers``: on a forward that runs the kernel, layers 1-60 are its launches and the
    others SGLang's own loop. The taps come back in layer order: the kernel's for layers 1-60 it taps
    (``bf16(stream)``, rounded to nearest even as SGLang's copy), the loop's for the rest. ``layer_input``
    (``[stream, attn_input]`` of layer 0) is handed on, or emptied here, so layer 0's inputs are not kept alive."""
    st = _INSTALLED.get(id(lm))
    start, stop = kwargs.get("start", 0), kwargs["stop"]
    if st is None or start != 0:
        return original(lm, positions, layer_input, forward_batch, **kwargs)
    if not _decide(st, positions, *layer_input, forward_batch):
        return original(lm, positions, layer_input, forward_batch, **kwargs)
    stream, attn_input = layer_input
    layer_input.clear()
    mk = st.mk
    capture = lm.layers_to_capture
    aux: List[torch.Tensor] = []
    index = 0
    while index < stop:
        if index in mk.position_of:
            stream, attn_input = mk.run_layer(index, attn_input, stream)
            if index in capture:
                aux.append(
                    mk.tap(index) if index in mk.taps else stream.to(lm.operator_dtype)
                )
            index += 1
            continue
        end = index + 1
        while end < stop and end not in mk.position_of:
            end += 1
        stream, attn_input, own = original(
            lm, positions, [stream, attn_input], forward_batch, start=index, stop=end
        )
        aux += own
        index = end
    return stream, attn_input, aux


def _pack_taps_around(original: Callable, lm, aux_hidden_states):
    """AROUND ``MuseSpark1xModel.pack_taps``: when every requested layer of a forward on the kernel is a kernel tap,
    the taps are ``tap_buf``'s column blocks in order, so SGLang's concatenation of them would be ``tap_buf`` byte for
    byte: hand over ``tap_buf`` itself. Its lifetime is the concatenation's: the DFlash worker consumes the verify's
    capture within the step, and only the next verify forward on the kernel rewrites ``tap_buf``."""
    st = _INSTALLED.get(id(lm))
    if st is None or not st.on:
        return original(lm, aux_hidden_states)
    st.on = False
    mk = st.mk
    requested = sorted(set(lm.layers_to_capture))
    if [mk.taps.get(index) for index in requested] != list(range(len(mk.taps))):
        return original(lm, aux_hidden_states)
    if not st.packed:
        logger.info(
            "[verify_mk] rank %s: packed DFlash capture: tap_buf %s handed over in place of the "
            "concatenation of the taps of layers %s",
            mk.rank,
            list(mk.tap_buf.shape),
            requested,
        )
    st.packed += 1
    return mk.tap_buf


class _Engage:
    """msfp: verify-forward counts. A graph replay runs no Python, so the count is taken where SGLang replays: a
    target-verify replay of one request runs the one-request verify graph, which the build's capture check
    (``planned_step_ran``) found holding the kernel's launches for layers 1-60 (a refusal there fails the boot)."""

    def __init__(self):
        self.graph_ok = (
            False  # the one-request verify graph was captured with the kernel
        )
        self.graph_bs1 = 0  # one-request verify graph replays: the kernel ran
        self.graph_other = 0  # verify graph replays of more requests (stock layers)
        self.eager_kernel = (
            0  # eager verify forwards on the kernel (the capture's warm-ups)
        )
        self.eager_stock = 0  # eager verify forwards on the stock layers


#: install's state for the replay hook (``_execute_around``): the kernel (None until install ran), this rank, the
#: kernel's counts and rwp's replay entry (None without rwp)
_ENGAGE = SimpleNamespace(mk=None, rank=0, eng=None, tick=None)


def _count_engagement(mk, rank: int, tick=None) -> None:
    """msfp: count target-verify forwards that run the kernel, for the launcher's engage check (``_execute_around``).
    Every rank logs its first kernel replay; rank 0 logs the totals every ``ENGAGE_EVERY`` verify forwards:
    ``[verify_mk] rank 0: engaged on E of T target-verify forwards (graph bs1 E, graph bs>1 G, eager K kernel / S stock)``.
    Host-only (a few attribute reads per replay); nothing is added to the graphs."""
    eng = mk.__dict__.setdefault("engage", _Engage())
    # one install per process in serving; a later one (a reloaded model) takes over the hook: one rwp entry per replay
    _ENGAGE.mk, _ENGAGE.rank, _ENGAGE.eng, _ENGAGE.tick = mk, rank, eng, tick


def _execute_around(original: Callable, runner, forward_batch, *args, **kwargs):
    """AROUND ``DecodeCudaGraphRunner.execute``: a pass-through until ``install`` ran on this rank; then rwp's replay
    entry (``rwp.replay_tick``, with rwp), the replay, and the engagement count."""
    state = _ENGAGE
    if state.mk is None:
        return original(runner, forward_batch, *args, **kwargs)
    if state.tick is not None:
        state.tick()
    out = original(runner, forward_batch, *args, **kwargs)
    rank, eng = state.rank, state.eng
    if forward_batch.forward_mode.is_target_verify() and not getattr(
        runner.model_runner, "is_draft_worker", False
    ):
        if forward_batch.batch_size == 1 and eng.graph_ok:
            eng.graph_bs1 += 1
            if eng.graph_bs1 == 1:
                key = getattr(runner, "_replay_graph_key", None)
                logger.info(
                    "[verify_mk] rank %d: engaged: first one-request verify graph replay (graph key %s %s): "
                    "layers 1-60 run as the kernel",
                    rank,
                    getattr(key, "size", "?"),
                    getattr(key, "attention_variant", "?"),
                )
        else:
            eng.graph_other += 1
        total = eng.graph_bs1 + eng.graph_other + eng.eager_stock
        if rank == 0 and total % ENGAGE_EVERY == 0:
            logger.info(
                "[verify_mk] rank 0: engaged on %d of %d target-verify forwards (graph bs1 %d, graph bs>1 %d, "
                "eager %d kernel / %d stock)",
                eng.graph_bs1,
                total,
                eng.graph_bs1,
                eng.graph_other,
                eng.eager_kernel,
                eng.eager_stock,
            )
    return out
