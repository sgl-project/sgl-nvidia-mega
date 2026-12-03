# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Routed MoE tail: one fused kernel finalizes this rank's top-16 rows, multicasts the
latent partial and peer-stores the shared shard (three rotating parities), all-reduces
and RMS-normalizes per K-slice, runs the K-split up projection and multicasts the output
row into the next AttnRes mailbox. At B5+ the experts publish the
latent partial, WaveMoeTail.push the shared shard and WaveMoeTail does the rest."""

import logging
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8
from cutlass.cute.runtime import make_fake_stream

from ... import TP
from ..common.host import fake, prepare_shared_carveout, stream, tensor_maps, to_cute
from ..common.policy import batch_table
from ..oproj.prepared import OprojMailbox
from .tail import MoeTail, WaveMoeTail

# MoE tail mailbox tokens (padded decode batches); small-batch front_poll G/W/S rows per
# parity.
CAP, POLL_CAP = 64, 8
logger = logging.getLogger(__name__)
# WaveMoeTail batches that release the next AttnRes at entry.
EARLY = "9-64:1"
# WaveMoeTail batches whose up projection runs on tcgen05 (B9+; 1-GPU WaveMoeTail time,
# mma.sync vs tcgen05, B16/32/64: tcgen05 is faster at every batch).
UMMA = "9-64:1"


def flat(t):
    return to_cute(t.reshape(-1), 16)


# F1 (``tail.MoeTail`` fold): front-mode MoeTail runs the up projection beside the RMS squares
# exchange and applies inv_rms on the owner's row sums. Not bitwise (the BF16 rounding moves from
# x * inv * gamma to x * gamma and the output); GB300 TP16 c1 GSM-50 50/50, AL -0.43 %, median
# TPOT -0.37 %. The fold is per row and per cluster, for any TP; WaveMoeTail (published
# batches) does not fold.
_TAIL_FOLD_LOGGED = []


def log_fold(batch):
    """Use-time engagement: called when a front-mode MoeTail batch is built with the fold (a
    published / WaveMoeTail batch never logs)."""
    if batch not in _TAIL_FOLD_LOGGED:  # once per process and batch, not per layer
        _TAIL_FOLD_LOGGED.append(batch)
        logger.info(
            "NVIDIA megakernel: MoE tail RMS folded into the up projection (F1, not bitwise) B%d",
            batch,
        )


def published(batch):
    """The experts publish the latent and WaveMoeTail runs the tail (else MoeTail
    front)."""
    return batch > 4


def early_batches():
    table = batch_table(EARLY)
    return {batch for batch, on in table.items() if on and published(batch)}


def umma_batches():
    table = batch_table(UMMA)
    return {batch for batch, on in table.items() if on and batch > 8}


def shares(batch):
    """WaveMoeTail clusters share reduced latent rows (all 112 CTAs must be
    co-resident)."""
    return published(batch) and WaveMoeTail(batch).reduce


@cache
def resident_clusters(device):
    """Co-resident 16-CTA clusters at one CTA per SM."""
    with torch.accelerator.device_index(device):
        return cutlass.utils.HardwareInfo(device).get_max_active_clusters(16)


class MoeTailBox:
    """Model-owned MoE tail mailboxes: latent [3, TP, CAP, 3584] (multicast), shared
    reduce-scatter [3, TP, CAP, 7168/TP] (peer stores), output [1, CAP, 7168] and the
    local all-reduced latent rows [3, CAP, 3584] that WaveMoeTail clusters share."""

    def __init__(self, group, device, tp, rank):
        self.rank = rank
        self.latent = OprojMailbox(group, device, tp, rank, (3, tp, CAP, 3584))
        self.rs = OprojMailbox(group, device, tp, rank, (3, tp, CAP, 7168 // tp))
        self.out = OprojMailbox(group, device, tp, rank, (1, CAP, 7168))
        ptrs = self.rs.handle.buffer_ptrs
        self.peers = torch.tensor(ptrs, dtype=torch.int64, device=device)
        self.args = (flat(self.latent.buffer), flat(self.rs.buffer))
        self.tail: tuple = (to_cute(self.peers, 16), flat(self.out.buffer))
        self.tail += (Int64(self.latent.mc), Int64(self.out.mc))
        self.reduced = torch.empty((3, CAP, 3584), dtype=torch.bfloat16, device=device)
        self.reduced.view(torch.int32).fill_(-0x80000000)


@cache
def compile_tail(
    batch,
    device,
    mode="front",
    early=False,
    umma=False,
    deadline_ns=0,
    fold=False,
):
    """front: rows complete at the PDL wait; front_poll: three 0xffff-armed G/W/S parity
    slots polled per row and re-armed after use; publish (``published``): WaveMoeTail
    over the published mailboxes, reading the weight shard directly, not by TMA.
    ``fold``: F1, front-mode MoeTail only."""
    m8 = mode == "publish"
    vec = lambda n, dtype=BFloat16, align=16: fake((n,), None, dtype, align)
    slots = 3 * POLL_CAP if mode == "front_poll" else batch
    tensors: tuple = (vec(3 * TP * CAP * 3584), vec(3 * TP * CAP * (7168 // TP)))
    weights = vec(7168 // TP * 3584) if m8 and not umma else vec(128, Uint8, 64)
    tensors += (weights, vec(3584))
    tensors += (vec(slots * 16 * 3584), vec(slots * 16), vec(slots * 7168))
    tensors += (vec(TP, Int64), vec(CAP * 7168))
    scalars: tuple = (Int64(0), Int64(0), Int32(0), Int32(0), Int32(CAP), Float32(1e-6))
    scalars += (Int32(2), Int32(CAP))
    kernel: MoeTail
    if m8:
        kernel = wave = WaveMoeTail(batch, early, umma, deadline_ns)
        scalars += (vec(3 * CAP * 3584),) if wave.reduce else ()
    else:
        kernel = MoeTail(batch, mode=mode, deadline_ns=deadline_ns, fold=fold)
    options = "" if m8 else "--ptxas-options=--maxrregcount=120"
    with torch.accelerator.device_index(device):
        args = (*tensors, *scalars, make_fake_stream())
        code = cute.compile(kernel, *args, options=options)
        # MoE tail requests 100% shared carveout so the next large PDL kernel can
        # coexist.
        return prepare_shared_carveout(code, device, 100)


@cache
def compile_push(batch, device):
    args = (fake((batch, 7168)), fake((TP,), None, Int64), Int32(0), Int32(0))
    with torch.accelerator.device_index(device):
        return cute.compile(
            WaveMoeTail(batch).push, *args, Int32(CAP), make_fake_stream()
        )


class MoeTailWeights:
    """One layer's up-projection shard [7168/TP, 3584], RMS weight and TMA map."""

    def __init__(
        self,
        weight,
        gamma,
        eps,
        ordinal,
        count,
        batches,
        deadline_ns=0,
    ):
        self.weight, self.gamma = weight, gamma
        # Three parities rotate over the model's MoE layers; each launch re-arms the
        # previous MoE layer's slots of its batch (wrapping across decode steps, where
        # the first layer re-arms the largest batch the last layer may have published).
        parity, rearm = ordinal % 3, (ordinal - 1) % count % 3
        if parity == rearm:  # a launch must never re-arm the slots it publishes to
            raise ValueError(f"MoE tail parities collide for {count} MoE layers")
        self.parity, rearm = Int32(parity), Int32(rearm)
        self.scalars = (Int32(CAP), Float32(eps), rearm)
        self.wrap = 0 if ordinal else max(batches)
        cols = 512
        u16 = cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT16
        dims = (cols // 2, 3584 // (cols // 2), 7168 // TP)
        spec: tuple = (weight.data_ptr(), u16, dims, (cols, 7168), (cols // 2, 2, 32))
        spec += (cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,)
        spec += (cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,)
        self.descriptor = tensor_maps([spec], weight.device)
        self.views = (to_cute(self.descriptor, 64), to_cute(gamma, 16))
        self.codes, device, early = {}, weight.device.index, early_batches()
        umma = umma_batches()
        if any(published(b) and b in umma for b in batches):
            # WaveMoeTail tcgen05: [64 x lines, 64] boxes of the shard, 128B swizzle
            spec = (weight.data_ptr(), u16, (3584, 7168 // TP), (7168,))
            spec += ((64, 128),)
            spec += (cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B,)
            spec += (cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,)
            self.umma_map = tensor_maps([spec], weight.device)
            self.umma_views = (to_cute(self.umma_map, 64), self.views[1])
        for b in batches:  # WaveMoeTail reads the shard directly, not by TMA
            mode = "publish" if published(b) else "front"
            views = self.views if mode == "front" else (flat(weight), self.views[1])
            on = mode != "front" and b in umma
            views = self.umma_views if on else views
            code = compile_tail(
                b,
                device,
                mode,
                early=b in early,
                umma=on,
                deadline_ns=deadline_ns,
                fold=mode == "front",
            )
            if mode == "front":
                log_fold(b)
            self.codes[b] = code, views, shares(b)
        shared = any(shares(b) for b in batches)
        if shared and resident_clusters(device) < 7:
            raise RuntimeError("WaveMoeTail needs seven co-resident 16-CTA clusters")

    def run(self, box, expanded, weights, shared, code=None, batch=None):
        batch = batch or weights.shape[0]
        if code is None:
            code, views, share = self.codes[batch]
        else:
            views, share = self.views, 0
        rows = (flat(expanded), flat(weights), flat(shared), *box.tail, self.parity)
        rows += (Int32(box.rank), *self.scalars, Int32(self.wrap or batch))
        if share:
            rows += (flat(box.reduced),)
        code(*box.args, *views, *rows, stream(expanded.device))


class PreparedTail:
    """The layer's MoE tail; placement = (model MoeTailBox, MoE ordinal, MoE layer
    count). At WaveMoeTail batches the experts publish into latent slot ``publish[b]``
    (multicast, parity, rank) and the side stream pushes the shared-expert output
    (``push``)."""

    def __init__(self, op, norm, up, batches, placement, *, deadline_ns):
        tp, rank = op.contract.tp_size, op.rank
        local_up = up.narrow(0, rank * (7168 // tp), 7168 // tp)
        self.tail_box, ordinal, count = placement
        eps = op.contract.rms_eps
        m8 = [b for b in batches if published(b)]
        args = (local_up, norm, eps, ordinal, count, batches, deadline_ns)
        self.tail_weights = MoeTailWeights(*args)
        self.peers, _, mc, _ = self.tail_box.tail
        self.ring = (self.tail_weights.parity, Int32(rank))
        self.pushers = {b: compile_push(b, norm.device.index) for b in m8}
        self.publish = {b: (mc, *self.ring) for b in m8}

    def push(self, shared):
        if shared.shape[0] in self.pushers:
            args = (to_cute(shared), self.peers, *self.ring, Int32(CAP))
            self.pushers[shared.shape[0]](*args, stream(shared.device))

    def run(self, expanded, weights, shared, out, *, consume):
        self.tail_weights.run(self.tail_box, expanded, weights, shared)
        if consume(out) is not out:
            raise RuntimeError("The tail output must be consumed from its mailbox ring")
        return out
