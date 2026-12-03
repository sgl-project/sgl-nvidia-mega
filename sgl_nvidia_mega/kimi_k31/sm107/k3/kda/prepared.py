# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Prepared KDA core. One packed projection supplies Q/K/V, the output gate, F_A and
beta; per-batch policies select the gate schedule and the projection row pitch."""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, layout, stream, to_cute
from ..common.policy import batch_table
from .kernel import KdaSplit

# KdaSplit schedule "early.lanes.occupancy.cluster.evict" per batch at 12 heads, from
# GB300 sweeps: early predecessor-independent loads (MMA gate modes only;
# 2 also stages the state rows in shared memory, 3 also the F_B operands), lanes per
# state row, minimum CTAs per SM, CTAs per head (0: defaults) and L2 evict-first state
# traffic (staged only).
SCHEDULE = "16-32:3.16.3.2.1,64:3.16.4.2.1"


def decode_mode(batch, device):
    """Gate mode of decode rows (GB300: B1 1, B2-8 2, B16/32/64 0)."""
    return 0 if batch in (16, 32, 64) else 1 if batch == 1 else 2


@cache
def executable(specs, heads, gate_mode, has_bias, device):
    args = tuple(fake(shape, stride, dtype) for shape, stride, dtype in specs)
    batch = specs[0][0][0]
    schedule = batch_table(SCHEDULE)
    schedule = schedule.get(batch, (0, 0, 0)) if gate_mode != 2 else (0,) * 3
    if schedule[0] >= 2 and specs[9][1][-2:] != (128, 1):  # staging needs whole rows
        schedule = (1, *schedule[1:4])  # no evict hint without staging
    kernel = KdaSplit(heads, batch, gate_mode, has_bias, schedule)
    scalars = (cutlass.Float32(v) for v in (-5, 128**-0.5, 1e-6))
    with torch.accelerator.device_index(device):
        return cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )


def decode_conv_weight(weight):
    """The [3, width, D] (Q, K, V) decode layout of the [3 * D, 1, width] conv
    weight."""
    width = weight.shape[-1]
    return weight.detach().view(3, -1, width).transpose(1, 2).contiguous()


class PreparedKda:
    """The decode core: ``policies`` map a batch to (packed projection pitch, gate
    mode). The conv pool is [S, 3, 3D] (``conv_dim_first`` is False, as the provider
    passes it)."""

    def __init__(self, attention, policies, conv_dim_first):
        if conv_dim_first:
            raise ValueError("the SM107 KDA decode core takes the conv pool [S, 3, 3D]")
        bias, dt = attention.conv1d.bias, attention.dt_bias
        self.heads = attention.A_log.numel()
        self.dim, self.has_bias = self.heads * 128, bias is not None
        conv_w = decode_conv_weight(attention.conv1d.weight)
        bias, fb = dt if bias is None else bias, attention.f_b_proj.weight
        norm = attention.o_norm.weight.detach().float()  # BF16 slows the fused kernel
        self.weights = (conv_w, bias, fb, attention.A_log, dt, norm)
        self.device, self.policies = dt.device, policies
        scalars = (attention.gate_lower_bound, 128**-0.5, attention.o_norm.eps)
        self.scalars = tuple(map(cutlass.Float32, scalars))
        self.kernels = {}

    def _operands(self, caches, projected, slots, out):
        """Kernel tensors in launch order: 13 before the scalars, then F_B."""
        conv, state = caches[:2]
        w, bias, fb, a_log, dt, norm = self.weights
        d, h = self.dim, self.heads
        p = lambda start, width: projected[:, start : start + width]
        ops = (p(0, 3 * d), w, bias, conv.transpose(-1, -2), p(4 * d, 128))
        ops += (p(4 * d + 128, h), a_log, dt)
        return ops + (slots, state, out, p(3 * d, d), norm, fb)

    def prepare_caches(self, caches):
        for batch, (pitch, mode) in self.policies.items():
            meta = dict(device="meta")
            projected = torch.empty((batch, pitch), dtype=torch.bfloat16, **meta)
            out = torch.empty(batch, self.dim, dtype=torch.bfloat16, **meta)
            slots = torch.empty((batch,), dtype=torch.int32, **meta)
            operands = self._operands(caches, projected, slots, out)
            self.kernels[batch] = executable(
                tuple(map(layout, operands)),
                *(self.heads, mode, self.has_bias, self.device.index),
            )
        return self

    def run(self, projected, out, *, caches, slots):
        batch = projected.shape[0]
        tensors = self._operands(caches, projected, slots[:batch], out)
        views = tuple(to_cute(t, 16) for t in tensors)
        self.kernels[batch](
            *views[:13], *self.scalars, *views[13:], stream(self.device)
        )
        return out
