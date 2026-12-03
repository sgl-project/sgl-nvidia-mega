# SPDX-License-Identifier: Apache-2.0
"""A DCP sparse-verify MLA layer's head merge and value projection in one launch.

A DCP sparse layer follows its sparse core with stock's zero-row fixup, the pack kernel, the all-to-all exchange
of the latent partials, the LSE combine and the megakernel's MlaValue. Where the architecture directory's
``DcpValue`` serves the server, it stands for all five in every sparse layer, eager and
captured: every rank pushes its rows and LSE to their head owner's Lamport mailbox, the owner applies the
empty-shard rule, merges, projects with W_UV and gates.

The decision to build is taken from the server's configuration alone (``decide``), so every rank takes the same
one; a kernel that then fails to build raises on its rank. There is no fallback after the build: the ranks wait
for one another inside the launch.

State: one symmetric mailbox a server (``DcpPartialBox``), shared by the sparse layers, which alternate its
parity; every served row count has a row range of its own in it.
"""

import math

import torch

from sgl_nvidia_mega.kimi_k31 import targets

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/kernel_plugins/nvidia/binding.py": ("megakernel_agree",),
    "srt/runtime_context.py": ("get_parallel",),
}


def _host():
    return targets.module("k3.common.host")


def decide(dcp_size, heads, target):
    """Whether this server builds DcpValue for its sparse layers: the kernel serves Rubin (sm_107) at DCP8 with 12
    heads a rank. Only the server's configuration enters, so every rank decides alike."""
    return target is targets.RUBIN and (dcp_size, heads) == (8, 12)


def core_rows(partial, lse, heads):
    """The ``heads`` real heads of the sparse core's rows [B, 1, P, 512] and LSE [B, P], both at the core's
    own pitch of P heads: ([B, 1, heads, 512], [B, 1, heads])."""
    return partial[:, :, :heads], lse[:, None, :heads]


def core_layout(rows, pad_heads, heads):
    """((shape, stride) of the rows, of the LSE) DcpValue is compiled for: ``core_rows`` of a core output."""
    partial = torch.empty(
        (rows, 1, pad_heads, 512), dtype=torch.bfloat16, device="meta"
    )
    lse = torch.empty((rows, pad_heads), dtype=torch.float32, device="meta")
    return tuple(
        (tuple(view.shape), tuple(view.stride()))
        for view in core_rows(partial, lse, heads)
    )


class DcpValueShared:
    """One server's DcpValue state for sparse verify: the mailbox and the kernels' build arguments. The sparse
    layers hold a ``DcpValueLayer`` each (``layer``)."""

    def __init__(self, box, module, device, widths, query_width, deadline_ns, sms):
        self.box, self.module, self.device = box, module, device
        self.size, self.rank, self.heads = box.size, box.rank, box.heads
        self.widths, self.query_width = tuple(widths), query_width
        self.deadline_ns, self.sms = deadline_ns, sms
        self.layers, self.grids = [], {}
        self.views = None

    def layer(self, index):
        layer = DcpValueLayer(self, index)
        self.layers.append(layer)
        return layer

    def seal(self):
        """After the last layer is built. A step runs the sparse layers in order and they alternate the
        mailbox parity, so a slot is next written two layers after it was read, also across steps: that
        needs an even number of layers."""
        if len(self.layers) % 2:
            raise RuntimeError(
                f"DcpValue: {len(self.layers)} sparse layers; the two-parity mailbox needs an even number"
            )

    def compile(self, rows, q, pitch, uv, pad_heads):
        heads = self.size * self.heads
        kernel = self.module.compile_sparse_value(
            self.heads,
            self.size,
            rows,
            self.box.cap,
            self.box.row0[rows],
            uv,
            pitch,
            self.device.index,
            self.sms,
            q,
            core_layout(rows, pad_heads, heads),
            self.deadline_ns,
        )
        if rows not in self.grids:
            grid = self.module.DcpValue(self.heads, self.size, rows, self.sms, q).grid
            # A rank's CTAs wait for the pushes of every other rank's CTAs: a grid must be resident at once.
            _host().check_residency(
                kernel,
                self.device.index,
                math.prod(grid),
                512,
                f"DcpValue at {rows} rows",
            )
            self.grids[rows] = grid
        return kernel

    def static_views(self):
        """The mailbox's CuTe views by parity, the peer addresses and this rank: made once, before capture."""
        if self.views is None:
            from cutlass import Int32

            to_cute, box = _host().to_cute, self.box
            self.views = (
                tuple(
                    (to_cute(box.partial[p]), to_cute(box.lse[p], 4), Int32(p))
                    for p in range(box.parities)
                ),
                (to_cute(box.peers, 8), to_cute(box.lse_peers, 8)),
                Int32(self.rank),
            )
        return self.views

    def check_built(self):
        """Every layer has its kernels and the static views exist: called when the cores are prepared, before any
        graph capture."""
        missing = [
            (layer.index, rows)
            for layer in self.layers
            for rows in self.widths
            if (rows, self.query_width) not in layer.kernels
        ]
        if missing:
            raise RuntimeError(
                f"no DcpValue was built for (layer, rows) {missing[:4]}; the cores were prepared without it"
            )
        self.static_views()


class DcpValueLayer:
    """One sparse layer's DcpValue: its kernels by (rows, q) and its mailbox parity."""

    def __init__(self, shared, index):
        self.shared, self.index, self.parity = shared, index, index % 2
        self.kernels = {}

    def prepare(self, core, rows, q):
        """Build this layer's DcpValue of ``rows`` (compiled once per shape), before graph capture. A
        failure raises: the other ranks launch the kernel and would wait for this one."""
        shared, base = self.shared, core.base
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DcpValue must be built before graph capture")
        try:
            self.kernels[rows, q] = shared.compile(
                rows,
                q,
                base.pitches[rows],
                _host().layout(base.weights[4]),
                core.cp_mla.query.shape[2],
            )
        except Exception as error:
            raise RuntimeError(
                f"building DcpValue for {rows} rows failed on DCP rank {shared.rank}; there is no fallback, the "
                "other ranks launch it"
            ) from error

    def launch(self, core, rows, q, operands, gate, totals, out, s):
        """DcpValue of one core output ``operands`` (rows, LSE, key counts) into ``out``."""
        shared, to_cute = self.shared, _host().to_cute
        partial, lse, counts = operands
        view, lse_view = core_rows(partial, lse, shared.size * shared.heads)
        boxes, peers, rank = shared.static_views()
        box, lbox, parity_id = boxes[self.parity]
        keys = to_cute(counts, 4)
        self.kernels[rows, q](
            to_cute(view),
            to_cute(lse_view, 4),
            keys,
            box,
            lbox,
            *peers,
            keys,  # a slot the kernel does not read
            core.base.views[4],
            to_cute(gate),
            to_cute(totals, 4),
            to_cute(out),
            parity_id,
            rank,
            s,
        )

    def run(self, core, rows, q, cache, local_rows, counts, projected, lengths, out, s):
        """The layer from behind the selection to ``out``."""
        base = core.base
        gate = projected[:, 2112 : 2112 + base.heads * 128]
        partial, lse = core.cp_mla.run_core_unfixed(
            cache, local_rows, counts, base.stock_scales
        )
        core.cp_latent = None  # the merged rows exist only inside the launch
        self.launch(core, rows, q, (partial, lse, counts), gate, lengths, out, s)


def build(base, widths, query_width, deadline_s, dcp):
    """The server's ``DcpValueShared``, or None (a server ``decide`` does not serve: the default kernels).
    ``base``: a sparse layer's prepared MLA core; ``dcp()``: (size, rank) of the attention group. A collective
    when it builds: every rank calls it at the same point of the build, before any graph capture."""
    size, rank = dcp()
    if not decide(size, base.heads, targets.current()):
        return None
    from sglang.srt.kernel_plugins.nvidia.binding import megakernel_agree
    from sglang.srt.runtime_context import get_parallel

    from ..k3.spec import _deadline_ns

    deadline_ns = _deadline_ns(deadline_s)
    group = get_parallel().dcp_group
    if (group.world_size, group.rank_in_group) != (size, rank):
        raise RuntimeError(
            f"DcpValue: the DCP group (size {group.world_size}, rank {group.rank_in_group}) is not the attention "
            f"group's (size {size}, rank {rank})"
        )
    module = targets.module("k3.mla.dcp")
    megakernel_agree(
        (tuple(widths), query_width, deadline_ns), what="DcpValue settings", group=group
    )
    box = module.DcpPartialBox(
        group.device_group, base.device, size, rank, base.heads, widths
    )
    sms = torch.cuda.get_device_properties(base.device).multi_processor_count
    return DcpValueShared(
        box, module, base.device, widths, query_width, deadline_ns, sms
    )
