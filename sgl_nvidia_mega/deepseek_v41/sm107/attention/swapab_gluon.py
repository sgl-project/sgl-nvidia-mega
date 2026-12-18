# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from SGLang's python/sglang/kernels/ops/attention/dsv4/decode_attention_sm100_gluon.py (Apache-2.0).
"""Native 16-head Blackwell (tcgen05) MMA layouts for paged V4-layout attention. ``HQ`` < 16
real heads ride in the 16-column MMA: the missing query heads load as zero and their
columns are never stored, so each real head's arithmetic is the 16-head kernel's."""

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.blackwell import (
    TensorMemoryLayout,
    allocate_tensor_memory,
    fence_async_shared,
    mbarrier,
    tcgen05_commit,
    tcgen05_mma,
)

try:
    # Triton 3.7.1 API
    from triton.experimental.gluon.language.nvidia.blackwell import get_tmem_reg_layout
except ImportError:
    # Triton 3.8 moved this onto the descriptor type (triton-lang/triton#9594)
    from triton.experimental.gluon.language.nvidia.blackwell import (
        tensor_memory_descriptor_type,
    )
    from triton.runtime.jit import constexpr_function

    @constexpr_function
    def get_tmem_reg_layout(element_ty, shape, layout, num_warps):
        ty = tensor_memory_descriptor_type(element_ty, shape, layout, shape)
        return ty.get_reg_layout(num_warps=num_warps)


@gluon.jit
def _load_v4(
    CACHE,
    ids,
    valid,
    PAGE: gl.constexpr,
    STRIDE: gl.constexpr,
    KV_LAYOUT: gl.constexpr,
    DATA_BYTES: gl.constexpr,
    SCALE_BYTES: gl.constexpr,
    TILE: gl.constexpr,
):
    # V4 row: 448 fp8 nope + 64 bf16 rope = DATA_BYTES, plus one ue8m0 scale per
    # TILE values in the page's scale rows.
    d = gl.arange(0, 512, gl.SliceLayout(0, KV_LAYOUT))
    base = (ids // PAGE).to(gl.int64)[:, None] * STRIDE
    slot = (ids % PAGE)[:, None]
    mask = valid[:, None] & (d[None, :] < 448)
    bits = gl.load(CACHE + base + slot * DATA_BYTES + d[None, :], mask, 0)
    fp8 = bits.to(gl.float8e4nv, bitcast=True).to(gl.float32)
    exponent = gl.load(
        CACHE + base + PAGE * DATA_BYTES + slot * SCALE_BYTES + d[None, :] // TILE,
        mask,
        0,
    ).to(gl.int32)
    scale = gl.where(exponent == 0, 0x00400000, exponent << 23).to(
        gl.float32, bitcast=True
    )
    rope_ptr = (CACHE + base + slot * DATA_BYTES + 448 + (d[None, :] - 448) * 2).to(
        gl.pointer_type(gl.bfloat16)
    )
    rope = gl.load(rope_ptr, valid[:, None] & (d[None, :] >= 448), 0)
    return gl.where(d[None, :] < 448, fp8 * scale, rope.to(gl.float32)).to(gl.bfloat16)


@gluon.jit
def _globaltimer():
    return gl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=gl.int64, is_pure=False, pack=1
    )


@gluon.jit
def _stamp(STAMP, base, k: gl.constexpr):
    gl.store(STAMP + base + k, _globaltimer())


# Cluster merge (CLUSTER; the idea of muLLM's lean sparse attention, which merges a row's
# splits inside its CTA cluster): a row's NT tile CTAs are one thread-block cluster
# (swapab._launch_cluster). Each tile pushes its partial's 128-column units, straight
# from the tcgen05.ld registers, to the CTA that merges them (unit u = head * 4 + column
# quarter, merged by CTA u % NT in slot u // NT) with
# st.shared::cluster into an exchange area past the compiler's shared memory (XOFF bytes
# into the dynamic window), and its max / sum rows to every CTA; one cluster barrier
# (release / acquire) and each CTA merges its units from its own shared memory with the
# narrow combine's arithmetic. Exchange area per CTA: [ROUNDS * 4 slots][NT tiles][128]
# f32 units, then [NT][16] max and [NT][16] sums.
_CLUSTER_ARRIVE_RELAXED: gl.constexpr = gl.constexpr(
    "barrier.cluster.arrive.relaxed.aligned; // $0"
)
_CLUSTER_ARRIVE: gl.constexpr = gl.constexpr("barrier.cluster.arrive.aligned; // $0")
_CLUSTER_WAIT: gl.constexpr = gl.constexpr("barrier.cluster.wait.aligned; // $0")
_ST_CLUSTER1: gl.constexpr = gl.constexpr(
    "{\n"
    ".reg .pred p;\n"
    ".reg .b32 a;\n"
    "setp.ne.b32 p, $4, 0;\n"
    "mov.u32 a, global_smem;\n"
    "add.u32 a, a, $2;\n"
    "mapa.shared::cluster.u32 a, a, $3;\n"
    "@p st.shared::cluster.f32 [a], $1;\n"
    "mov.b32 $0, 0;\n"
    "}"
)
# thread i < NT stores four consecutive values to CTA i (rank = thread index)
_ST_CLUSTER4_TID: gl.constexpr = gl.constexpr(
    "{\n"
    ".reg .pred p;\n"
    ".reg .b32 a, tid;\n"
    "mov.u32 tid, %tid.x;\n"
    "setp.lt.u32 p, tid, $12;\n"
    "mov.u32 a, global_smem;\n"
    "add.u32 a, a, $8;\n"
    "mapa.shared::cluster.u32 a, a, tid;\n"
    "@p st.shared::cluster.v4.f32 [a], {$4, $5, $6, $7};\n"
    "mov.b32 $0, 0;\n"
    "mov.b32 $1, 0;\n"
    "mov.b32 $2, 0;\n"
    "mov.b32 $3, 0;\n"
    "}"
)
_LD_SHARED4: gl.constexpr = gl.constexpr(
    "{\n"
    ".reg .pred p;\n"
    ".reg .b32 a;\n"
    "setp.ne.b32 p, $8, 0;\n"
    "mov.u32 a, global_smem;\n"
    "add.u32 a, a, $4;\n"
    "mov.f32 $0, 0f00000000;\n"
    "mov.f32 $1, 0f00000000;\n"
    "mov.f32 $2, 0f00000000;\n"
    "mov.f32 $3, 0f00000000;\n"
    "@p ld.shared.v4.f32 {$0, $1, $2, $3}, [a];\n"
    "}"
)
_LD_SHARED1: gl.constexpr = gl.constexpr(
    "{\n"
    ".reg .pred p;\n"
    ".reg .b32 a;\n"
    "setp.ne.b32 p, $2, 0;\n"
    "mov.u32 a, global_smem;\n"
    "add.u32 a, a, $1;\n"
    "mov.f32 $0, 0f00000000;\n"
    "@p ld.shared.f32 $0, [a];\n"
    "}"
)


@gluon.jit
def _cluster_sync(asm: gl.constexpr):
    gl.inline_asm_elementwise(asm, "=r", [], dtype=gl.int32, is_pure=False, pack=1)


@gluon.jit
def _lds(offset, mask):
    # 0.0 where masked off, as gl.load's other
    return gl.inline_asm_elementwise(
        _LD_SHARED1,
        "=f,r,r",
        [offset, mask.to(gl.int32)],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _lds4(offset, mask):
    # four consecutive f32 per thread (the layout's innermost 4); offset / mask of the first
    return gl.inline_asm_elementwise(
        _LD_SHARED4,
        "=f,=f,=f,=f,r,r,r,r,r,r,r,r",
        [offset, mask.to(gl.int32)],
        dtype=gl.float32,
        is_pure=False,
        pack=4,
    )


@gluon.jit
def _push_partial_rows(
    value,
    mx,
    denom,
    t,
    XOFF,
    XSTATS: gl.constexpr,
    NT: gl.constexpr,
    HQ: gl.constexpr,
    H: gl.constexpr,
):
    # value [512, H] as tcgen05.ld leaves it (a thread holds one d row per 128-row block,
    # all H heads): each element goes straight to its unit's owner, a warp's 32 lanes
    # writing 128 consecutive bytes; no layout conversion through shared memory
    row_layout: gl.constexpr = value.type.layout
    d = gl.arange(0, 512, gl.SliceLayout(1, row_layout))[:, None]
    h = gl.arange(0, H, gl.SliceLayout(0, row_layout))[None, :]
    u = h * 4 + d // 128
    offset = XOFF + (((u // NT) * NT + t) * 128 + d % 128) * 4
    keep = (h < HQ) & (d >= 0)
    gl.inline_asm_elementwise(
        _ST_CLUSTER1,
        "=r,f,r,r,r",
        [value, offset, u % NT, keep.to(gl.int32)],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
    # thread i < NT sends this tile's max / sum rows (all H) to CTA i
    every: gl.constexpr = gl.BlockedLayout([H], [32], [4], [0])
    hs = gl.arange(0, H, every)
    moff = XOFF + XSTATS + (t * 16 + hs) * 4
    nt = gl.full([H], NT, gl.int32, every)
    gl.inline_asm_elementwise(
        _ST_CLUSTER4_TID,
        "=r,=r,=r,=r,f,f,f,f,r,r,r,r,r,r,r,r",
        [gl.convert_layout(mx, every), moff, nt],
        dtype=gl.int32,
        is_pure=False,
        pack=4,
    )
    gl.inline_asm_elementwise(
        _ST_CLUSTER4_TID,
        "=r,=r,=r,=r,f,f,f,f,r,r,r,r,r,r,r,r",
        [gl.convert_layout(denom, every), moff + NT * 64, nt],
        dtype=gl.int32,
        is_pure=False,
        pack=4,
    )


@gluon.jit
def _merge_units(
    SINK,
    OUT,
    b,
    t,
    XOFF,
    XSTATS: gl.constexpr,
    NT: gl.constexpr,
    ST: gl.constexpr,
    HQ: gl.constexpr,
    ROUNDS: gl.constexpr,
):
    # swapab._combine's narrow program (one warp per head and 128 columns, the same
    # layouts along the tiles) on the units this CTA received, its loads from the
    # exchange area instead of PART / MAX / SUM
    units: gl.constexpr = HQ * 4
    stat: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    vals_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 4], [1, 1, 32], [4, 1, 1], [2, 1, 0]
    )
    wide: gl.constexpr = gl.SliceLayout(2, vals_layout)
    out_layout: gl.constexpr = gl.SliceLayout(1, vals_layout)
    wv = gl.arange(0, 4, gl.SliceLayout(1, stat))
    tv = gl.arange(0, ST, gl.SliceLayout(0, stat))
    w3 = gl.arange(0, 4, gl.SliceLayout(1, wide))
    t3 = gl.arange(0, ST, gl.SliceLayout(0, wide))
    d3 = gl.arange(0, 128, gl.SliceLayout(0, out_layout))
    wo = gl.arange(0, 4, gl.SliceLayout(1, out_layout))
    for r in gl.static_range(ROUNDS):
        u = (r * 4 + wv) * NT + t
        ok = u < units
        h = u // 4
        smask = (tv[None, :] < NT) & ok[:, None]
        moff = XOFF + XSTATS + (tv[None, :] * 16 + h[:, None]) * 4
        den = _lds(moff + NT * 64, smask)
        mx = _lds(moff, smask)
        mx = gl.where(den > 0, mx, -float("inf"))
        sink = gl.load(SINK + h, ok, 0.0)
        m = gl.maximum(gl.max(mx, 1), sink)
        m = gl.where(gl.abs(m) == float("inf"), 0.0, m)
        factor = gl.exp(mx - m[:, None])
        denominator = gl.sum(den * factor, 1) + gl.exp(sink - m)
        keep = (denominator > 0) & (sink != float("inf"))
        s3 = r * 4 + w3
        ok3 = s3 * NT + t < units
        off = (
            XOFF
            + ((s3[:, None] * NT + t3[None, :]) * 128)[:, :, None] * 4
            + (d3 * 4)[None, None, :]
        )
        vmask = ((t3[None, :] < NT) & ok3[:, None])[:, :, None] & (d3 >= 0)[
            None, None, :
        ]
        vals = _lds4(off, vmask)
        f3 = gl.convert_layout(factor, wide)
        acc = gl.sum(vals * f3[:, :, None], 1)
        dn = gl.convert_layout(denominator, gl.SliceLayout(1, out_layout))
        kp = gl.convert_layout(keep, gl.SliceLayout(1, out_layout))
        o = acc / dn[:, None]
        o = gl.where(kp[:, None], o, 0.0)
        uo = (r * 4 + wo) * NT + t
        ooff = (b * HQ + uo // 4) * 512 + (uo % 4) * 128
        gl.store(
            OUT + ooff[:, None] + d3[None, :],
            o.to(gl.bfloat16),
            (uo < units)[:, None],
        )


# Async merge (ASYNC_MERGE; attention TP4's 16 heads at 1-12
# rows): a row's (or, with HG = 2, a row's head group's) NT tile CTAs are one cluster;
# CTA t owns heads [t * HPC, + HPC) of its H and merges them. Each tile pushes its O rows
# and (max, sum) pairs with st.async into the owners' shared memory, completing on the
# owner's mbarrier, so no cluster barrier sits between the PV MMA and the merge. Region
# past the compiler's shared memory (XOFF bytes into the dynamic window): HDR bytes of
# mbarriers, then O rows [NT tiles][HPC][512] f32, then (max, sum) pairs [NT][HPC].
# MERGE_PIPE (HPC = 1): one mbarrier for the stats and one per tile's O row, the stats
# pushed right after softmax and the O sum taken tile by tile as rows land.
@gluon.jit
def _smem_symbol():
    # the dynamic shared memory base; the kernel's own allocations start there
    zero = gl.program_id(0) * 0
    return gl.inline_asm_elementwise(
        "mov.u32 $0, global_smem; // $1",
        "=r,r",
        [zero],
        dtype=gl.int32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _async_merge_prologue(mbar, owner, nbytes):
    # Thread 0 of an owner CTA arms its mbarrier for nbytes of pushes; every CTA then
    # arrives on the cluster barrier, whose wait (before the first push) orders the init
    # before any peer's push.
    gl.inline_asm_elementwise(
        "{ .reg .pred p, q; .reg .b32 t; mov.u32 t, %tid.x; setp.eq.u32 p, t, 0;"
        " setp.ne.u32 q, $2, 0; and.pred p, p, q;"
        " @p mbarrier.init.shared::cta.b64 [$1], 1;"
        " @p fence.mbarrier_init.release.cluster;"
        " @p mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], $3;"
        " barrier.cluster.arrive.release.aligned; mov.u32 $0, 0; }",
        "=r,r,r,r",
        [mbar, owner.to(gl.int32), nbytes],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _async_merge_push(
    value,
    mx,
    denom,
    mbar,
    t,
    H: gl.constexpr,
    HPC: gl.constexpr,
    NT: gl.constexpr,
    NW: gl.constexpr,
):
    # every element once (a layout with no replication), as st.async into its owner
    # CTA's region
    lay: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
    vals = gl.convert_layout(value.permute((1, 0)), lay)
    h = gl.arange(0, H, gl.SliceLayout(1, lay))
    d = gl.arange(0, 512, gl.SliceLayout(0, lay))
    owner = (h // HPC)[:, None] + d[None, :] * 0
    dst = mbar + 16 + (((t * HPC + h % HPC)[:, None] * 512 + d[None, :]) * 4)
    bar = mbar + owner * 0
    gl.inline_asm_elementwise(
        "barrier.cluster.wait.acquire.aligned; mov.u32 $0, 0;",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
    gl.inline_asm_elementwise(
        "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $8, $12;"
        " mapa.shared::cluster.u32 rb, $16, $12;"
        " st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32"
        " [ra], {$4, $5, $6, $7}, [rb];"
        " mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0; }",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        [vals.to(gl.int32, bitcast=True), dst, owner, bar],
        dtype=gl.int32,
        is_pure=False,
        pack=4,
    )
    stat: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    hs = gl.arange(0, H, stat)
    sdst = mbar + 16 + NT * HPC * 512 * 4 + (t * HPC + hs % HPC) * 8
    # an [H] tensor is replicated across the CTA's threads: only threads 0..H-1 push
    gl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .b32 t, ra, rb; mov.u32 t, %tid.x; setp.lt.u32 p, t, $6;"
        " mapa.shared::cluster.u32 ra, $3, $4; mapa.shared::cluster.u32 rb, $5, $4;"
        " @p st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32"
        " [ra], {$1, $2}, [rb]; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r,r",
        [
            gl.convert_layout(mx, stat).to(gl.int32, bitcast=True),
            gl.convert_layout(denom, stat).to(gl.int32, bitcast=True),
            sdst,
            hs // HPC,
            mbar + hs * 0,
            hs * 0 + H,
        ],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _lds_f32(addr, ok):
    # 0.0 where ok is 0
    return gl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; mov.f32 $0, 0f00000000;"
        " @p ld.shared.f32 $0, [$1]; }",
        "=f,r,r",
        [addr, ok],
        dtype=gl.float32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _merge_pipe_prologue(mbar, owner, stat_bytes, o_bytes, NT: gl.constexpr):
    # threads 0..NT of an owner CTA arm one mbarrier each: [0] for every tile's (max,
    # sum) pairs and [1 + t] for tile t's O rows; then _async_merge_prologue's arrive
    gl.inline_asm_elementwise(
        "{ .reg .pred p, q, z; .reg .b32 t, a, n; mov.u32 t, %tid.x;"
        " setp.le.u32 p, t, $4; setp.ne.u32 q, $2, 0; and.pred p, p, q;"
        " mad.lo.u32 a, t, 8, $1; setp.eq.u32 z, t, 0; selp.b32 n, $3, $5, z;"
        " @p mbarrier.init.shared::cta.b64 [a], 1;"
        " @p fence.mbarrier_init.release.cluster;"
        " @p mbarrier.arrive.expect_tx.shared::cta.b64 _, [a], n;"
        " barrier.cluster.arrive.release.aligned; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r",
        [mbar, owner.to(gl.int32), stat_bytes, mbar * 0 + NT, o_bytes],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _merge_pipe_push_stats(
    mx,
    denom,
    mbar,
    t,
    H: gl.constexpr,
    HPC: gl.constexpr,
    NT: gl.constexpr,
    NW: gl.constexpr,
    HDR: gl.constexpr,
):
    # after softmax: the cluster wait (orders the owners' mbarrier init), then this
    # tile's (max, sum) pairs to the owners' stats mbarrier, so the owners have the
    # merge factors before any O row lands
    gl.inline_asm_elementwise(
        "barrier.cluster.wait.acquire.aligned; mov.u32 $0, 0;",
        "=r",
        [],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )
    stat: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    hs = gl.arange(0, H, stat)
    sdst = mbar + HDR + NT * HPC * 512 * 4 + (t * HPC + hs % HPC) * 8
    gl.inline_asm_elementwise(
        "{ .reg .pred p; .reg .b32 t, ra, rb; mov.u32 t, %tid.x; setp.lt.u32 p, t, $6;"
        " mapa.shared::cluster.u32 ra, $3, $4; mapa.shared::cluster.u32 rb, $5, $4;"
        " @p st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32"
        " [ra], {$1, $2}, [rb]; mov.u32 $0, 0; }",
        "=r,r,r,r,r,r,r",
        [
            gl.convert_layout(mx, stat).to(gl.int32, bitcast=True),
            gl.convert_layout(denom, stat).to(gl.int32, bitcast=True),
            sdst,
            hs // HPC,
            mbar + hs * 0,
            hs * 0 + H,
        ],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _merge_pipe_push_o(
    value,
    mbar,
    t,
    H: gl.constexpr,
    HPC: gl.constexpr,
    NW: gl.constexpr,
    HDR: gl.constexpr,
):
    # _async_merge_push's O rows, completing on the owner's mbarrier for this tile
    lay: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [NW, 1], [1, 0])
    vals = gl.convert_layout(value.permute((1, 0)), lay)
    h = gl.arange(0, H, gl.SliceLayout(1, lay))
    d = gl.arange(0, 512, gl.SliceLayout(0, lay))
    owner = (h // HPC)[:, None] + d[None, :] * 0
    dst = mbar + HDR + (((t * HPC + h % HPC)[:, None] * 512 + d[None, :]) * 4)
    bar = mbar + 8 + t * 8 + owner * 0
    gl.inline_asm_elementwise(
        "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $8, $12;"
        " mapa.shared::cluster.u32 rb, $16, $12;"
        " st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32"
        " [ra], {$4, $5, $6, $7}, [rb];"
        " mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0; }",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
        [vals.to(gl.int32, bitcast=True), dst, owner, bar],
        dtype=gl.int32,
        is_pure=False,
        pack=4,
    )


@gluon.jit
def _mbar_try0(bar):
    return gl.inline_asm_elementwise(
        "{ .reg .pred p;"
        " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], 0;"
        " selp.u32 $0, 1, 0, p; }",
        "=r,r",
        [bar],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _mbar_wait0(bar):
    done = _mbar_try0(bar)
    while done == 0:
        done = _mbar_try0(bar)


@gluon.jit
def _add_rn(x, y):
    return gl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [x, y],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _fma_rn(x, y, z):
    return gl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;",
        "=f,f,f,f",
        [x, y, z],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _mul_rn(x, y):
    return gl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [x, y],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _merge_val(mbar, HDR: gl.constexpr, d, row):
    # a tile's O row (region row `row`) as pushed
    return gl.inline_asm_elementwise(
        "ld.shared.v2.f32 {$0, $1}, [$2]; // $3",
        "=f,=f,r,r",
        [mbar + HDR + (row * 512 + d) * 4],
        dtype=gl.float32,
        is_pure=False,
        pack=2,
    )


@gluon.jit
def _merge_row(
    mbar, HDR: gl.constexpr, d, factor, tt, ti: gl.constexpr, row, PIPE: gl.constexpr
):
    # tile ti's O row (region row `row`), with MERGE_PIPE once its mbarrier completes,
    # times its merge factor (mul.rn: swapab._combine multiplies, then sums)
    f = gl.sum(gl.where(tt == ti, factor, 0.0), 0)
    if PIPE:
        _mbar_wait0(mbar + 8 + ti * 8)
    v = gl.inline_asm_elementwise(
        "ld.shared.v2.f32 {$0, $1}, [$2]; // $3",
        "=f,=f,r,r",
        [mbar + HDR + (row * 512 + d) * 4],
        dtype=gl.float32,
        is_pure=False,
        pack=2,
    )
    return gl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [v, v * 0.0 + f],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _merge_heads(
    mbar,
    SINK,
    OUT,
    b,
    t,
    NT: gl.constexpr,
    ST: gl.constexpr,
    H: gl.constexpr,
    HPC: gl.constexpr,
    NW: gl.constexpr,
    HDR: gl.constexpr,
    PIPE: gl.constexpr,
    sink_early=None,
):
    # The owner's merge of heads [t * HPC, + HPC): swapab._combine's arithmetic, its O
    # sum as explicit mul.rn / add.rn in the order swapab._combine's tl.sum takes over the
    # ST = 16 tile rows held in one thread (a pairwise tree over rows 0..15, rows past NT
    # adding +0); with PIPE each tile's row is summed as it lands. The window's ST = 2
    # takes the window combine's contractions (below). Recheck bitwise against
    # swapab._combine after a Triton change.
    gl.static_assert((NT == 10 and ST == 16) or (NT == 2 and ST == 2))
    if PIPE:
        _mbar_wait0(mbar)
    else:
        gl.inline_asm_elementwise(
            "{ .reg .pred p; K2_AM_WAIT:"
            " mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], 0;"
            " @!p bra K2_AM_WAIT; mov.u32 $0, 0; }",
            "=r,r",
            [mbar],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
    # the tiles along the lanes, as swapab._combine's one-warp program holds them: its
    # sums over the tiles are cross-lane trees (an in-thread sum adds in sequence)
    lanes: gl.constexpr = gl.BlockedLayout([1], [32], [NW], [0])
    tt = gl.arange(0, ST, lanes)
    stats = mbar + HDR + NT * HPC * 512 * 4
    ok = (tt < NT).to(gl.int32)
    dl: gl.constexpr = gl.BlockedLayout([2], [32], [NW], [0])
    d = gl.arange(0, 512, dl)
    zero = d.to(gl.float32) * 0.0
    for hh in gl.static_range(HPC):
        h = t * HPC + hh
        if h < H:
            den = _lds_f32(stats + (tt * HPC + hh) * 8 + 4, ok)
            mx = _lds_f32(stats + (tt * HPC + hh) * 8, ok)
            if sink_early is not None:
                sink = sink_early
            else:
                sink = gl.load(SINK + h)
            mx = gl.where(den > 0, mx, -float("inf"))
            m = gl.maximum(gl.max(mx, 0), sink)
            m = gl.where(gl.abs(m) == float("inf"), 0.0, m)
            factor = gl.exp(mx - m)
            if NT == 2:
                # The window combine (BD 512, 4 warps) holds a row's 2 tiles in one
                # thread, 4 columns a thread, and LLVM contracts its O sum into
                # fma(v0, f0, v1 * f1). Its denominator sums the tiles over a lane pair
                # (a butterfly shuffle), each lane fusing its own tile's product: the
                # lanes of columns d with d // 4 even hold tile 0 and take
                # fma(f0, n0, n1 * f1), the others fma(f1, n1, n0 * f0); then the sink.
                gl.static_assert(not PIPE)
                f0 = zero + gl.sum(gl.where(tt == 0, factor, 0.0), 0)
                f1 = zero + gl.sum(gl.where(tt == 1, factor, 0.0), 0)
                n0 = zero + gl.sum(gl.where(tt == 0, den, 0.0), 0)
                n1 = zero + gl.sum(gl.where(tt == 1, den, 0.0), 0)
                e = zero + gl.exp(sink - m)
                even = _add_rn(e, _fma_rn(f0, n0, _mul_rn(n1, f1)))
                odd = _add_rn(e, _fma_rn(f1, n1, _mul_rn(n0, f0)))
                denominator = gl.where((d // 4) % 2 == 0, even, odd)
                v0 = _merge_val(mbar, HDR, d, hh)
                v1 = _merge_val(mbar, HDR, d, HPC + hh)
                acc = _fma_rn(v0, f0, _mul_rn(v1, f1))
            else:
                denominator = gl.sum(den * factor, 0) + gl.exp(sink - m)
                p0 = _merge_row(mbar, HDR, d, factor, tt, 0, hh, PIPE)
                p1 = _merge_row(mbar, HDR, d, factor, tt, 1, HPC + hh, PIPE)
                s01 = _add_rn(p0, p1)
                p2 = _merge_row(mbar, HDR, d, factor, tt, 2, 2 * HPC + hh, PIPE)
                p3 = _merge_row(mbar, HDR, d, factor, tt, 3, 3 * HPC + hh, PIPE)
                s03 = _add_rn(s01, _add_rn(p2, p3))
                p4 = _merge_row(mbar, HDR, d, factor, tt, 4, 4 * HPC + hh, PIPE)
                p5 = _merge_row(mbar, HDR, d, factor, tt, 5, 5 * HPC + hh, PIPE)
                s45 = _add_rn(p4, p5)
                p6 = _merge_row(mbar, HDR, d, factor, tt, 6, 6 * HPC + hh, PIPE)
                p7 = _merge_row(mbar, HDR, d, factor, tt, 7, 7 * HPC + hh, PIPE)
                s07 = _add_rn(s03, _add_rn(s45, _add_rn(p6, p7)))
                p8 = _merge_row(mbar, HDR, d, factor, tt, 8, 8 * HPC + hh, PIPE)
                p9 = _merge_row(mbar, HDR, d, factor, tt, 9, 9 * HPC + hh, PIPE)
                s815 = _add_rn(_add_rn(_add_rn(p8, p9), zero), zero)
                acc = _add_rn(s07, s815)
            out = acc / denominator
            out = gl.where((denominator > 0) & (sink != float("inf")), out, 0.0)
            gl.store(OUT + (b * H + h) * 512 + d, out.to(gl.bfloat16))


@gluon.jit
def partial_gluon(
    Q,
    K,
    E,
    IDX,
    EI,
    L,
    EL,
    PART,
    MAX,
    SUM,
    QS: gl.constexpr,
    QH: gl.constexpr,
    IS: gl.constexpr,
    EIS: gl.constexpr,
    KP: gl.constexpr,
    KS: gl.constexpr,
    EP: gl.constexpr,
    ES: gl.constexpr,
    NK: gl.constexpr,
    NE: gl.constexpr,
    NT: gl.constexpr,
    KT: gl.constexpr,
    BT: gl.constexpr,
    H: gl.constexpr,
    SCALE: gl.constexpr,
    KTOKENS: gl.constexpr,
    ETOKENS: gl.constexpr,
    COMPENSATE: gl.constexpr,
    SWAP_AB: gl.constexpr,
    DATA_BYTES: gl.constexpr,
    SCALE_BYTES: gl.constexpr,
    TILE: gl.constexpr,
    USE_GDC: gl.constexpr = False,
    FREQS=None,
    POS=None,
    ROPE_Q: gl.constexpr = False,
    KV_BEFORE_WAIT: gl.constexpr = False,
    HQ: gl.constexpr = 16,
    SINK=None,
    OUT=None,
    ST: gl.constexpr = 16,
    ROUNDS: gl.constexpr = 1,
    STAMPS: gl.constexpr = False,
    STAMP=None,
    CLUSTER: gl.constexpr = False,
    XOFF=0,
    XSTATS: gl.constexpr = 0,
    EXTRA_AFTER_WAIT: gl.constexpr = False,
    HG: gl.constexpr = 1,
    NUM_WARPS: gl.constexpr = 4,
    PREP_BEFORE_WAIT: gl.constexpr = False,
    ROPE_SPLIT: gl.constexpr = False,
    PV_ONE_ROUND: gl.constexpr = False,
    ASYNC_MERGE: gl.constexpr = False,
    MERGE_PIPE: gl.constexpr = False,
    SINK_EARLY: gl.constexpr = False,
    SWA_HEAD_AFTER_WAIT: gl.constexpr = False,
):
    # ASYNC_MERGE runs the MMA on the cluster's own heads (H = HQ: 16, or 8 a head group
    # with HG = 2); every other launch on 16 columns with HQ real heads
    gl.static_assert(SWAP_AB and (BT == 64 or BT == 128))
    gl.static_assert(
        (H == 16 and (HQ == H or HQ == 8)) or (ASYNC_MERGE and HQ == H and H * HG == 16)
    )
    gl.static_assert(not EXTRA_AFTER_WAIT or KV_BEFORE_WAIT)
    gl.static_assert(HG == 1 or ASYNC_MERGE)
    gl.static_assert(not (CLUSTER and ASYNC_MERGE))
    gl.static_assert(not PREP_BEFORE_WAIT or (USE_GDC and KV_BEFORE_WAIT))
    gl.static_assert(not SWA_HEAD_AFTER_WAIT or (USE_GDC and KV_BEFORE_WAIT))
    # heads an owner CTA merges
    HPC: gl.constexpr = (H + NT - 1) // NT
    gl.static_assert(not (MERGE_PIPE or SINK_EARLY) or (ASYNC_MERGE and HPC == 1))
    # the push region's mbarrier header
    HDR: gl.constexpr = ((1 + NT) * 8 + 15) // 16 * 16 if MERGE_PIPE else 16
    if CLUSTER:
        # grid (rows * HG * NT): a (row, head group)'s tiles are one cluster, tile t its
        # CTA rank t
        pid = gl.program_id(0)
        b, t = pid // NT, pid % NT
        # the cluster's first phase: every peer has started before any pushes to it
        _cluster_sync(_CLUSTER_ARRIVE_RELAXED)
    elif ASYNC_MERGE:
        pid = gl.program_id(0)
        b, t = pid // NT, pid % NT
    else:
        b, t = gl.program_id(0), gl.program_id(1)
    # the cluster's output rows: [b, HQ heads] of OUT [rows * HG, HQ, 512] = [rows, H, 512]
    ob = b
    if HG > 1:
        # head split: this cluster's group g reads query heads and sinks from g * HQ on
        g = b % HG
        b = b // HG
        Q = Q + g * (HQ * QH)
        SINK = SINK + g * HQ
    if STAMPS:
        sbase = (ob * NT + t) * 16
        _stamp(STAMP, sbase, 0)
        smid = gl.inline_asm_elementwise(
            "mov.u32 $0, %smid;", "=r", [], dtype=gl.int32, is_pure=True, pack=1
        )
        gl.store(STAMP + sbase + 15, smid.to(gl.int64))
    if USE_GDC:
        if not KV_BEFORE_WAIT:
            # tl.extra.cuda.gdc_wait + gdc_launch_dependents; every input is read after the wait.
            gl.inline_asm_elementwise(
                "griddepcontrol.wait; // $0",
                "=r",
                [],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
    if USE_GDC:
        # with ASYNC_MERGE the dependent (wo_a, which streams its weights before its
        # wait) launches once every CTA has started
        if EXTRA_AFTER_WAIT and not ASYNC_MERGE:
            if t < KT:
                gl.inline_asm_elementwise(
                    "griddepcontrol.launch_dependents; // $0",
                    "=r",
                    [],
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )
        else:
            gl.inline_asm_elementwise(
                "griddepcontrol.launch_dependents; // $0",
                "=r",
                [],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
    if ASYNC_MERGE:
        # reads no predecessor output, so it runs before the PDL wait
        mbar = _smem_symbol() + XOFF
        nh = H - t * HPC
        nh = nh - (nh > HPC).to(gl.int32) * (nh - HPC)
        if MERGE_PIPE:
            _merge_pipe_prologue(mbar, t * HPC < H, nh * NT * 8, nh * 512 * 4, NT)
        else:
            _async_merge_prologue(mbar, t * HPC < H, nh * (NT * (512 + 2) * 4))
        sink_early = None
        if SINK_EARLY:
            # the owner's sink (a weight) now, so the merge tail reads no global memory
            sink_early = gl.load(SINK + t, mask=t < H, other=0.0)
    if STAMPS:
        _stamp(STAMP, sbase, 1)
    kv_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NUM_WARPS, 1], [1, 0])
    n = gl.arange(0, BT, gl.SliceLayout(1, kv_layout))
    if t < KT:
        if SWA_HEAD_AFTER_WAIT:
            if t == 0:
                # The window lists positions newest first, so the rows this step's KV
                # store (a PDL predecessor that triggers before it stores) may still be
                # writing are all in tile 0: its indices and KV after the wait. A
                # second wait below returns at once.
                gl.inline_asm_elementwise(
                    "griddepcontrol.wait; // $0",
                    "=r",
                    [],
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )
        at = t * BT + n
        length = gl.load(L + b)
        ids = gl.load(IDX + b * IS + at, at < NK, -1)
        valid = (at < NK) & (at < length) & (ids >= 0) & (ids < KTOKENS)
        kv = _load_v4(
            K,
            gl.maximum(ids, 0),
            valid,
            KP,
            KS,
            kv_layout,
            DATA_BYTES,
            SCALE_BYTES,
            TILE,
        )
    else:
        if USE_GDC and EXTRA_AFTER_WAIT:
            # the selected slots come from the PDL predecessor (the layer's top-k); the
            # combine launches once these tiles are past it
            gl.inline_asm_elementwise(
                "griddepcontrol.wait; // $0",
                "=r",
                [],
                dtype=gl.int32,
                is_pure=False,
                pack=1,
            )
            if not ASYNC_MERGE:
                gl.inline_asm_elementwise(
                    "griddepcontrol.launch_dependents; // $0",
                    "=r",
                    [],
                    dtype=gl.int32,
                    is_pure=False,
                    pack=1,
                )
        at = (t - KT) * BT + n
        length = gl.load(EL + b)
        ids = gl.load(EI + b * EIS + at, at < NE, -1)
        valid = (at < NE) & (at < length) & (ids >= 0) & (ids < ETOKENS)
        kv = _load_v4(
            E,
            gl.maximum(ids, 0),
            valid,
            EP,
            ES,
            kv_layout,
            DATA_BYTES,
            SCALE_BYTES,
            TILE,
        )
    qh = gl.arange(0, H, gl.SliceLayout(1, kv_layout))
    qd = gl.arange(0, 512, gl.SliceLayout(0, kv_layout))
    if PREP_BEFORE_WAIT:
        # the KV tile and the RoPE table are no predecessor's output: into shared memory
        # and registers before the wait
        kv_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [BT, 512],
            gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
            value=kv,
        )
        if ROPE_Q:
            pos = gl.load(POS + b)
            f_idx = pos * 64 + ((qd - 448) // 2) * 2
            cos = gl.load(FREQS + f_idx, qd >= 448, 0.0)[None, :]
            sin = gl.load(FREQS + f_idx + 1, qd >= 448, 0.0)[None, :]
    if USE_GDC and KV_BEFORE_WAIT:
        # Only Q (and with EXTRA_AFTER_WAIT the selected slots) comes from the PDL
        # predecessor; the caller orders the KV rows and the window indices before this
        # launch. A second wait in the extra tiles returns at once.
        gl.inline_asm_elementwise(
            "griddepcontrol.wait; // $0",
            "=r",
            [],
            dtype=gl.int32,
            is_pure=False,
            pack=1,
        )
        if STAMPS:
            _stamp(STAMP, sbase, 2)
    q_ptr = Q + b * QS + qh[:, None] * QH + qd[None, :]
    if HQ < H:
        q = gl.load(q_ptr, (qh < HQ)[:, None], 0.0)
    else:
        q = gl.load(q_ptr)
    if ROPE_Q:
        # The model's interleaved (real, imag) RoPE on the last 64 dims, from the
        # BF16 projection; explicit fmas match the q RoPE kernel's SASS bit for bit:
        # real = fma(xr, cos, -(xi * sin)), imag = fma(xr, sin, xi * cos).
        is_rope = qd >= 448
        if ROPE_SPLIT:
            # a thread holds 8 consecutive dims, so the (d, d ^ 1) pairs are in registers
            x = q.to(gl.float32)
            xe, xo = gl.split(gl.reshape(x, [H, 256, 2]))
            pair = gl.convert_layout(
                gl.reshape(gl.join(xo, xe), [H, 512]), x.type.layout
            )
        else:
            pair_ptr = Q + b * QS + qh[:, None] * QH + (qd ^ 1)[None, :]
            if HQ < H:
                pair = gl.load(pair_ptr, (qh < HQ)[:, None], 0.0).to(gl.float32)
            else:
                pair = gl.load(pair_ptr).to(gl.float32)
            x = q.to(gl.float32)
        if not PREP_BEFORE_WAIT:
            pos = gl.load(POS + b)
            f_idx = pos * 64 + ((qd - 448) // 2) * 2
            cos = gl.load(FREQS + f_idx, is_rope, 0.0)[None, :]
            sin = gl.load(FREQS + f_idx + 1, is_rope, 0.0)[None, :]
        even = (qd % 2 == 0)[None, :]
        rotated = gl.where(
            even, gl.fma(x, cos, -(pair * sin)), gl.fma(pair, sin, x * cos)
        )
        q = gl.where(is_rope[None, :], rotated.to(gl.bfloat16), q)
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [H, 512],
        gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
        value=q,
    )
    if not PREP_BEFORE_WAIT:
        kv_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [BT, 512],
            gl.NVMMASharedLayout(swizzle_byte_width=128, element_bitwidth=16),
            value=kv,
        )
    if STAMPS:
        _stamp(STAMP, sbase, 3)
    score_tmem = allocate_tensor_memory(
        gl.float32, [BT, H], TensorMemoryLayout(block=(BT, H), col_stride=1)
    )
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)
    fence_async_shared()
    tcgen05_mma(kv_smem, q_smem.permute((1, 0)), score_tmem, use_acc=False)
    tcgen05_commit(bar)
    mbarrier.wait(bar, phase=0)
    score_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32,
        (BT, H),
        TensorMemoryLayout(block=(BT, H), col_stride=1),
        NUM_WARPS,
    )
    if STAMPS:
        _stamp(STAMP, sbase, 4)
    scores = score_tmem.load(score_layout) * SCALE
    valid = gl.convert_layout(valid, gl.SliceLayout(1, score_layout))
    scores = gl.where(valid[:, None], scores, -float("inf"))
    mx = gl.max(scores, 0)
    mx = gl.where(mx == -float("inf"), 0.0, mx)
    prob = gl.exp(scores - mx[None, :])
    denom = gl.sum(prob, 0)
    p_hi = prob.to(gl.bfloat16)
    # P^T rows are H bf16: 32 B at 16 columns, 16 B (unswizzled) at 8
    PSW: gl.constexpr = 32 if H == 16 else 0
    p_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [BT, H],
        gl.NVMMASharedLayout(swizzle_byte_width=PSW, element_bitwidth=16),
        value=p_hi,
    )
    if PV_ONE_ROUND and COMPENSATE:
        # p_lo depends only on prob: both halves in shared memory now, the two MMAs back
        # to back (same order, same accumulator) under one commit / wait
        p_lo_smem = gl.allocate_shared_memory(
            gl.bfloat16,
            [BT, H],
            gl.NVMMASharedLayout(swizzle_byte_width=PSW, element_bitwidth=16),
            value=(prob - p_hi.to(gl.float32)).to(gl.bfloat16),
        )
    out_tmem = allocate_tensor_memory(
        gl.float32, [512, H], TensorMemoryLayout(block=(128, H), col_stride=1)
    )
    fence_async_shared()
    tcgen05_mma(kv_smem.permute((1, 0)), p_smem, out_tmem, use_acc=False)
    if PV_ONE_ROUND and COMPENSATE:
        tcgen05_mma(kv_smem.permute((1, 0)), p_lo_smem, out_tmem, use_acc=True)
    tcgen05_commit(bar)
    if MERGE_PIPE:
        _merge_pipe_push_stats(mx, denom, mbar, t, H, HPC, NT, NUM_WARPS, HDR)
    mbarrier.wait(bar, phase=1)
    if COMPENSATE and not PV_ONE_ROUND:
        p_lo = (prob - p_hi.to(gl.float32)).to(gl.bfloat16)
        p_smem.store(p_lo)
        fence_async_shared()
        tcgen05_mma(kv_smem.permute((1, 0)), p_smem, out_tmem, use_acc=True)
        tcgen05_commit(bar)
        mbarrier.wait(bar, phase=0)
    mbarrier.invalidate(bar)
    if STAMPS:
        _stamp(STAMP, sbase, 5)
    out_layout: gl.constexpr = get_tmem_reg_layout(
        gl.float32,
        (512, H),
        TensorMemoryLayout(block=(128, H), col_stride=1),
        NUM_WARPS,
    )
    value = out_tmem.load(out_layout)
    if ASYNC_MERGE:
        if MERGE_PIPE:
            _merge_pipe_push_o(value, mbar, t, H, HPC, NUM_WARPS, HDR)
        else:
            _async_merge_push(value, mx, denom, mbar, t, H, HPC, NT, NUM_WARPS)
        if t * HPC < H:
            _merge_heads(
                mbar,
                SINK,
                OUT,
                ob,
                t,
                NT,
                ST,
                H,
                HPC,
                NUM_WARPS,
                HDR,
                MERGE_PIPE,
                sink_early,
            )
    else:
        hd_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [4, 8], [NUM_WARPS, 1], [1, 0]
        )
        value_hd = gl.convert_layout(value.permute((1, 0)), hd_layout)
        h = gl.arange(0, H, gl.SliceLayout(1, hd_layout))
        d = gl.arange(0, 512, gl.SliceLayout(0, hd_layout))
        stat_layout: gl.constexpr = gl.BlockedLayout([1], [32], [NUM_WARPS], [0])
        hs = gl.arange(0, H, stat_layout)
        part_ptr = PART + ((b * NT + t) * HQ + h[:, None]) * 512 + d[None, :]
        if CLUSTER:
            _cluster_sync(_CLUSTER_WAIT)
            _push_partial_rows(value, mx, denom, t, XOFF, XSTATS, NT, HQ, H)
            if STAMPS:
                _stamp(STAMP, sbase, 6)
            # release the pushes, acquire every peer's
            _cluster_sync(_CLUSTER_ARRIVE)
            _cluster_sync(_CLUSTER_WAIT)
            if STAMPS:
                _stamp(STAMP, sbase, 7)
            _merge_units(SINK, OUT, ob, t, XOFF, XSTATS, NT, ST, HQ, ROUNDS)
            if STAMPS:
                _stamp(STAMP, sbase, 8)
        elif HQ < H:
            gl.store(part_ptr, value_hd, (h < HQ)[:, None])
            gl.store(
                MAX + (b * NT + t) * HQ + hs,
                gl.convert_layout(mx, stat_layout),
                hs < HQ,
            )
            gl.store(
                SUM + (b * NT + t) * HQ + hs,
                gl.convert_layout(denom, stat_layout),
                hs < HQ,
            )
        else:
            gl.store(part_ptr, value_hd)
            gl.store(MAX + (b * NT + t) * H + hs, gl.convert_layout(mx, stat_layout))
            gl.store(SUM + (b * NT + t) * H + hs, gl.convert_layout(denom, stat_layout))
        if STAMPS:
            if not CLUSTER:
                _stamp(STAMP, sbase, 6)
