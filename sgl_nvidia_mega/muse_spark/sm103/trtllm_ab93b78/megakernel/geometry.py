# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# verify_mk (sgl-nvidia-mega): a new file, not from TensorRT-LLM.
"""verify_mk tp16: the TEP group the megakernel build and its host plans are laid out for.

The group is the server's TP group: ``configure(tp_size)`` sets it once per process (``verify_mk.install``, before it
imports any module that reads these shapes; nothing reads the environment). ``RANKS`` is also the build's
``-DMSO_MK_RANKS`` (``library._build``): 8 (TEP8: 16 query heads, 2 KV heads, 32 experts a ring block) or 16 (TEP16:
8 query heads, 1 KV head, 16 experts a ring block). Every rank-derived shape of the host code follows it; at 8 every
value is the TEP8 code's. Reading a shape before ``configure`` raises.
"""

#: The TEP groups the build is laid out for
RANKS_BUILT = (8, 16)
HEAD_DIM = 64
EXPERTS = 256
#: verify_mk tp16: the experts stage's expert-parallel split of the RANKS-rank group, ``RANKS = EP x ETP``: EP ring
#: blocks of whole experts, each expert's intermediate split ETP ways. Only ETP = 1 (EP = RANKS) is built: an eTP split
#: needs the FC tile geometry and byte cut at I / ETP, a cross-rank h exchange (row split) or a per-slot combine hop
#: (K split) ahead of the post-expert norm, and expert stacks sliced along I (notes/kernels/mega_tep16.md, eTP).
ETP = 1
EXPERT_INTER = 4096 // ETP  # an expert's intermediate rows on a rank

_configured = None


def shapes(ranks: int) -> dict:
    """The rank-derived shapes of a TEP group of ``ranks``."""
    if ranks not in RANKS_BUILT:
        raise ValueError(f"a TEP group of {ranks}: the megakernel is built for {list(RANKS_BUILT)}")
    q_heads, kv_heads = 128 // ranks, 16 // ranks
    return dict(
        RANKS=ranks,
        Q_HEADS=q_heads,  # query heads of a rank
        KV_HEADS=kv_heads,  # KV heads of a rank
        O_COLS=q_heads * HEAD_DIM,  # the rank's o_proj input width (= its residual K slice of 8192)
        QKV_ROWS=(2 * q_heads + 2 * kv_heads) * HEAD_DIM,  # the rank's QKV projection rows
        LOCAL_EXPERTS=EXPERTS // ranks,  # router rows / ring block experts of a rank
        POOL_LOCAL=4096 // ranks,  # the rank's pool rows
        UNPOOL_LOCAL=8192 // ranks,  # the rank's unpool rows
        # The library build's suffix (extension names): empty at 8, so the TEP8 builds keep their names.
        BUILD_SUFFIX="" if ranks == 8 else f"_r{ranks}",
        EP=ranks // ETP,
    )


_NAMES = frozenset(shapes(RANKS_BUILT[0]))


def configure(ranks: int) -> None:
    """Lay the host code out for a TEP group of ``ranks`` (the server's TP size). Once per process: the modules that
    read these shapes keep them from their import on."""
    global _configured
    ranks = int(ranks)
    if _configured is not None:
        if _configured != ranks:
            raise RuntimeError(f"the megakernel geometry is laid out for {_configured} ranks, not {ranks}")
        return
    globals().update(shapes(ranks))
    _configured = ranks


def configured():
    """The TEP group ``configure`` set, or None."""
    return _configured


def __getattr__(name: str):
    if name in _NAMES:
        raise RuntimeError(
            f"geometry.{name} is read before geometry.configure(ranks): the TEP group is the server's TP size, set by "
            "verify_mk.install before it imports the megakernel's host code"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
