# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-3 drafter tactic tables (TP8 rank-0 drafter shapes, M = 8 x B).

PIN[op][M] = ("d"|"b", mma_m, mma_n, split_k, stages)   (see kern.py)
CC[M] / GU[M] = (mma_m, mma_n, split_k, stages)          conv_coef / gate_up_silu (batch_splitk family)

The drafter runs set D3C (SET). The other sets are the candidates it was chosen from; every row of every set is
compiled at load (all_rows), as the served plugin did.
"trt": TRT-LLM sm_103__tep SPLITK_TACTICS + MULTI_REQUEST_CELLS_TP8 (fixed_low_m_gemm.py; TRT keys are (M, K, N)),
M 8..32 only; CC uses TRT's kp row at that M and GU its gate_up row (as TRT's drafter does).
"""

from __future__ import annotations

OPS = ("kp", "qkv", "o", "gu", "dn")
# op -> (N, K) per rank at TP8
SHAPES = {
    "kp": (2048, 8192),
    "qkv": (1280, 8192),
    "o": (8192, 1024),
    "gu": (7168, 8192),
    "dn": (8192, 3584),
}

TRT = {
    "pin": {
        "kp": {
            8: ("d", 64, 8, 4, 10),
            16: ("d", 64, 16, 4, 10),
            24: ("d", 64, 16, 2, 11),
            32: ("d", 64, 16, 2, 11),
        },
        "qkv": {
            8: ("d", 64, 16, 4, 9),
            16: ("d", 64, 16, 4, 10),
            24: ("b", 64, 32, 4, 9),
            32: ("b", 64, 32, 4, 9),
        },
        "o": {
            8: ("d", 128, 8, 1, 6),
            16: ("b", 128, 16, 1, 6),
            24: ("b", 128, 32, 1, 5),
            32: ("d", 64, 32, 1, 8),
        },
        "dn": {
            8: ("d", 64, 8, 1, 12),
            16: ("d", 64, 16, 1, 11),
            24: ("d", 64, 32, 1, 9),
            32: ("b", 64, 32, 1, 9),
        },
        "gu": {
            8: ("d", 128, 8, 2, 6),
            16: ("b", 128, 16, 2, 6),
            24: ("b", 128, 32, 2, 5),
            32: ("b", 128, 32, 2, 5),
        },
    },
    "cc": {
        8: (64, 8, 4, 10),
        16: (64, 16, 4, 10),
        24: (64, 16, 2, 11),
        32: (64, 16, 2, 11),
    },
    "gu": {
        8: (128, 8, 2, 6),
        16: (128, 16, 2, 6),
        24: (128, 32, 2, 5),
        32: (128, 32, 2, 5),
    },
}

# sw1: per-op isolated sweep winners at M16-32; kp / gu pins stay TRT's.
SW1 = {
    "pin": {
        "kp": dict(TRT["pin"]["kp"]),
        "gu": dict(TRT["pin"]["gu"]),
        "qkv": {
            16: ("d", 64, 16, 4, 9),
            24: ("b", 64, 32, 4, 9),
            32: ("b", 64, 32, 4, 9),
        },
        "dn": {24: ("b", 64, 24, 1, 10), 32: ("b", 64, 32, 1, 9)},
        "o": {16: ("b", 64, 16, 1, 6)},
    },
    "cc": {16: (64, 16, 4, 10), 24: (64, 16, 2, 11), 32: (64, 16, 2, 11)},
    "gu": {16: (64, 16, 1, 11), 24: (64, 24, 1, 10), 32: (128, 32, 2, 5)},
}

# sw2: isolated sweep winners at M8-64, pruned by a chain-with-neighbours ablation: no o / dn pins, kp / gu pins only
# where conv_coef / gate_up_silu do not cover, no gate_up_silu at M8.
SW2 = {
    "pin": {
        "qkv": {
            8: ("d", 64, 16, 4, 9),
            16: ("d", 64, 16, 4, 9),
            24: ("b", 64, 32, 4, 9),
            32: ("b", 64, 32, 4, 9),
            40: ("b", 64, 40, 4, 8),
            48: ("b", 64, 48, 4, 7),
            56: ("b", 64, 56, 4, 7),
            64: ("b", 64, 64, 4, 6),
        },
        "kp": {
            40: ("b", 64, 40, 4, 6),
            48: ("b", 64, 48, 4, 6),
            56: ("b", 64, 56, 4, 6),
            64: ("b", 64, 64, 4, 6),
        },
        "gu": {
            40: ("b", 64, 40, 1, 8),
            48: ("b", 64, 48, 1, 8),
            56: ("b", 128, 64, 2, 4),
            64: ("b", 128, 64, 2, 4),
        },
    },
    "cc": {
        8: (64, 8, 4, 12),
        16: (64, 16, 4, 10),
        24: (64, 16, 2, 11),
        32: (64, 16, 2, 11),
        40: (64, 16, 1, 11),
        48: (64, 16, 1, 11),
        56: (64, 16, 1, 11),
        64: (64, 16, 1, 11),
    },
    "gu": {
        16: (64, 16, 1, 11),
        24: (64, 24, 1, 10),
        32: (128, 32, 2, 5),
        40: (64, 40, 1, 8),
        48: (128, 48, 2, 4),
        56: (64, 56, 1, 7),
        64: (64, 64, 1, 6),
    },
}
# sw2k: sw2 without conv_coef at M40-64 (kp pin + Triton conv there)
SW2K = {
    "pin": SW2["pin"],
    "cc": {m: t for m, t in SW2["cc"].items() if m <= 32},
    "gu": SW2["gu"],
}

# d3a: sw2 minus the M8 qkv pin (single pins break the stock kernels' PDL chain; they pay only inside the bundle).
D3A = {
    "pin": {
        "qkv": {m: t for m, t in SW2["pin"]["qkv"].items() if m != 8},
        "kp": SW2["pin"]["kp"],
        "gu": SW2["pin"]["gu"],
    },
    "cc": SW2["cc"],
    "gu": SW2["gu"],
}

# d3b: d3a minus qkv M16, plus M72-128 rows (B9-16): qkv M72/80/96, kp pins M72-128 (used where conv_coef is
# untabled), gu pins M72/80, gus M72/80, cc M72-128. d3bk = d3b without conv_coef at M72-128 (kp pin + Triton conv).
_HI_QKV = {72: ("b", 64, 72, 4, 6), 80: ("b", 64, 80, 4, 5), 96: ("b", 64, 32, 2, 9)}
_HI_KP = {
    72: ("b", 64, 72, 4, 6),
    80: ("b", 64, 40, 2, 8),
    96: ("b", 64, 48, 2, 7),
    112: ("b", 64, 56, 2, 7),
    128: ("b", 64, 64, 2, 6),
}
_HI_GU = {72: ("b", 64, 72, 1, 6), 80: ("b", 64, 80, 1, 6)}
D3B = {
    "pin": {
        "qkv": {**{m: t for m, t in D3A["pin"]["qkv"].items() if m != 16}, **_HI_QKV},
        "kp": {**D3A["pin"]["kp"], **_HI_KP},
        "gu": {**D3A["pin"]["gu"], **_HI_GU},
    },
    "cc": {**D3A["cc"], **{m: (64, 32, 1, 9) for m in (72, 80, 96, 112, 128)}},
    "gu": {**D3A["gu"], 72: (64, 72, 1, 6), 80: (128, 80, 2, 3)},
}
D3BK = {
    "pin": D3B["pin"],
    "cc": {m: t for m, t in D3B["cc"].items() if m <= 64},
    "gu": D3B["gu"],
}

# d3c (the served set): d3bk (kp pin + Triton conv beats conv_coef at M72-128) plus kp / qkv pins at M88 / 104 / 120
# borrowed from the next tabled M (no qkv pin at M120), no gate_up_silu at M96+.
D3C = {
    "pin": {
        "qkv": {
            **D3BK["pin"]["qkv"],
            88: ("b", 64, 32, 2, 9),
            104: ("b", 64, 56, 2, 7),
        },
        "kp": {
            **D3BK["pin"]["kp"],
            88: ("b", 64, 48, 2, 7),
            104: ("b", 64, 56, 2, 7),
            120: ("b", 64, 64, 2, 6),
        },
        "gu": D3BK["pin"]["gu"],
    },
    "cc": D3BK["cc"],
    "gu": D3BK["gu"],
}

SETS = {
    "trt": TRT,
    "sw1": SW1,
    "sw2": SW2,
    "sw2k": SW2K,
    "d3a": D3A,
    "d3b": D3B,
    "d3bk": D3BK,
    "d3c": D3C,
}
SET = "d3c"


def pin(op: str, m: int):
    return SETS[SET]["pin"].get(op, {}).get(m)


def cc(m: int):
    return SETS[SET]["cc"].get(m)


def gu(m: int):
    return SETS[SET]["gu"].get(m)


def all_rows():
    """Every distinct (kind, op, M, tactic) of every set (for precompile)."""
    out = set()
    for s in SETS.values():
        for op, ms in s["pin"].items():
            for m, t in ms.items():
                out.add(("gemm", op, m, tuple(t)))
        for m, t in s["cc"].items():
            out.add(("cc", "kp", m, tuple(t)))
        for m, t in s["gu"].items():
            out.add(("gu", "gu", m, tuple(t)))
    return sorted(out, key=repr)
