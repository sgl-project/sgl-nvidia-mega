# SPDX-License-Identifier: Apache-2.0
"""A DCP sparse-verify layer's index-K as the side output of its MLA query, the way decode stores it.

A sparse verify layer writes the index keys of its rows before it scores them. Here the key projection is 128 more
rows of the input projection's packed weight ([qkv-a | gate | index-K], ../projection_storage.py), and the
LayerNorm, the FP8 quantisation and the store belong to the architecture directory's folded MLA query
(``folded_index``; a negative slot is skipped). Under DCP the query's write slots are the rank's local slots
(position p on rank p % size at row p // size, -1 elsewhere), so each rank stores the keys it owns. The layer's
index-key writer then launches nothing in a sparse step, and the scoring waits for the MLA query (verify.py).

Not the stock chain's bytes: the split-K projection adds the 7168 products in another FP32 order, and the query
holds another compilation of the LayerNorm.
"""

import torch

from sgl_nvidia_mega.kimi_k31 import targets
from sgl_nvidia_mega.kimi_k31.k3.projection_storage import rank_heads

from ..projection_storage import pitch
from ..verify_contract import verify_keys

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
}


def served(dcp_size, widths, target):
    """Whether a server's sparse verify layers take index-K from the MLA query: under DCP, where the architecture
    directory's folded query serves every row count of the server (``widths``). Only the configuration enters, so
    every rank decides alike. Row counts are not mixed: the projection has one pitch a server."""
    return dcp_size > 1 and max(widths) <= target.folded_verify_rows


def pack(layers):
    """The layers' projection weights, every sparse layer's [qkv-a | gate] rows followed by its key projection
    ([pitch, 7168] BF16). ``layers``: the verify weight records (``attention_kind`` 0 = MLA; ``attention[0]`` the
    projection weight, ``attention[7]`` the key projection). A copy a sparse layer: the records hold the two
    weights apart, and the host keeps its own. SGLang runs the build before the KV pools exist, so the copies are
    in the memory the pools are sized after."""
    return tuple(
        record.attention[0]
        if record.attention_kind != 0
        else torch.cat((record.attention[0].detach(), record.attention[7].detach()))
        for record in layers
    )


def build_options(weights, dcp_size):
    """``BuiltK31Verify``'s further arguments where the server is ``served``, as decode's provider build takes
    them (the packed weights, their pitch, the folded MLA); {} elsewhere. ``weights``: the VerifyWeights."""
    keys = verify_keys(weights.query_width, weights.request_batches)
    if not served(dcp_size, [rows for _, _, rows in keys], targets.current()):
        return {}
    from sglang.srt.runtime_context import get_parallel

    return dict(
        projection_weights=pack(weights.layers),
        mla_pitch=pitch(rank_heads(int(get_parallel().tp_size))),
        mla_factory=targets.module("folded_index").PreparedIndexMla,
    )
