# SPDX-License-Identifier: Apache-2.0
"""The corrector rollout's two products over the draft hidden on MK split-K GEMMs
(``kimi_k31/sm103/draft/pool_head.CorrectorHiddenProducts``) against SGLang's own
(``TransformerCorrector.one_launch_inputs``: ``F.linear`` in FP32 over the BF16 values, and
``input_hidden`` in BF16), on one SM100-family GPU, at the served shapes (hidden 7168,
embed_proj[0] [256, 7168 + 256], input_hidden [256, 7168], 8 rows per request):

- batch 1 and 2 (the rows after the first anchor; batch 2 drops the second anchor row);
- ``hidden_part`` within FP32 summation-order error of the FP32 reference (relative to the
  sum of |terms| of each output), ``hidden_query`` within one BF16 ulp of SGLang's;
- the outputs are contiguous [B, 7, 256] with the dtypes the rollout kernel checks;
- a CUDA graph replay of both GEMMs (as in the draft graph) gives the eager outputs bitwise;
- an unprepared batch returns None.

Run with ``python -m pytest test/unit/test_kimi_k31_corrector_products.py``.
"""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10),
    reason="Requires SM100/SM103 (tcgen05 split-K GEMM)",
)

HIDDEN, STATE, EMB, WIDTH, ROWS = 7168, 256, 256, 256, 8


def _weights(device):
    gen = torch.Generator(device=device).manual_seed(7)
    head = (
        0.02 * torch.randn(EMB, HIDDEN + STATE, generator=gen, device=device)
    ).bfloat16()
    query = (0.02 * torch.randn(WIDTH, HIDDEN, generator=gen, device=device)).bfloat16()
    return head, query


def _reference(hidden, head, query, bs):
    slots = hidden.view(bs, ROWS, -1)[:, 1:]
    part = F.linear(slots.float(), head[:, :HIDDEN].float())
    bound = F.linear(slots.float().abs(), head[:, :HIDDEN].float().abs())
    return part, bound, F.linear(slots, query)


def test_corrector_products():
    from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_head import CorrectorHiddenProducts

    device = torch.device("cuda", torch.cuda.current_device())
    head, query = _weights(device)
    products = CorrectorHiddenProducts(
        head[:, :HIDDEN], query, batch_sizes=(1, 2), rows_per_request=ROWS
    )
    gen = torch.Generator(device=device).manual_seed(11)
    for bs in (1, 2):
        hidden = torch.randn(bs * ROWS, HIDDEN, generator=gen, device=device).bfloat16()
        part, hq = products(hidden)
        torch.cuda.synchronize()
        assert (
            part.shape == (bs, ROWS - 1, EMB)
            and part.dtype == torch.float32
            and part.is_contiguous()
        )
        assert (
            hq.shape == (bs, ROWS - 1, WIDTH)
            and hq.dtype == torch.bfloat16
            and hq.is_contiguous()
        )
        assert part.stride(0) == (ROWS - 1) * EMB and hq.stride(0) == (ROWS - 1) * WIDTH
        ref_part, bound, ref_hq = _reference(hidden, head, query, bs)
        err = ((part - ref_part).abs() / bound).max().item()
        assert err < 1e-5, f"B{bs}: hidden_part error {err:.2e} of the summed |terms|"
        # One BF16 ulp at the reference value: 2^(exponent - 8) for a mantissa in [0.5, 1).
        ulp = torch.ldexp(
            torch.ones_like(ref_hq.float()), torch.frexp(ref_hq.float())[1] - 8
        )
        q_err = ((hq.float() - ref_hq.float()).abs() / ulp).max().item()
        same = (hq == ref_hq).float().mean().item()
        assert q_err <= 1.0, f"B{bs}: hidden_query off by {q_err:.2f} BF16 ulp"
        print(
            f"B{bs}: hidden_part max error {err:.2e} of sum|terms|; hidden_query max {q_err:.2f} ulp, "
            f"{100 * same:.2f} % bitwise equal to SGLang's"
        )

        # As in the draft graph: captured once, replayed; outputs bitwise the eager ones.
        eager = (part.clone(), hq.clone())
        stream = torch.cuda.Stream(device)
        with torch.cuda.stream(stream):
            products(hidden)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = products(hidden)
        products.part_out.zero_()
        products.query_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured[0], eager[0]) and torch.equal(captured[1], eager[1])

    assert products(torch.randn(3 * ROWS, HIDDEN, device=device).bfloat16()) is None


if __name__ == "__main__":
    test_corrector_products()
    print("CORRECTOR_PRODUCTS PASS")
