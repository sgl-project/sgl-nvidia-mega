# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""The K3.1 corrector pool head's lm_head shard GEMM on the split-K projection
(kimi_k31/dflash/head.py: ``vocab_tactic``, ``CorrectorPoolHead.logits``) on one SM103 GPU.

For the TP8 shard of Kimi K3.1 (20480 x 7168 BF16) and every batch the draft graphs
capture at K4 (block 5) and K7 (block 8), B1..8:

- the split-K logits of the slot rows are as close to an FP32 evaluation as cuBLAS's
  (rel L2, and the worst logit error in BF16 units at its row's RMS, against cuBLAS's);
- ``select_rank`` over the strided slot view of the block rows' logits (what the head
  passes) writes the same published row, bit for bit, as over a contiguous copy;
- replayed in a CUDA graph after an L2 flush, the split-K GEMM over the block rows and
  cuBLAS over the slot rows are timed (informational; the head's choice is measured in
  the engine).

Run by hand: ``python test/unit/test_kimi_k31_pool_head_gemm.py``; under pytest it
skips without an SM103 GPU.
"""

import pytest
import torch
import torch.nn.functional as F

H, SHARD, POOL = 7168, 20480, 2048
BLOCKS = {5: (1, 2, 3, 4, 8), 8: (1, 2, 3, 4, 8)}
BF = torch.bfloat16


def _timed(fn, flush, reps=30):
    graph, s = torch.cuda.CUDAGraph(), torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        with torch.cuda.graph(graph, stream=s):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    times = []
    for _ in range(reps):
        flush.zero_()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    times.sort()
    return times[len(times) // 2]


def run():
    from sgl_nvidia_mega.kimi_k31.dflash.head import vocab_tactic
    from sgl_nvidia_mega.kimi_k31.sm103.draft.pool_select import select_rank
    from sgl_nvidia_mega.kimi_k31.sm103.k3.gemm.projection import PreparedProjection

    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(7)
    weight = (torch.randn(SHARD, H, generator=g, device=dev) * 0.02).to(BF)
    w32 = weight.float()
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
    failures, lines = [], []
    for block, batches in BLOCKS.items():
        slots = block - 1
        rows_all = sorted(block * b for b in batches)
        gemm = PreparedProjection(
            weight, {r: vocab_tactic(r) for r in rows_all}
        ).prepare()
        # (every width is timed; the head serves split-K up to VOCAB_SPLITK_MAX_ROWS)
        for bs in batches:
            rows = bs * block
            hidden = torch.randn(rows, H, generator=g, device=dev).to(BF)
            logits = torch.empty(rows, SHARD, dtype=BF, device=dev)
            gemm.run(hidden, logits)
            local = logits.view(bs, block, SHARD)[:, 1:]
            slot_hidden = hidden.view(bs, block, H)[:, 1:].reshape(bs * slots, H)
            cublas = F.linear(slot_hidden, weight).view(bs, slots, SHARD)
            exact = F.linear(slot_hidden.float(), w32).view(bs, slots, SHARD)
            rel = float((local.float() - exact).norm() / exact.norm())
            rel_cublas = float((cublas.float() - exact).norm() / exact.norm())
            # in BF16 units at each row's RMS logit (near-zero logits have no useful ulp)
            ulp = exact.pow(2).mean(-1, keepdim=True).sqrt() * 2.0**-8
            worst = float(((local.float() - exact).abs() / ulp).max())
            worst_cublas = float(((cublas.float() - exact).abs() / ulp).max())
            differ = float((local != cublas).float().mean())
            # the selection over the strided view == over a contiguous copy
            k = POOL
            row_a = torch.empty(bs, (slots + 2) * k, dtype=BF, device=dev)
            row_b = torch.empty_like(row_a)
            select_rank(local, row_a, num_org=SHARD, vocab_start=0, k=k)
            select_rank(local.contiguous(), row_b, num_org=SHARD, vocab_start=0, k=k)
            torch.cuda.synchronize()
            same = torch.equal(row_a.view(torch.int16), row_b.view(torch.int16))
            t_splitk = _timed(lambda: gemm.run(hidden, logits), flush)
            t_cublas = _timed(lambda: F.linear(slot_hidden, weight), flush)
            key = f"block {block} bs {bs} rows {rows} tactic {vocab_tactic(rows)}"
            lines.append(
                f"{key}: rel vs FP32 split-K {rel:.3e} cuBLAS {rel_cublas:.3e}; worst "
                f"{worst:.2f} (cuBLAS {worst_cublas:.2f}) BF16 units; logits != cuBLAS {differ:.4%}; select strided == "
                f"contiguous {same}; graph us split-K {t_splitk:.1f} cuBLAS {t_cublas:.1f}"
            )
            print(lines[-1], flush=True)
            if worst > 2 * worst_cublas + 1:
                failures.append(
                    f"{key}: a logit {worst:.2f} BF16 units off (cuBLAS {worst_cublas:.2f})"
                )
            if rel > 2 * rel_cublas + 1e-4:
                failures.append(f"{key}: rel {rel:.3e} vs cuBLAS {rel_cublas:.3e}")
            if not same:
                failures.append(f"{key}: select over the strided view differs")
    return failures


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="an SM103 GPU (GB300)",
)
def test_pool_head_gemm():
    failures = run()
    assert not failures, failures


if __name__ == "__main__":
    failures = run()
    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))
    print("PASSED", flush=True)
