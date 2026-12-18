# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import unittest
from types import SimpleNamespace

import msgspec
import torch
from sglang.test.test_utils import CustomTestCase

from sgl_nvidia_mega.deepseek_v41.dspark.kernels import static_accept_tail as sat
from sgl_nvidia_mega.deepseek_v41.dspark.kernels.static_accept_tail import (
    SampledAccept,
    TailFold,
    static_accept_tail_torch,
)
from sgl_nvidia_mega.deepseek_v41.dspark.verify import (
    VerifyEpilogue as DsparkVerifyEpilogue,
)

BS, STRIDE, VOCAB = 3, 5, 50


class _RecordingTpSync:
    def __init__(self):
        self.calls = []

    def sync(self, site, values):
        self.calls.append((site, values.clone()))
        return values


def _greedy_inputs():
    torch.manual_seed(0)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    target_predict = torch.randint(0, VOCAB, (BS, STRIDE))
    # Rows match the drafts for 0, 2 and all positions.
    target_predict[1, :2] = candidates[1, 1:3]
    target_predict[2, :-1] = candidates[2, 1:]
    logits = torch.randn(BS * STRIDE, VOCAB)
    logits.scatter_(1, target_predict.view(-1, 1), 100.0)
    prefix_lens = torch.tensor([7, 11, 13], dtype=torch.int64)
    return candidates, logits, prefix_lens


class _NoSiteTpSync(_RecordingTpSync):
    def enabled(self, site):
        return False


def _verify_out(logits):
    # A static verify graph's output always carries the target hidden states.
    return SimpleNamespace(
        next_token_logits=logits,
        hidden_states=logits.new_zeros(logits.shape[0], 4),
    )


def _verify_batch(candidates, prefix_lens):
    rows = candidates.numel()
    return SimpleNamespace(
        batch_size=BS,
        input_ids=candidates.view(-1),
        seq_lens=prefix_lens,
        req_pool_indices=torch.arange(BS, device=candidates.device),
        out_cache_loc=candidates.new_zeros(rows),
        positions=candidates.new_zeros(rows),
    )


class TestFusedStaticAcceptTail(CustomTestCase):
    """fused accept tail: the one-launch accept tail (the Triton kernel on
    CUDA) writes what the static epilogue's separate ops write."""

    def _static_accept(self, *, fused, simulated, tp_sync, device="cpu"):
        candidates, logits, prefix_lens = (t.to(device) for t in _greedy_inputs())
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device=device,
            tp_sync=tp_sync,
            simulated_num_correct_drafts=simulated,
            fused_accept_tail=fused,
        )
        epilogue._static_epilogue(
            _verify_out(logits), _verify_batch(candidates, prefix_lens)
        )
        return epilogue

    def test_fused_matches_separate_ops(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            for simulated in (None, torch.tensor([1], device=device)):
                with self.subTest(device=device, simulated=simulated is not None):
                    kw = dict(simulated=simulated, device=device)
                    fused = self._static_accept(
                        fused=True, tp_sync=_NoSiteTpSync(), **kw
                    )
                    self.assertTrue(fused._fused_accept_tail)
                    separate = self._static_accept(
                        fused=False, tp_sync=_NoSiteTpSync(), **kw
                    )
                    got = msgspec.structs.asdict(fused.read_accept(BS))
                    ref = msgspec.structs.asdict(separate.read_accept(BS))
                    for field, value in ref.items():
                        self.assertTrue(torch.equal(got[field], value), field)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTailFoldKernel(CustomTestCase):
    """The fused accept tail's fold (FutureMap scatters, block accept lengths, engram
    history, deferred draft-KV staging with zeros past the batch) equals the separate
    ops (static_accept_tail_torch's fold reference) bit for bit."""

    T, VOCAB, POOL, HISTORY = 6, 4096, 16, 5

    def _case(self, bs, max_bs, seed, *, slot):
        dev, T = "cuda", self.T
        gen = torch.Generator(device=dev).manual_seed(seed)
        candidates = torch.randint(0, self.VOCAB, (bs, T), device=dev, generator=gen)
        target = candidates.clone()
        target[:, :-1] = candidates[:, 1:]
        # Mismatch at a per-row column so the accept lengths differ.
        for row in range(bs):
            col = row % T
            if col < T - 1:
                target[row, col] = (target[row, col] + 1) % self.VOCAB
        verify_lens = torch.full((bs,), T, dtype=torch.int64, device=dev)
        verify_lens[-1] = 0  # a padded row: no history commit
        kw = dict(
            candidates=candidates,
            target_predict=target.view(-1),
            seq_lens=torch.randint(100, 200, (bs,), device=dev, generator=gen),
            verify_lens=verify_lens,
            gate=torch.ones((1,), dtype=torch.int32, device=dev),
        )
        rpi = torch.randperm(self.POOL, device=dev, generator=gen)[:bs]
        rows = max_bs * T

        def outs():
            fold = TailFold(
                req_pool_indices=rpi,
                relay_new_seq_lens=torch.zeros(
                    self.POOL, dtype=torch.int64, device=dev
                ),
                relay_output_tokens=torch.zeros(
                    self.POOL, dtype=torch.int64, device=dev
                ),
                block_accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
                history=torch.arange(
                    self.POOL * self.HISTORY, dtype=torch.int64, device=dev
                ).view(self.POOL, self.HISTORY),
                cache_loc=torch.arange(bs * T, device=dev) + 1000,
                positions=torch.arange(bs * T, device=dev) + 70,
                stage_loc=torch.full((rows,), -1, dtype=torch.int64, device=dev),
                stage_pos=torch.full((rows,), -1, dtype=torch.int64, device=dev),
                stage_slot=(
                    torch.full((rows,), -1, dtype=torch.int64, device=dev)
                    if slot
                    else None
                ),
                stage_lens=torch.full((max_bs,), 7, dtype=torch.int32, device=dev),
            )
            return fold, dict(
                num_correct_drafts_out=torch.zeros(bs, dtype=torch.int64, device=dev),
                bonus_out=torch.zeros(bs, dtype=torch.int64, device=dev),
                cap_trim_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
                accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
                new_seq_lens_out=torch.zeros(bs, dtype=torch.int64, device=dev),
                out_tokens_out=torch.zeros(bs, T, dtype=torch.int64, device=dev),
                gated_commit_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
            )

        return kw, outs

    def test_fold_matches_the_separate_ops(self):
        for bs, max_bs in ((1, 4), (3, 3), (5, 8)):
            for slot in (False, True):
                with self.subTest(bs=bs, max_bs=max_bs, slot=slot):
                    kw, outs = self._case(bs, max_bs, 13 * bs + slot, slot=slot)
                    fold_ref, ref = outs()
                    fold_got, got = outs()
                    static_accept_tail_torch(**kw, **ref, fold=fold_ref)
                    sat._static_accept_tail_triton(
                        **kw,
                        **got,
                        simulated_num_correct_drafts=None,
                        bonus_parts=None,
                        fold=fold_got,
                        sampled=None,
                    )
                    torch.cuda.synchronize()
                    for name in ref:
                        self.assertTrue(torch.equal(got[name], ref[name]), name)
                    for name in TailFold.__struct_fields__:
                        want = getattr(fold_ref, name)
                        if want is not None:
                            self.assertTrue(
                                torch.equal(getattr(fold_got, name), want), name
                            )
                    self.assertTrue(bool((fold_got.stage_lens[bs:] == 0).all()))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSampledAcceptTail(CustomTestCase):
    """The fused accept tail with a sampled accept: the Triton kernel's insert (the
    capped length's bonus, else the resample's argmax over its per-block maxima, NaN
    maxima skipped), cap trims, block accept lengths and counter advance equal the
    torch reference, with and without the simulated length and bonus partials."""

    T, BLOCKS, NSPLIT, VOCAB = 6, 5, 4, 4096

    def _case(self, bs, seed, *, sim, parts):
        T, dev = self.T, "cuda"
        gen = torch.Generator(device=dev).manual_seed(seed)
        candidates = torch.randint(0, self.VOCAB, (bs, T), device=dev, generator=gen)
        raw = torch.randint(0, T, (bs,), device=dev, generator=gen).to(torch.int32)
        capped = torch.minimum(
            raw, torch.randint(0, T, (bs,), device=dev, generator=gen).to(torch.int32)
        )
        res_max = torch.randn(bs, self.BLOCKS, device=dev, generator=gen)
        res_max[0, 1] = float("nan")
        res_max[-1, -1] = res_max[-1].max()  # a tie: the lowest block wins
        state = SampledAccept(
            raw_len=raw,
            correct_len=capped,
            cap_trim_lens=raw - capped,
            res_max=res_max,
            res_arg=torch.randint(
                0, self.VOCAB, (bs, self.BLOCKS), device=dev, generator=gen
            ),
            counter=torch.zeros(1, dtype=torch.int64, device=dev),
        )
        kw = dict(
            candidates=candidates,
            target_predict=candidates,
            seq_lens=torch.randint(100, 200, (bs,), device=dev, generator=gen),
            verify_lens=torch.full((bs,), T, dtype=torch.int64, device=dev),
            gate=torch.ones((1,), dtype=torch.int32, device=dev),
            simulated_num_correct_drafts=(
                torch.full((1,), 2, dtype=torch.int64, device=dev) if sim else None
            ),
            bonus_parts=(
                (
                    torch.randn(bs, self.NSPLIT, device=dev, generator=gen),
                    torch.randint(
                        0, self.VOCAB, (bs, self.NSPLIT), device=dev, generator=gen
                    ),
                    self.VOCAB,
                )
                if parts
                else None
            ),
        )
        return state, kw

    def _outs(self, bs, dev="cuda"):
        pool = bs + 3
        fold = TailFold(
            req_pool_indices=torch.arange(bs, device=dev) + 2,
            relay_new_seq_lens=torch.zeros(pool, dtype=torch.int64, device=dev),
            relay_output_tokens=torch.zeros(pool, dtype=torch.int64, device=dev),
            block_accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
        )
        return fold, dict(
            num_correct_drafts_out=torch.zeros(bs, dtype=torch.int64, device=dev),
            bonus_out=torch.zeros(bs, dtype=torch.int64, device=dev),
            cap_trim_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
            accept_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
            new_seq_lens_out=torch.zeros(bs, dtype=torch.int64, device=dev),
            out_tokens_out=torch.zeros(bs, self.T, dtype=torch.int64, device=dev),
            gated_commit_lens_out=torch.zeros(bs, dtype=torch.int32, device=dev),
        )

    def test_sampled_tail_matches_reference(self):
        for bs in (1, 3, 8):
            for sim, parts in ((False, False), (True, True), (True, False)):
                with self.subTest(bs=bs, sim=sim, parts=parts):
                    state, kw = self._case(
                        bs, 7 * bs + sim + 2 * parts, sim=sim, parts=parts
                    )
                    ref_state = SampledAccept(
                        **{
                            k: getattr(state, k).clone()
                            for k in SampledAccept.__struct_fields__
                        }
                    )
                    fold_ref, ref = self._outs(bs)
                    fold_got, got = self._outs(bs)
                    static_accept_tail_torch(
                        **kw, **ref, fold=fold_ref, sampled=ref_state
                    )
                    sat._static_accept_tail_triton(
                        **kw, **got, fold=fold_got, sampled=state
                    )
                    torch.cuda.synchronize()
                    for name in ref:
                        self.assertTrue(torch.equal(got[name], ref[name]), name)
                    for name in (
                        "relay_new_seq_lens",
                        "relay_output_tokens",
                        "block_accept_lens_out",
                    ):
                        self.assertTrue(
                            torch.equal(
                                getattr(fold_got, name), getattr(fold_ref, name)
                            ),
                            name,
                        )
                    self.assertEqual(int(state.counter), 1)
                    self.assertEqual(int(ref_state.counter), 1)
                    # Block accept lengths are commit + cap trim; the trim is the
                    # rejection's.
                    self.assertTrue(
                        torch.equal(got["cap_trim_lens_out"], state.cap_trim_lens)
                    )
