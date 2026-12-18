# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Kimi K3.1 ReplaySSM records in the dtype SGLang's pool declares (BF16 or FP32).

CPU: the KDA verify's pool admission (every reason), its compile keys, the KDA commit's
record check and dispatch, the spec's commit gate and its record log. CUDA (SM100+, skipped
elsewhere): the verify kernel's FP32 records against its BF16 records, and the KDA commit
against SGLang's Triton fold at both record dtypes, bitwise."""

from __future__ import annotations

import types
import unittest
from unittest import mock

import torch

from sgl_nvidia_mega.kimi_k31.sm103.draft import commit as commit_mod
from sgl_nvidia_mega.kimi_k31.sm103.k3.kda import verify as verify_mod

H, D, L, Q = 12, 12 * 128, 16, 8  # TP8 KDA: 12 heads per rank
PITCH = (
    4 * D + 128 + H + 4
)  # packed projection row: qkv, gate, f_a, beta (16-byte rows)


def rings(record=torch.float32, slots=3, heads=H, length=L, gate=torch.float32):
    shape = (slots, heads, length, 128)
    return (
        torch.zeros(shape, dtype=record),
        torch.zeros(shape, dtype=record),
        torch.zeros(shape, dtype=gate),
        torch.zeros(shape[:3], dtype=gate),
    )


def front(policies=((1, Q),)):
    return verify_mod.PreparedKdaVerify(
        conv_weight=torch.zeros(3 * D, 1, 4),
        f_b_weight=torch.zeros(D, 128, dtype=torch.bfloat16),
        a_log=torch.zeros(H),
        dt_bias=torch.zeros(D),
        norm_weight=torch.ones(128),
        lower_bound=-5.0,
        eps=1e-5,
        policies={key: (PITCH, 0) for key in policies},
        conv_dim_first=True,
    )


def caches(slots=3, conv=torch.bfloat16):
    return (
        torch.zeros(slots, 3, 3 * D, dtype=conv).transpose(-1, -2),
        torch.zeros(slots, H, 128, 128),
    )


def conv_window(rows=2, dtype=torch.bfloat16):
    return torch.zeros(rows, Q, 3, 3 * D, dtype=dtype)


class VerifyRecordAdmission(unittest.TestCase):
    def test_bf16_and_fp32_records_fit(self):
        for record in (torch.bfloat16, torch.float32):
            self.assertEqual(verify_mod.ring_reasons(rings(record), H), [])

    def test_every_ring_reason_is_listed(self):
        bad = rings(torch.float16, gate=torch.bfloat16)
        reasons = verify_mod.ring_reasons(bad, H)
        self.assertEqual(len(reasons), 3, reasons)
        self.assertIn("raw V/K records must be BF16 or FP32", reasons[0])
        self.assertIn("ReplaySSM g must be FP32", reasons[1])
        self.assertIn("ReplaySSM beta must be FP32", reasons[2])

    def test_mixed_records_refused(self):
        rawv, _, g, beta = rings(torch.float32)
        rawk = torch.zeros(rawv.shape, dtype=torch.bfloat16)
        (reason,) = verify_mod.ring_reasons((rawv, rawk, g, beta), H)
        self.assertIn("must share a dtype", reason)

    def test_shape_and_packing_reasons(self):
        rawv, rawk, g, beta = rings(torch.float32)
        wide = torch.zeros(3, H, L, 256)[..., :128]  # unpacked inner axes
        reasons = verify_mod.ring_reasons((rawv, wide, g, beta[:, :6]), H)
        self.assertEqual(len(reasons), 2, reasons)
        self.assertIn("packed ring inner axes (rawk)", reasons[0])
        self.assertIn("beta shape", reasons[1])
        self.assertEqual(
            verify_mod.ring_reasons(rings()[:3], H),
            ["ReplaySSM needs rawv, rawk, g and beta"],
        )

    def test_prepare_refuses_with_every_pool_reason(self):
        with self.assertRaises(ValueError) as raised:
            front().prepare_caches(
                caches(conv=torch.float32),
                conv_window=conv_window(dtype=torch.float32),
                rings=rings(torch.float16),
            )
        message = str(raised.exception)
        for reason in (
            "BF16 conv and FP32 temporal",
            "conv_window must preserve",
            "BF16 or FP32",
        ):
            self.assertIn(reason, message)

    def test_prepare_compiles_per_record_dtype(self):
        # The compile key is the operand layouts, dtypes included: FP32 and BF16 rings
        # compile (and cache) separate kernels.
        calls = []
        executable = lambda specs, *rest: calls.append(specs) or len(calls)
        with (
            mock.patch.object(verify_mod, "executable", executable),
            mock.patch.object(
                verify_mod, "verify_schedule", lambda *a, **k: (0, 8, 2, 8)
            ),
        ):
            for record in (torch.float32, torch.bfloat16):
                core = front(policies=((1, Q), (2, Q)))
                core.prepare_caches(
                    caches(), conv_window=conv_window(), rings=rings(record)
                )
                self.assertEqual(sorted(core.kernels), [(1, Q), (2, Q)])
        self.assertEqual(len(calls), 4)
        # Operand order: ..., F_B, scratch_rows, conv_window, rawv, rawk, g, beta.
        dtypes = [tuple(spec[2] for spec in specs[-4:]) for specs in calls]
        f32, b16 = torch.float32, torch.bfloat16
        self.assertEqual(dtypes[:2], [(f32, f32, f32, f32)] * 2)
        self.assertEqual(dtypes[2:], [(b16, b16, f32, f32)] * 2)
        self.assertNotEqual(calls[0], calls[2])


def commit_tensors(record=torch.float32, *, layers=2, slots=4, requests=2, ring=L):
    dim = 3 * D
    return dict(
        temporal=torch.zeros(layers, slots, H, 128, 128),
        rawk=torch.zeros(layers, slots, H, ring, 128, dtype=record),
        rawv=torch.zeros(layers, slots, H, ring, 128, dtype=record),
        gk=torch.zeros(layers, slots, H, ring, 128),
        beta=torch.zeros(layers, slots, H, ring),
        conv=torch.zeros(layers, slots, 3, dim, dtype=torch.bfloat16),
        window=torch.zeros(layers, requests, 8, 3, dim, dtype=torch.bfloat16),
        slots=torch.tensor([1, 2], dtype=torch.int32),
        commit_lens=torch.tensor([3, 8], dtype=torch.int32),
        prefix_lens=torch.tensor([100, 7], dtype=torch.int64),
        track_slots=torch.tensor([-1, -1], dtype=torch.int64),
        track_interval=256,
        base_lens=torch.tensor([100, 7], dtype=torch.int64),
        new_lens=torch.zeros(2, dtype=torch.int64),
    )


class CommitRecords(unittest.TestCase):
    def test_serves_bf16_and_fp32_records(self):
        for record in (torch.bfloat16, torch.float32):
            t = commit_tensors(record)
            self.assertTrue(
                commit_mod.kda_commit_serves(t["rawk"], t["rawv"], t["window"])
            )

    def test_declines_mixed_unsupported_or_short_rings(self):
        t = commit_tensors(torch.float32)
        serves = commit_mod.kda_commit_serves
        self.assertFalse(serves(t["rawk"], t["rawv"].bfloat16(), t["window"]))
        self.assertFalse(serves(t["rawk"].half(), t["rawv"].half(), t["window"]))
        self.assertFalse(serves(t["rawk"][:, :, :, :4], t["rawv"], t["window"]))

    def test_dispatch_compiles_the_record_width(self):
        compiled = []

        def compile_kda_commit(*key):
            compiled.append(key)
            return lambda *args: None

        with (
            mock.patch.object(commit_mod, "compile_kda_commit", compile_kda_commit),
            mock.patch.object(commit_mod, "dynamic_view", lambda t, align: t),
            mock.patch.object(commit_mod, "stream", lambda device: None),
        ):
            for record in (torch.float32, torch.bfloat16):
                commit_mod.kda_commit(**commit_tensors(record))
            mixed = commit_tensors(torch.float32)
            mixed["rawv"] = mixed["rawv"].bfloat16()
            with self.assertRaises(ValueError):
                commit_mod.kda_commit(**mixed)
        # (layers, heads, k_heads, dim, ring, conv_elems, track_interval, record_bytes)
        self.assertEqual([key[-1] for key in compiled], [4, 2])
        self.assertEqual(compiled[0][:7], (2, H, H, 128, L, 3 * 3 * D, 256))

    def test_kernel_refuses_other_record_widths(self):
        with self.assertRaises(ValueError):
            commit_mod.KdaCommit(2, H, H, 128, L, 3 * 3 * D, 256, record_bytes=1)
        self.assertEqual(
            commit_mod.KdaCommit(
                2, H, H, 128, L, 3 * 3 * D, 256, record_bytes=4
            ).record_bytes,
            4,
        )


class SpecRecords(unittest.TestCase):
    def setUp(self):
        from sgl_nvidia_mega.kimi_k31 import verify_spec

        self.spec = verify_spec
        self.built = object.__new__(verify_spec.BuiltK31Verify)

    def test_commit_gate_reads_both_records(self):
        t = commit_tensors(torch.float32)
        state = types.SimpleNamespace(
            replayssm_rawk=t["rawk"],
            replayssm_rawv=t["rawv"],
            intermediate_conv_window=[t["window"]],
        )
        self.assertTrue(self.built.kda_commit_serves(state))
        state.replayssm_rawv = t["rawv"].bfloat16()
        self.assertFalse(self.built.kda_commit_serves(state))

    def test_record_dtype_logged_once_on_rank0(self):
        pools = types.SimpleNamespace(
            rawv=torch.zeros(1, dtype=torch.float32), log_g=torch.zeros(1)
        )
        self.built.executor = types.SimpleNamespace(kda_pools={0: pools, 2: pools})
        target = "sglang.srt.runtime_context.get_parallel"
        with mock.patch(target, lambda: types.SimpleNamespace(tp_rank=0)):
            with self.assertLogs(self.spec.logger, "INFO") as logs:
                self.built._log_records()
        self.assertEqual(len(logs.output), 1)
        self.assertIn("ReplaySSM records float32", logs.output[0])
        with mock.patch(target, lambda: types.SimpleNamespace(tp_rank=3)):
            with self.assertNoLogs(self.spec.logger, "INFO"):
                self.built._log_records()


def _sm100():
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@unittest.skipUnless(_sm100(), "needs an SM100+ GPU")
class KernelRecordsCuda(unittest.TestCase):
    """Declared numerics: FP32 records are the FP32 values whose round-to-nearest-even the
    BF16 records store, and nothing else the verify writes changes; the KDA commit is a
    bitwise clone of SGLang's Triton fold at either record width."""

    def _verify(self, record, requests, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        dev = dict(device="cuda")
        rand = lambda *s, dtype=torch.float32, scale=1.0: (
            torch.randn(*s, generator=g, **dev) * scale
        ).to(dtype)
        slots, rows = requests + 2, requests
        weights = dict(
            conv_weight=rand(3 * D, 1, 4, scale=0.5),
            f_b_weight=rand(D, 128, dtype=torch.bfloat16, scale=0.1),
            a_log=rand(H, scale=0.5),
            dt_bias=rand(D, scale=0.5),
        )
        core = verify_mod.PreparedKdaVerify(
            **weights,
            norm_weight=rand(128, scale=0.5) + 1,
            lower_bound=-5.0,
            eps=1e-5,
            policies={(requests, Q): (PITCH, 0)},
            conv_dim_first=True,
        )
        conv = rand(slots, 3, 3 * D, dtype=torch.bfloat16).transpose(-1, -2)
        temporal = rand(slots, H, 128, 128, scale=0.05)
        window = torch.zeros(rows, Q, 3, 3 * D, dtype=torch.bfloat16, **dev)
        ring = tuple(t.cuda() for t in rings(record, slots=slots))
        core.prepare_caches((conv, temporal), conv_window=window, rings=ring)
        projected = rand(requests * Q, PITCH, dtype=torch.bfloat16)
        out = torch.empty(requests * Q, D, dtype=torch.bfloat16, **dev)
        state_slots = torch.arange(1, requests + 1, dtype=torch.int32, **dev)
        scratch = torch.arange(requests, dtype=torch.int32, **dev)
        core.run(
            projected,
            out,
            caches=(conv, temporal),
            state_slots=state_slots,
            scratch_rows=scratch,
            conv_window=window,
            rings=ring,
            query_width=Q,
        )
        torch.cuda.synchronize()
        inputs = dict(
            weights, conv=conv, temporal=temporal, projected=projected, scratch=scratch
        )
        return out, ring, window, state_slots, inputs

    def test_verify_fp32_records_round_to_bf16_records(self):
        for requests in (1, 4):
            out32, ring32, win32, used, _ = self._verify(torch.float32, requests)
            out16, ring16, win16, _, _ = self._verify(torch.bfloat16, requests)
            self.assertTrue(torch.equal(out32, out16))
            self.assertTrue(torch.equal(win32, win16))
            index = used.long()
            for f32, b16 in zip(ring32[:2], ring16[:2]):  # rawv, rawk
                self.assertTrue(
                    torch.equal(f32[index, :, :Q].bfloat16(), b16[index, :, :Q])
                )
                # FP32 keeps what BF16 drops: the records are not all BF16-representable.
                self.assertFalse(
                    torch.equal(f32[index, :, :Q].bfloat16().float(), f32[index, :, :Q])
                )
            for f32, b16 in zip(ring32[2:], ring16[2:]):  # g, beta: FP32 both ways
                self.assertTrue(torch.equal(f32, b16))

    def _stock_verify(self, record, inputs, used):
        """SGLang's nv_cutedsl ReplaySSM verify (kda_backend._run_dspark_cutedsl_mtp's call) on
        the same projected rows, conv state, weights and checkpoint; its rings and window."""
        from sglang.kernels.ops.attention.kda_decode_mtp import (
            fused_kda_decode_mtp_dspark,
        )

        requests = used.numel()
        rows = requests * Q
        projected = inputs["projected"]
        x = lambda start: projected[:, start : start + D].reshape(1, rows, H, 128)
        w_q, w_k, w_v = inputs["conv_weight"].view(3 * D, 4).split(D, dim=0)
        cs = inputs["conv"].transpose(-1, -2)  # SGLang's [S, 3, 3D] conv state
        cs_q, cs_k, cs_v = (c.transpose(-1, -2) for c in cs.split(D, dim=-1))
        window = torch.zeros(requests, Q, 3, 3 * D, dtype=torch.bfloat16, device="cuda")
        ic_q, ic_k, ic_v = window.transpose(-1, -2).split(D, dim=-2)
        f_a = projected[:, 4 * D : 4 * D + 128]
        gate = (f_a.float() @ inputs["f_b_weight"].float().t()).bfloat16()
        beta = projected[:, 4 * D + 128 : 4 * D + 128 + H].reshape(1, rows, H)
        ring = tuple(t.cuda() for t in rings(record, slots=inputs["temporal"].shape[0]))
        fused_kda_decode_mtp_dspark(
            x_q=x(0),
            x_k=x(D),
            x_v=x(2 * D),
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            cs_q=cs_q,
            cs_k=cs_k,
            cs_v=cs_v,
            g=gate.reshape(1, rows, H, 128),
            beta=beta,
            A_log=inputs["a_log"],
            dt_bias=inputs["dt_bias"],
            recurrent_state=inputs["temporal"],
            intermediate_ssm=None,
            intermediate_state_indices=inputs["scratch"],
            intermediate_conv_q=ic_q,
            intermediate_conv_k=ic_k,
            intermediate_conv_v=ic_v,
            ssm_state_indices=used,
            cu_seqlens=torch.arange(0, rows + 1, Q, dtype=torch.int32, device="cuda"),
            lower_bound=-5.0,
            scale=128**-0.5,
            replayssm_rawv=ring[0],
            replayssm_rawk=ring[1],
            replayssm_g=ring[2],
            replayssm_beta=ring[3],
        )
        torch.cuda.synchronize()
        return ring, window

    def test_verify_records_match_stock_cutedsl(self):
        """The raw k / v records against SGLang's nv_cutedsl verify fed the same rows: the
        megakernel's prologue keeps the stock FMA order and activation, so both record dtypes
        are expected bitwise (the max difference is printed for the PR)."""
        for record in (torch.float32, torch.bfloat16):
            for requests in (1, 4):
                _, ring, window, used, inputs = self._verify(record, requests, seed=3)
                stock, stock_window = self._stock_verify(record, inputs, used)
                index = used.long()
                for name, mk, ref in zip(("rawv", "rawk"), ring[:2], stock[:2]):
                    a, b = mk[index, :, :Q].float(), ref[index, :, :Q].float()
                    diff = (a - b).abs().max().item()
                    print(
                        f"records {record} B{requests} {name}: max |mk - stock| = {diff:.3e}"
                    )
                    self.assertTrue(
                        torch.equal(a, b), f"{record} B{requests} {name} {diff}"
                    )
                self.assertTrue(torch.equal(window, stock_window))

    def _commit_inputs(self, record, seed):
        g = torch.Generator(device="cuda").manual_seed(seed)
        t = commit_tensors(record, layers=2, slots=6, requests=3)
        t = {k: v.cuda() if torch.is_tensor(v) else v for k, v in t.items()}
        rand = lambda ref, scale=1.0: (
            torch.randn(ref.shape, generator=g, device="cuda") * scale
        ).to(ref.dtype)
        t["temporal"] = rand(t["temporal"], 0.1)
        t["rawk"], t["rawv"] = rand(t["rawk"]), rand(t["rawv"])
        t["gk"] = -torch.nn.functional.softplus(rand(t["gk"]))
        t["beta"] = torch.sigmoid(rand(t["beta"]))
        t["conv"], t["window"] = rand(t["conv"]), rand(t["window"])
        t["slots"] = torch.tensor([4, 1, -1], dtype=torch.int32, device="cuda")
        t["commit_lens"] = torch.tensor([5, 8, 3], dtype=torch.int32, device="cuda")
        # Request 0 crosses a track interval of 64 at its step 2 (61 + 3 = 64): track slot 5.
        t["prefix_lens"] = torch.tensor([61, 9, 0], dtype=torch.int64, device="cuda")
        t["track_slots"] = torch.tensor([5, -1, -1], dtype=torch.int64, device="cuda")
        t["track_interval"] = 64
        t["base_lens"] = t["prefix_lens"].clone()
        t["new_lens"] = torch.full((3,), -7, dtype=torch.int64, device="cuda")
        return t

    def test_commit_matches_triton_fold(self):
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
            commit_kda_replayssm_after_verify,
        )

        for record in (torch.float32, torch.bfloat16):
            mk = self._commit_inputs(record, seed=1)
            ref = {k: v.clone() if torch.is_tensor(v) else v for k, v in mk.items()}
            commit_mod.kda_commit(**mk)
            state = types.SimpleNamespace(
                temporal=ref["temporal"],
                replayssm_rawk=ref["rawk"],
                replayssm_rawv=ref["rawv"],
                replayssm_g=ref["gk"],
                replayssm_beta=ref["beta"],
                conv=[ref["conv"]],
                intermediate_conv_window=[ref["window"]],
            )
            commit_kda_replayssm_after_verify(
                spec_state=state,
                state_batch_indices=ref["slots"],
                accept_lens=ref["commit_lens"],
                last_correct_step_indices=ref["commit_lens"] - 1,
                mamba_track_indices=ref["track_slots"],
                mamba_steps_to_track=torch.tensor(
                    [2, -1, -1], dtype=torch.int32, device="cuda"
                ),
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(mk["temporal"], ref["temporal"]), record)
            self.assertTrue(torch.equal(mk["conv"], ref["conv"]), record)
            # The round's committed lengths, as its eager cast and add made them.
            want = ref["base_lens"] + ref["commit_lens"].to(torch.int64)
            self.assertTrue(torch.equal(mk["new_lens"], want), record)


if __name__ == "__main__":
    unittest.main()
