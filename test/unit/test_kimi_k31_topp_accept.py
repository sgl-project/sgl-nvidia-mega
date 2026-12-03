# SPDX-License-Identifier: Apache-2.0
"""The K3.1 DFlash round's top-p sampled accept (dflash/topp_accept.py, sm103/draft/topp_accept.cuh) on CPU:
its switch and where it is built, why a round goes back to SGLang's sampled accept, the order of the round
around it, and a CPU reference of the kernel's algorithm (exact top-p set, block or per-token verification on
the sparse q, the bonus by an exponential race split into the row's non-candidate race and the decision's
candidate race) against the closed-form distribution of SGLang's rule."""

import logging
import math
import os
import types
import unittest
from unittest.mock import patch

import test_kimi_k31_split_merge as split_merge
import torch


def _info(**kw):
    info = dict(
        need_top_k_sampling=False,
        need_top_p_sampling=True,
        need_min_p_sampling=False,
        temperatures=torch.ones(1, 1),
        top_ps=torch.full((1,), 0.95),
    )
    info.update(kw)
    # SGLang's SamplingFacts (sampling_info.facts) carries the flags the accept reads.
    info["facts"] = types.SimpleNamespace(
        need_top_k=info["need_top_k_sampling"],
        need_top_p=info["need_top_p_sampling"],
        need_min_p=info["need_min_p_sampling"],
    )
    return types.SimpleNamespace(**info)


class _Kernel:
    """The sm103 kernel wrapper's interface, recording its calls."""

    cluster, max_rows, max_candidates = 8, 64, 4096
    wide_rows, smem = 0, {8: 0, 16: 0}

    def __init__(self, *a, **kw):
        self.built = (a, kw)
        self.calls = []

    def fits(self, rows, candidates, block):
        return (
            2 <= block <= 32
            and rows <= self.max_rows
            and candidates <= self.max_candidates
        )

    def run(self, **kw):
        self.calls.append(kw)
        bs, block = kw["candidates"].shape
        out = (
            torch.full((bs,), 3, dtype=torch.int32),
            torch.full((bs,), 5, dtype=torch.int64),
        )
        if kw.get("commit"):
            # the committed block and its length, as the kernel's deciding CTA writes them
            out += (
                torch.zeros((bs, block), dtype=torch.int64),
                torch.full((bs,), 4, dtype=torch.int32),
            )
        return out


class TopPAcceptSwitch(unittest.TestCase):
    def setUp(self):
        from sgl_nvidia_mega.kimi_k31.dflash import topp_accept

        self.mod = topp_accept

    def test_the_switch_defaults_on_and_0_turns_it_off(self):
        on = self.mod.toggle_on
        self.assertTrue(on({}))
        self.assertTrue(on({self.mod.TOGGLE: "1"}))
        self.assertFalse(on({self.mod.TOGGLE: "0"}))
        self.assertFalse(on({self.mod.TOGGLE: " 0 "}))

    def test_it_is_built_only_where_the_device_and_block_serve_it(self):
        refusal = self.mod.build_refusal
        env_off = {self.mod.TOGGLE: "0"}
        self.assertEqual(
            refusal("cuda:0", block_size=8, environ=env_off), f"{self.mod.TOGGLE}=0"
        )
        self.assertEqual(refusal("cpu", block_size=8, environ={}), "a cpu device")
        for capability, served in (
            ((9, 0), False),
            ((10, 0), True),
            ((10, 3), True),
            ((12, 0), False),
        ):
            with (
                self.subTest(capability=capability),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=capability
                ),
            ):
                reason = refusal("cuda:0", block_size=8, environ={})
                self.assertEqual(reason is None, served, reason)
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            self.assertIn("block 1", refusal("cuda:0", block_size=1, environ={}))
            self.assertIn("block 33", refusal("cuda:0", block_size=33, environ={}))
            self.assertIsNone(refusal("cuda:0", block_size=5, environ={}))

    def test_build_sizes_its_scratch_and_logs_once(self):
        from sgl_nvidia_mega.kimi_k31.sm103.draft import topp_accept as kernels

        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(kernels, "TopPAccept", _Kernel),
            self.assertLogs(self.mod.logger, logging.INFO) as logs,
        ):
            phase = self.mod.TopPAcceptPhase.build(
                device="cuda:0",
                vocab=163840,
                block_size=8,
                max_bs=8,
                block_verification=True,
                seed=7,
                tp_rank=0,
                environ={},
            )
        self.assertIsNotNone(phase)
        _, kw = phase.kernel.built
        self.assertEqual(
            (kw["vocab"], kw["max_rows"], kw["max_candidates"], kw["seed"]),
            (163840, 64, 4096, 7),
        )
        self.assertTrue(phase.block_verification)
        self.assertIn("top-p block accept built", logs.output[0])
        # a long decode-graph list: the scratch stays at MAX_ROWS rows
        with (
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            patch.object(kernels, "TopPAccept", _Kernel),
        ):
            big = self.mod.TopPAcceptPhase.build(
                device="cuda:0",
                vocab=163840,
                block_size=8,
                max_bs=lambda: 512,
                block_verification=True,
                seed=7,
                tp_rank=1,
                environ={},
            )
        self.assertEqual(big.kernel.built[1]["max_rows"], self.mod.MAX_ROWS)
        # off: nothing built, the reason logged on TP rank 0 only
        with self.assertLogs(self.mod.logger, logging.INFO) as logs:
            off = self.mod.TopPAcceptPhase.build(
                device="cuda:0",
                vocab=163840,
                block_size=8,
                max_bs=8,
                block_verification=True,
                seed=7,
                tp_rank=0,
                environ={self.mod.TOGGLE: "0"},
            )
        self.assertIsNone(off)
        self.assertIn("top-p block accept off", logs.output[0])
        self.assertIsNone(
            self.mod.TopPAcceptPhase.build(
                device="cpu",
                vocab=163840,
                block_size=8,
                max_bs=8,
                block_verification=True,
                seed=7,
                tp_rank=3,
                environ={},
            )
        )

    def test_the_runtime_builds_none_on_a_cpu_device(self):
        case = split_merge.K31DFlashRuntimeRound(
            "test_init_builds_the_sampled_accept_and_arms_the_deferral_before_capture"
        )
        case.setUp()
        try:
            runtime = case._runtime()
            self.assertIsNone(runtime._topp_accept)
        finally:
            case.doCleanups()

    def test_a_vocabulary_no_cluster_holds_is_not_built(self):
        from sgl_nvidia_mega.kimi_k31.sm103.draft import topp_accept as kernels

        self.assertEqual(kernels.cluster_for(163840), 8)
        self.assertEqual(kernels.cluster_for(202048), 16)
        self.assertEqual(kernels.cluster_for(1 << 22), 0)
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)):
            self.assertIsNone(
                self.mod.TopPAcceptPhase.build(
                    device="cuda:0",
                    vocab=1 << 22,
                    block_size=8,
                    max_bs=8,
                    block_verification=True,
                    seed=7,
                    tp_rank=0,
                    environ={},
                )
            )


class TopPAcceptHandBack(unittest.TestCase):
    """Every reason a round's accept stays SGLang's, decided on host state before any launch."""

    def setUp(self):
        from sgl_nvidia_mega.kimi_k31.dflash.topp_accept import TopPAcceptPhase

        self.phase = TopPAcceptPhase(
            _Kernel(), vocab=32, block_size=8, block_verification=True, tp_rank=0
        )
        self.logits = torch.zeros(8, 40)
        self.ids = torch.zeros(1, 7, 16, dtype=torch.int64)
        self.q = torch.zeros(1, 7, 16)

    def _why(self, info=None, logits=None, ids=None, q=None, bs=1):
        return self.phase.unserved(
            info or _info(),
            self.logits if logits is None else logits,
            self.ids if ids is None else ids,
            self.q if q is None else q,
            bs=bs,
        )

    def test_top_p_and_plain_sampling_are_served(self):
        self.assertIsNone(self._why())
        self.assertIsNone(self._why(_info(need_top_p_sampling=False)))
        # a corrector's pool of 2048 candidates per row
        self.assertIsNone(
            self._why(
                ids=torch.zeros(1, 7, 2048, dtype=torch.int64),
                q=torch.zeros(1, 7, 2048),
            )
        )

    def test_each_reason_is_named(self):
        cases = {
            "top-k": dict(info=_info(need_top_k_sampling=True)),
            "min-p": dict(info=_info(need_min_p_sampling=True)),
            "not FP32 rows": dict(logits=torch.zeros(8, 40, dtype=torch.bfloat16)),
            "verify logits (8, 16)": dict(logits=torch.zeros(8, 16)),
            "verify logits (16, 40)": dict(logits=torch.zeros(16, 40)),
            "layout": dict(ids=torch.zeros(1, 6, 16, dtype=torch.int64)),
            "layout ": dict(ids=torch.zeros(1, 7, 16)),
            "beyond its scratch": dict(
                ids=torch.zeros(1, 7, 8192, dtype=torch.int64),
                q=torch.zeros(1, 7, 8192),
            ),
        }
        for expected, kw in cases.items():
            with self.subTest(expected):
                reason = self._why(**kw)
                self.assertIsNotNone(reason)
                self.assertIn(expected.strip(), reason)
        self.assertIn(
            "beyond its scratch",
            self._why(
                logits=torch.zeros(72, 40),
                bs=9,
                ids=torch.zeros(9, 7, 16, dtype=torch.int64),
                q=torch.zeros(9, 7, 16),
            ),
        )

    def test_a_reason_is_logged_once(self):
        from sgl_nvidia_mega.kimi_k31.dflash import topp_accept

        info = _info(need_top_k_sampling=True)
        with self.assertLogs(topp_accept.logger, logging.INFO) as logs:
            for _ in range(3):
                self.assertFalse(
                    self.phase.serves(info, self.logits, self.ids, self.q, bs=1)
                )
            self.assertFalse(
                self.phase.serves(
                    _info(need_min_p_sampling=True), self.logits, self.ids, self.q, bs=1
                )
            )
        self.assertEqual(len(logs.output), 2)
        self.assertIn("top-k", logs.output[0])
        self.assertIn("min-p", logs.output[1])

    def test_run_reads_top_p_only_where_the_batch_samples_with_it(self):
        tokens = torch.zeros(1, 8, dtype=torch.int64)
        for need_top_p in (True, False):
            info = _info(need_top_p_sampling=need_top_p)
            out = self.phase.run(
                logits=self.logits,
                sampling_info=info,
                candidates=tokens,
                candidate_ids=self.ids,
                q_rows=self.q,
            )
            accept_len, bonus = out[:2]
            kw = self.phase.kernel.calls[-1]
            # no rank-0 broadcast follows: the launch also commits the block
            self.assertTrue(kw["commit"])
            self.assertEqual(len(out), 4)
            self.assertIs(kw["top_ps"], info.top_ps if need_top_p else None)
            self.assertIs(kw["temperatures"], info.temperatures)
            self.assertTrue(kw["block_verification"])
            self.assertEqual(
                (accept_len.dtype, bonus.dtype), (torch.int32, torch.int64)
            )
        self.assertEqual(self.phase.rounds, 2)


class K31DFlashRuntimeTopPAccept(split_merge.K31DFlashRuntimeRound):
    """The runtime with the top-p accept built (its kernel faked): a sampled round's accept runs it between
    SGLang's adjustments and the rank-0 broadcast; what it hands back runs SGLang's."""

    vars().update(
        {
            name: None
            for name in dir(split_merge.K31DFlashRuntimeRound)
            if name.startswith("test_")
        }
    )

    def setUp(self):
        super().setUp()
        from sgl_nvidia_mega.kimi_k31.dflash import topp_accept
        from sgl_nvidia_mega.kimi_k31.sm103.draft import topp_accept as kernels

        log = self.calls.append
        test = self

        class Kernel(_Kernel):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                test.kernel = self

            def run(self, **kw):
                log("mk_topp_accept")
                return super().run(**kw)

        for target, name, value in (
            (
                topp_accept,
                "build_refusal",
                lambda device, block_size, environ=None: None,
            ),
            (kernels, "TopPAccept", Kernel),
        ):
            mocked = patch.object(target, name, value)
            mocked.start()
            self.addCleanup(mocked.stop)
        # the gathered verify logits of bs 1 x block 8 over the 32-token vocabulary
        self.bindings["target_logits_processor"].finish_deferred_gather = lambda x: (
            log("gather") or torch.zeros(8, 32)
        )
        self.chain.attach_draft_head = lambda **kw: (
            log("attach_head")
            or (
                torch.arange(7),
                torch.zeros(1, 7, 16, dtype=torch.int64),
                torch.zeros(1, 7, 16),
            )
        )

    def _accept_calls(self, runtime, **sampling):
        del self.calls[:]
        self.verify_out.logits_output.next_token_logits = "shard"
        self.verify_out.logits_output.hidden_states = torch.zeros(8, 4)
        info = dict(top_ps=torch.full((1,), 0.95), need_min_p_sampling=False)
        info.update(sampling)
        batch = self._batch(**info)
        out, _ = self._round(runtime, batch)
        self.assertIsNotNone(out)
        return self.calls[self.calls.index("verify") + 1 :]

    def test_a_top_p_round_runs_it_without_the_rank0_broadcast(self):
        for block_verification in (True, False):
            with self.subTest(block_verification=block_verification):
                self.spec.speculative_use_block_verification = block_verification
                runtime = self._runtime()
                self.assertIsNotNone(runtime._topp_accept)
                self.assertEqual(
                    runtime._topp_accept.block_verification, block_verification
                )
                accept = self._accept_calls(runtime, need_top_p_sampling=True)
                # every rank decides the same block: no broadcast; the launch commits it
                self.assertEqual(
                    accept[:5],
                    [
                        "is_deferred_shard",
                        "gather",
                        "adjust",
                        "mk_topp_accept",
                        "simulate",
                    ],
                )
                self.assertNotIn("rank0_broadcast", accept)
                self.assertNotIn("sglang_sampled_accept", self.calls)
                kw = self.kernel.calls[-1]
                self.assertTrue(kw["commit"])
                self.assertEqual(tuple(kw["logits"].shape), (8, 32))
                self.assertEqual(tuple(kw["candidate_ids"].shape), (1, 7, 16))

    def test_the_broadcast_switch_keeps_the_rank0_broadcast_and_the_stock_commit(self):
        from sgl_nvidia_mega.kimi_k31.dflash import topp_accept

        self.spec.speculative_use_block_verification = True
        with patch.dict(os.environ, {topp_accept.BROADCAST: "1"}):
            runtime = self._runtime()
        self.assertTrue(runtime._topp_accept.broadcast)
        accept = self._accept_calls(runtime, need_top_p_sampling=True)
        self.assertEqual(
            accept[:6],
            [
                "is_deferred_shard",
                "gather",
                "adjust",
                "mk_topp_accept",
                "rank0_broadcast",
                "simulate",
            ],
        )
        self.assertFalse(self.kernel.calls[-1]["commit"])

    def test_a_block_verification_setup_runs_it_on_plain_sampling(self):
        self.spec.speculative_use_block_verification = True
        runtime = self._runtime()
        accept = self._accept_calls(runtime)
        self.assertEqual(accept[3:5], ["mk_topp_accept", "simulate"])
        self.assertIsNone(self.kernel.calls[-1]["top_ps"])

    def test_what_it_does_not_serve_runs_sglangs_sampled_accept(self):
        self.spec.speculative_use_block_verification = True
        runtime = self._runtime()
        for sampling in (
            dict(need_top_k_sampling=True),
            dict(need_min_p_sampling=True),
        ):
            with self.subTest(**sampling):
                kw = dict(need_top_p_sampling=True)
                kw.update(sampling)
                accept = self._accept_calls(runtime, **kw)
                self.assertEqual(
                    accept[3:5], ["sglang_sampled_accept", "rank0_broadcast"]
                )
                self.assertNotIn("mk_topp_accept", self.calls)

    def test_the_switch_off_keeps_sglangs_sampled_accept(self):
        from sgl_nvidia_mega.kimi_k31.dflash import topp_accept

        self.spec.speculative_use_block_verification = True
        with (
            patch.object(
                topp_accept,
                "build_refusal",
                lambda device, block_size, environ=None: "off",
            ),
        ):
            runtime = self._runtime()
        self.assertIsNone(runtime._topp_accept)
        accept = self._accept_calls(runtime, need_top_p_sampling=True)
        self.assertEqual(accept[3:5], ["sglang_sampled_accept", "rank0_broadcast"])

    def test_greedy_and_plain_per_token_rounds_are_unchanged(self):
        runtime = self._runtime()
        accept = self._accept_calls(runtime, is_all_greedy=True)
        self.assertNotIn("mk_topp_accept", accept)
        self.assertIn("deferred_argmax", accept)
        # plain sampling without block verification: the per-token megakernel accept
        accept = self._accept_calls(runtime)
        self.assertIn("sampled_accept", accept)
        self.assertNotIn("mk_topp_accept", accept)


# ---- a CPU reference of the kernel's algorithm, against SGLang's rule in closed form


def _top_p_e(z, top_p):
    """e = exp(z - max) and the kept set {e >= e*} (e* the first value, descending, whose cumulative mass
    reaches top_p * sum; ties at e* kept), as the kernel and flashinfer's AIR top-p."""
    e = torch.exp(z - z.max())
    if top_p >= 1:
        return e, torch.ones_like(e, dtype=torch.bool)
    s, _ = torch.sort(e, descending=True)
    cs = torch.cumsum(s, 0)
    k = int(torch.searchsorted(cs, top_p * cs[-1]))
    return e, e >= s[min(k, len(s) - 1)]


def reference_accept(logits, T, top_p, tokens, ids, q, block, gen):
    """One draw, structured as topp_accept.cuh: per row, the set's mass S_K, its non-candidate mass and race;
    then a_i, R_i from the sparse candidates, tau, and the bonus as the cheaper of the row's non-candidate race
    (scaled by S_K / s) and the candidates' race."""
    Q, V = logits.shape
    gamma = Q - 1
    rows = []
    for j in range(Q):
        e, keep = _top_p_e((logits[j] / T).double(), top_p)
        e = torch.where(keep, e, torch.zeros_like(e))
        sk = float(e.sum())
        cand = torch.zeros(V, dtype=torch.bool)
        first = {}
        if j < gamma:
            for k, c in enumerate(ids[j].tolist()):
                first.setdefault(c, k)
            cand[list(first)] = True
        ex = -torch.log(torch.rand(V, generator=gen, dtype=torch.float64))
        nonc = (e > 0) & ~cand
        key = torch.where(nonc, ex / e.clamp_min(1e-300), torch.full_like(e, math.inf))
        rows.append(
            dict(
                e=e,
                sk=sk,
                nc=float(e[nonc].sum()),
                rmin=float(key.min()),
                rarg=int(key.argmin()),
                ex=ex,
                first=first,
            )
        )
    coins = torch.rand(gamma + 1, generator=gen, dtype=torch.float64)

    def qof(j, x):
        k = rows[j]["first"].get(x)
        return float(q[j, k]) if k is not None else 0.0

    p_x = [
        float(rows[i - 1]["e"][int(tokens[i])]) / rows[i - 1]["sk"]
        for i in range(1, gamma + 1)
    ]
    q_x = [qof(i - 1, int(tokens[i])) for i in range(1, gamma + 1)]

    def weights(j, s):
        r = rows[j]
        out = {}
        for c, k in r["first"].items():
            qk = float(q[j, k])
            qk = qk if 0 <= qk <= 1 else 0.0
            out[c] = max(s * float(r["e"][c]) / r["sk"] - qk, 0.0)
        return out

    if block:
        a = [1.0]
        for p, qq in zip(p_x, q_x):
            a.append(min(a[-1] * p / qq, 1.0) if 0 < qq <= 1 else 0.0)
        tau = 0
        for i in range(gamma, 0, -1):
            if coins[i] < a[i]:
                h = a[i]
                if i < gamma and 0 < a[i] < 1:
                    R = a[i] * rows[i]["nc"] / rows[i]["sk"] + sum(
                        weights(i, a[i]).values()
                    )
                    h = R / (R + 1 - a[i])
                if coins[i] < h:
                    tau = i
                    break
        scale = a[tau]
    else:
        tau = 0
        for i in range(1, gamma + 1):
            if 0 < q_x[i - 1] <= 1 and coins[i] * q_x[i - 1] < p_x[i - 1]:
                tau = i
            else:
                break
        scale = 1.0
    if tau == gamma:
        return tau, rows[gamma]["rarg"]
    r = rows[tau]
    best, tok = math.inf, None
    for c, w in weights(tau, scale).items():
        if w > 0 and float(r["ex"][c]) / w < best:
            best, tok = float(r["ex"][c]) / w, c
    vnc = r["rmin"] * r["sk"] / scale
    if vnc < best:
        return tau, r["rarg"]
    return tau, tok if tok is not None else V - 1


def sglang_rule(logits, T, top_p, tokens, ids, q, block):
    """The joint (tau, bonus) distribution of SGLang's accept (dense target probs, scattered q, its chain
    kernel's rule) in closed form, float64."""
    Q, V = logits.shape
    gamma = Q - 1
    P = []
    for j in range(Q):
        e, keep = _top_p_e((logits[j] / T).double(), top_p)
        e = torch.where(keep, e, torch.zeros_like(e))
        P.append(e / e.sum())
    qd = torch.zeros(gamma, V, dtype=torch.float64)
    for j in range(gamma):
        for k in reversed(
            range(ids.shape[1])
        ):  # the first occurrence wins, as the kernel's claim
            qd[j, int(ids[j, k])] = float(q[j, k])
    px = [float(P[i - 1][int(tokens[i])]) for i in range(1, gamma + 1)]
    qx = [float(qd[i - 1][int(tokens[i])]) for i in range(1, gamma + 1)]

    def resid(j, s):
        r = torch.clamp(s * P[j] - qd[j], min=0)
        total = r.sum()
        return r / total if total > 0 else r  # a row tau cannot land on

    dist = torch.zeros(Q, V, dtype=torch.float64)
    if block:
        a = [1.0]
        for p, qq in zip(px, qx):
            a.append(min(a[-1] * p / qq, 1.0) if 0 < qq <= 1 else 0.0)
        h = [0.0] * (gamma + 1)
        for i in range(1, gamma + 1):
            if i < gamma and 0 < a[i] < 1:
                R = float(torch.clamp(a[i] * P[i] - qd[i], min=0).sum())
                h[i] = R / (R + 1 - a[i])
            else:
                h[i] = a[i]
        for i in range(gamma + 1):
            pt = h[i] if i else 1.0
            for k in range(i + 1, gamma + 1):
                pt *= 1 - h[k]
            dist[i] = pt * (P[gamma] if i == gamma else resid(i, a[i]))
    else:
        surv = 1.0
        for i in range(gamma + 1):
            if i < gamma:
                acc = min(1.0, px[i] / qx[i]) if 0 < qx[i] <= 1 else 0.0
                dist[i] = surv * (1 - acc) * resid(i, 1.0)
                surv *= acc
            else:
                dist[i] = surv * P[gamma]
    return dist


def _chi2_p(counts, probs, n):
    E = probs * n
    keep = E >= 5
    chi = float(((counts[keep] - E[keep]) ** 2 / E[keep]).sum())
    pooled_o, pooled_e = float(counts[~keep].sum()), float(E[~keep].sum())
    dof = int(keep.sum()) - 1
    if pooled_e > 0:
        chi += (pooled_o - pooled_e) ** 2 / pooled_e
        dof += 1
    # Wilson-Hilferty
    z = ((chi / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof))
    return 0.5 * math.erfc(z / math.sqrt(2))


class TopPAcceptReference(unittest.TestCase):
    """The kernel's decomposition samples SGLang's (tau, bonus) distribution (a fixed seed: deterministic)."""

    V, Q, K = 48, 4, 6

    def _case(self, seed, *, outside=False, duplicate=False):
        g = torch.Generator().manual_seed(seed)
        logits = torch.randn(self.Q, self.V, generator=g, dtype=torch.float64) * 2
        logits[:, :4] += 3
        logits = logits.float().bfloat16().double()  # ties
        ids = torch.stack(
            [torch.randperm(self.V, generator=g)[: self.K] for _ in range(self.Q - 1)]
        )
        q = torch.softmax(
            torch.randn(self.Q - 1, self.K, generator=g, dtype=torch.float64), -1
        )
        pick = torch.multinomial(q, 1, generator=g).squeeze(1)
        drafts = ids.gather(1, pick[:, None]).squeeze(1)
        if outside:
            drafts[0] = ids[0, (logits[0, ids[0]]).argmin()]
        if duplicate:
            ids[1, 1] = ids[1, 0]
            q[1, 1] = q[1, 0]
        tokens = torch.cat([torch.tensor([0]), drafts])
        return logits, tokens, ids, q

    def _check(self, case, T, top_p, block, n=6000, seed=1):
        logits, tokens, ids, q = case
        probs = sglang_rule(logits, T, top_p, tokens, ids, q, block).reshape(-1)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=9)
        gen = torch.Generator().manual_seed(seed)
        counts = torch.zeros(self.Q * self.V, dtype=torch.float64)
        for _ in range(n):
            tau, tok = reference_accept(logits, T, top_p, tokens, ids, q, block, gen)
            counts[tau * self.V + tok] += 1
        self.assertGreaterEqual(_chi2_p(counts, probs, n), 1e-3)
        # no draw where SGLang's rule has no mass
        self.assertEqual(float(counts[probs == 0].sum()), 0.0)

    def test_block_verification_top_p(self):
        self._check(self._case(3), 1.0, 0.9, True)

    def test_block_verification_temperature_and_no_top_p(self):
        self._check(self._case(4), 0.7, 1.0, True)

    def test_per_token_top_p(self):
        self._check(self._case(5), 1.0, 0.9, False)

    def test_a_draft_outside_the_top_p_set_and_a_repeated_candidate(self):
        self._check(self._case(6, outside=True, duplicate=True), 1.0, 0.8, True)

    def test_the_top_p_set_keeps_the_ties_at_its_boundary(self):
        z = torch.log(torch.tensor([0.4, 0.2, 0.2, 0.2], dtype=torch.float64))
        _, keep = _top_p_e(z, 0.5)
        self.assertEqual(keep.tolist(), [True, True, True, True])
        _, keep = _top_p_e(z, 0.4)
        self.assertEqual(keep.tolist(), [True, False, False, False])


if __name__ == "__main__":
    unittest.main()
