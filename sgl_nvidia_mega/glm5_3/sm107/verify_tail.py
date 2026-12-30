# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import logging

import torch

from . import target as launch

SGLANG_READS = {
    "srt/speculative/spec_utils.py": (
        "SIMULATE_ACC_LEN",
        "SIMULATE_ACC_METHOD",
        "SIMULATE_ACC_TOKEN_MODE",
        "sample_simulated_acc_len(simulate_acc_len, simulate_acc_method, max_len, generator)",
    ),
    "srt/speculative/eagle_worker_common.py": (
        "eagle_sample",
        "run_eagle_worker_verify",
        "run_eagle_verify(batch, *, speculative_runtime_hooks, target_worker, req_to_token_pool, token_to_kv_pool_allocator, plan_stream, plan_stream_ctx, topk, num_draft_tokens, device, finalize_tree_path, pp_proxy_tensors, sampling_barrier, uno_target_max_top_k, post_verify_graphs, simulated_acc_len_rng, sparse_bonus_argmax)",
    ),
    "srt/speculative/eagle_utils.py": (
        "eagle_sample(verify_input, batch, logits_output, logits, sampling_info, *, watermark, uno_target_max_top_k, simulated_acc_len, simulated_acc_len_rng, sparse_bonus_argmax, local_keys)",
    ),
    "srt/speculative/eagle_info.py": (
        "draft_token",
        "draft_token_num",
        "tree_topk",
        "max_tree_depth",
    ),
    "srt/managers/tp_worker.py": ("model_runner",),
    "srt/model_executor/model_runner.py": ("model",),
    "srt/layers/logits_processor.py": (
        "_logits_gatherer",
        "_copy_logits_to_buffer(self, logits, logits_metadata, use_buffer, softcap)",
        "next_token_logits_buffer",
    ),
    "srt/sampling/sampling_batch_info.py": (
        "facts",
        "all_greedy",
        "need_top_k",
        "need_min_p",
        "need_top_p",
        "temperatures",
        "top_ps",
        "penalties",
        "logit_bias",
        "sampling_seeds",
    ),
}

SEED = 20261116
KIND_T, KIND_TS = 3, 4
SHARD = 9680
_STATE = {}


class VerifyTail:
    def __init__(self, dev):
        self.d = None
        self.bound = False
        self.shard = torch.zeros((8, SHARD), dtype=torch.bfloat16, device=dev)
        self.full_placeholder = None
        self.in_graph = 0
        self.active = False
        self._pv = None

    def bind(self, draft_runner):
        if self.bound:
            return
        self.d = d = draft_runner
        dev = d.p["accepted"].device
        self.x_ts = torch.zeros((64,), dtype=torch.float32, device=dev)
        xi = self.x_ts.view(torch.int32)
        xi[11] = 1
        xi[12] = SEED & 0x7FFFFFFF
        self.x_ts[9] = 1.0
        self.x_ts[10] = 1.0
        self.argmax = torch.zeros((8,), dtype=torch.int32, device=dev)
        self.kernel = launch.Kernel(
            launch.artifact("tail", "entry.cubin"),
            launch.artifact("tail", "CALL.json"),
            launch.DRAFT_PARAMS,
        )
        common = dict(
            d.vals[0],
            step=0,
            last=0,
            copy=0,
            normalized=self.shard.data_ptr(),
            x=self.x_ts.data_ptr(),
            next_new_tokens=self.argmax.data_ptr(),
        )
        self.call_t = self.kernel.make_call(dict(common, kind=KIND_T))
        self.call_ts = self.kernel.make_call(dict(common, kind=KIND_TS))
        self.bound = True

    def gather(self, orig, logits):
        """Keeps the rank's [8, 9680] shard: the kernel exchanges it, so the all-gather is not needed."""
        if not self.active or logits.dim() != 2 or tuple(logits.shape) != (8, SHARD):
            return orig(logits)
        self.shard.copy_(logits)
        self.in_graph += 1
        if self.full_placeholder is None or self.full_placeholder.dtype != logits.dtype:
            self.full_placeholder = torch.zeros(
                (8, SHARD * 16), dtype=logits.dtype, device=logits.device
            )
        return self.full_placeholder

    @staticmethod
    def uncovered(verify_input, batch, si):
        reasons = []
        if (
            len(batch.seq_lens) != 1
            or verify_input.draft_token_num != 8
            or verify_input.tree_topk != 1
        ):
            reasons.append("shape")
        if batch.has_grammar:
            reasons.append("grammar")
        if getattr(batch, "return_logprob", False):
            reasons.append("logprob")
        if si.penalties is not None:
            reasons.append("penalty")
        if si.logit_bias is not None:
            reasons.append("logit_bias")
        if si.sampling_seeds is not None:
            reasons.append("seed")
        if not si.facts.all_greedy and (si.facts.need_top_k or si.facts.need_min_p):
            reasons.append("top_k/min_p")
        return reasons

    def sample(
        self, orig, verify_input, batch, logits_output, logits, sampling_info, **kw
    ):
        if batch.forward_mode.is_idle():
            return orig(verify_input, batch, logits_output, logits, sampling_info, **kw)
        self._pv = None
        reasons = self.uncovered(verify_input, batch, sampling_info)
        if kw["watermark"]:
            reasons.append("watermark")
        if not self.active and self.in_graph == 0:
            reasons.append("not-our-verify")
        if reasons or not self.bound:
            raise RuntimeError(
                f"glm5_3.sm107: verify mode {reasons or ['unbound']} not covered (bs=1 only, no fallback)"
            )
        d = self.d
        si = sampling_info
        if not getattr(verify_input, "_glm5mk_ours", False):
            d.p["draft_tokens"][:7].copy_(
                verify_input.draft_token.view(-1)[1:8].to(torch.int32)
            )
        if d.dirty or d.pending:
            d.reinit_transport()
            d.pending = False
        d.reset_ring()
        s = torch.cuda.current_stream().cuda_stream
        if si.facts.all_greedy:
            self.call_t.launch(s)
        else:
            self.x_ts[9:10].copy_(si.temperatures.view(-1)[:1])
            self.x_ts[10:11].copy_(
                si.top_ps.view(-1)[:1]
                if si.facts.need_top_p
                else torch.ones_like(self.x_ts[10:11])
            )
            self.call_ts.launch(s)
        return self._post_verify(
            verify_input,
            batch,
            d.p["accepted"],
            d.p["num_accepted"],
            simulated=kw.get("simulated_acc_len"),
            rng=kw.get("simulated_acc_len_rng"),
        )

    def _post_verify(self, verify_input, batch, acc, na, simulated=None, rng=None):
        import sglang.srt.speculative.spec_utils as su

        dev = acc.device
        L = 0
        if su.SIMULATE_ACC_LEN > 0:
            if (
                su.SIMULATE_ACC_TOKEN_MODE != "real-draft-token"
                or verify_input.max_tree_depth != 8
            ):
                raise RuntimeError(
                    f"glm5_3.sm107: simulation mode {su.SIMULATE_ACC_TOKEN_MODE} depth "
                    f"{verify_input.max_tree_depth} not covered"
                )
            if simulated is not None:
                # newer SGLang injects the draw (a tensor a captured graph replays)
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(
                        "glm5_3.sm107: an injected simulated acceptance inside a graph is not covered"
                    )
                L = int(simulated.reshape(-1)[0])
            elif rng is not None:
                L = su.sample_simulated_acc_len(
                    su.SIMULATE_ACC_LEN,
                    su.SIMULATE_ACC_METHOD,
                    verify_input.max_tree_depth,
                    generator=rng,
                )
            else:
                L = su.sample_simulated_acc_len(
                    su.SIMULATE_ACC_LEN,
                    su.SIMULATE_ACC_METHOD,
                    verify_input.max_tree_depth,
                )
        cand = verify_input.draft_token.reshape(-1)
        if not cand.is_contiguous():
            cand = cand.contiguous()
        if not hasattr(self, "pv_sel"):
            self.pv_sel = torch.zeros((1,), dtype=torch.int64, device=dev)
        i32 = dict(dtype=torch.int32, device=dev)
        predict, ai, al = (
            torch.empty((8,), **i32),
            torch.empty((1, 8), **i32),
            torch.empty((1,), **i32),
        )
        nsl, at, bonus = (
            torch.empty((1,), dtype=torch.int64, device=dev),
            torch.empty((1, 8), **i32),
            torch.empty((1,), **i32),
        )
        from . import ops

        ops.post_verify(
            acc,
            na,
            self.argmax,
            cand,
            batch.seq_lens,
            L,
            predict,
            ai,
            al,
            nsl,
            at,
            bonus,
            acc,
            na,
            self.pv_sel,
        )
        self._pv = (al, predict, nsl, at, bonus, self.pv_sel)
        return predict, al, ai


def pv_stash():
    vt = _STATE.get("vt")
    return getattr(vt, "_pv", None) if vt is not None else None


def attach_draft(draft_runner):
    vt = _STATE.get("vt")
    if vt is not None:
        vt.bind(draft_runner)


def set_active(flag):
    vt = _STATE.get("vt")
    if vt is not None:
        vt.active = flag


def install(target_model_runner):
    if "vt" in _STATE:
        return _STATE["vt"]
    vt = VerifyTail(torch.device("cuda", torch.cuda.current_device()))
    _STATE["vt"] = vt
    lp = target_model_runner.model.logits_processor
    orig_g = lp._logits_gatherer

    class _Gatherer:
        def __getattr__(s, k):
            return getattr(orig_g, k)

        def __call__(s, logits, *a, **k):
            return vt.gather(lambda x: orig_g(x, *a, **k), logits)

    lp._logits_gatherer = _Gatherer()
    orig_c = lp._copy_logits_to_buffer

    def copy_w(logits, logits_metadata, use_buffer=True, *args, _o=orig_c, **kw):
        # The kernel holds the rank's shard, so the placeholder is never copied into the logits buffer.
        if vt.full_placeholder is not None and logits is vt.full_placeholder:
            # newer SGLang passes softcap here; GLM-5.2 has none to apply
            assert kw.get("softcap") is None and not args, (
                "glm5_3.sm107: logit softcap not covered"
            )
            buf = logits_metadata.next_token_logits_buffer if use_buffer else None
            return (
                buf
                if buf is not None and tuple(buf.shape) == tuple(logits.shape)
                else logits
            )
        return _o(logits, logits_metadata, use_buffer, *args, **kw)

    lp._copy_logits_to_buffer = copy_w
    import sglang.srt.speculative.eagle_worker_common as ewc

    orig_verify = ewc.run_eagle_verify
    orig_s = ewc.eagle_sample
    warned = False

    def run_eagle_verify(batch, *, target_worker, post_verify_graphs=None, **kwargs):
        # The stock post-verify graph samples the placeholder instead of the
        # rank-local shards held by VerifyTail.gather.
        nonlocal warned
        if (
            post_verify_graphs is not None
            and target_worker.model_runner is target_model_runner
        ):
            if not warned:
                logging.getLogger(__name__).warning(
                    "GLM SM107 uses the fused verify tail instead of the stock post-verify graph"
                )
                warned = True
            post_verify_graphs = None
        return orig_verify(
            batch,
            target_worker=target_worker,
            post_verify_graphs=post_verify_graphs,
            **kwargs,
        )

    def eagle_sample(*args, **kwargs):
        return vt.sample(orig_s, *args, **kwargs)

    ewc.run_eagle_verify = run_eagle_verify
    ewc.eagle_sample = eagle_sample
    return vt
