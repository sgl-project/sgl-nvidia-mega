# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Prepared MLA core: the packed input projection feeds the query kernel, then
FlashInfer's trtllm-gen MLA decode (FP8 Q and KV, FP32 softmax and accumulation) into
the BF16 latent, and MlaValue (W_UV / gate). Spec verify: ``q`` query tokens per request
(rows grouped by request, causal among them)."""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, layout, prepare_shared_carveout, stream, to_cute
from .query import MlaQuery
from .value import MlaValue

_FLASHINFER: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}


@cache
def compile_core(
    batch,
    heads,
    pitch,
    specs,
    device,
    q=1,
    query_type=MlaQuery,
    query_specs=(),
):
    """CuTe kernels (query, value) of one batch of rows (``q`` per request)."""
    qnorm, kvnorm, qb, uk, uv, qinv, kinv, kv = (
        fake(shape, stride, dtype, 4 if dtype == torch.float32 else 16)
        for shape, stride, dtype in specs
    )
    query = fake((batch, heads, 576), (heads * 576, 576, 1), torch.uint8)
    projected = fake((batch, 2112), (pitch, 1))
    slots = fake((batch,), (1,), torch.int64, 8)
    lengths = fake((batch // q,), (1,), torch.int32, 4)
    gate = fake((batch, heads * 128), (pitch, 1))
    output = fake((batch, heads * 128), (heads * 128, 1))
    latent = fake((batch, heads, 512))
    f32, s = cutlass.Float32, make_fake_stream()
    cp_async = batch == 1
    mla_query = query_type(heads, batch, q_b_cp_async=cp_async)
    q_args: tuple = (projected, qnorm, kvnorm, qb, uk, kv, slots, qinv, kinv)
    q_args += (f32(1e-6), query)
    q_args += tuple(
        fake(shape, stride, dtype, 4) for shape, stride, dtype in query_specs
    )
    with torch.accelerator.device_index(device):
        kernels = [cute.compile(mla_query, *q_args, s)]
        if batch > 1:
            kernels = [prepare_shared_carveout(kernels[0], device, 100)]
        v_args = (latent, uv, gate, lengths, output, s)
        value = MlaValue(heads, batch, q)
        kernels.append(cute.compile(value, *v_args))
    return tuple(kernels)


def pad_requests(batch, block_table, lengths):
    """Request metadata for ``batch`` rows: PIECEWISE graphs pad the tokens but not
    the requests, so missing rows become empty requests (length 0 on page 0)."""
    rows = min(lengths.shape[0], block_table.shape[0])
    if rows >= batch:
        return block_table, lengths
    pad = torch.nn.functional.pad
    block_table = pad(block_table[:rows], (0, 0, 0, batch - rows))
    lengths = pad(lengths[:rows], (0, batch - rows))
    return block_table, lengths


def trtllm_decode(query, cache, block_table, lengths, max_seq, scales, out):
    """FlashInfer trtllm-gen MLA decode of FP8 ``query`` [B, q, H, 576] (causal among
    the q rows) over the FP8 paged cache into BF16 ``out`` [B, q, H, 512], PDL chained;
    zeroed workspace and multi-CTA counter (self-resetting) owned here, one per (device,
    heads)."""
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    device, heads = query.device, query.shape[2]
    if (device, heads) not in _FLASHINFER:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        count = get_trtllm_gen_multi_ctas_kv_counter_bytes(64, heads, sms)
        workspace = torch.zeros(128 << 20, dtype=torch.int8, device=device)
        counter = torch.zeros(count, dtype=torch.uint8, device=device)
        _FLASHINFER[device, heads] = workspace, counter
    workspace, counter = _FLASHINFER[device, heads]
    softmax, output_scale = scales
    trtllm_batch_decode_with_kv_cache_mla(
        query=query,
        kv_cache=cache.view(torch.float8_e4m3fn).unsqueeze(1),
        workspace_buffer=workspace,
        qk_nope_head_dim=128,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        block_tables=block_table,
        seq_lens=lengths,
        max_seq_len=max_seq,
        out=out,
        bmm1_scale=softmax,
        bmm2_scale=output_scale,
        enable_pdl=True,
        backend="trtllm-gen",
        multi_ctas_kv_counter_buffer=counter,
    )


class PreparedMla:
    """``max_context`` (the deployment's longest sequence) bounds the split count.
    ``core`` is "trtllm" and ``dcp`` is None, as the provider passes them: this core
    runs trtllm-gen for each rank's own heads over its whole KV cache (sparse verify's
    DCP layers merge their heads in mla.dcp). ``queries``: the query lengths q (spec verify: 1 + the draft
    length) prepared for every batch of rows divisible by q."""

    def __init__(
        self,
        attention,
        pitches,
        query_scratch,
        *,
        max_context=None,
        core="trtllm",
        dcp=None,
        queries=(1,),
    ):
        if core != "trtllm" or dcp is not None:
            raise ValueError(
                f"the SM107 MLA core is trtllm-gen without DCP, not {core!r} with "
                f"dcp={dcp!r}"
            )
        self.heads = attention.W_UK_T.shape[0]
        norms = attention.q_a_layernorm.weight, attention.kv_a_layernorm.weight
        self.weights: tuple = (*norms, attention.q_b_proj.weight, attention.W_UK_T)
        self.weights += (attention.W_UV, attention._q_scale_inv, attention._k_scale_inv)
        self.device, self.pitches = attention.q_b_proj.weight.device, pitches
        k_scale = attention._k_scale_float
        softmax = attention.scale * attention._q_scale_float * k_scale
        self.eps = cutlass.Float32(attention.rms_norm_eps)
        self.stock_scales = softmax, k_scale
        self.views = tuple(
            to_cute(w, 4 if w.dtype == torch.float32 else 16) for w in self.weights
        )
        self.query_scratch, self.kernels = query_scratch, {}
        self.query_type, self.query_buffers, self.query_views = MlaQuery, (), ()
        self.shapes = [(b, q) for b in pitches for q in queries if b % q == 0]
        # The split count only depends on this bound; seq_lens bound the work.
        self.max_seq = max_context or 1 << 17
        shape, bf16 = (max(pitches, default=0), self.heads, 512), torch.bfloat16
        self.latent = torch.empty(shape, dtype=bf16, device=self.device)

    def prepare_cache(self, kv):
        specs = tuple(layout(w) for w in (*self.weights, kv.view(torch.uint8)))
        query_specs = tuple(layout(w) for w in self.query_buffers)
        self.query_views = tuple(to_cute(w, 4) for w in self.query_buffers)
        for batch, q in self.shapes:
            device = self.device.index
            pitch = self.pitches[batch]
            args = batch, self.heads, pitch, specs, device, q
            query = to_cute(self.query_scratch[:batch])
            latent = to_cute(self.latent[:batch])
            self.kernels[batch, q] = (
                *compile_core(*args, self.query_type, query_specs),
                query,
                latent,
            )
            if kv.is_cuda:  # compile before graph capture
                table = torch.zeros(batch, 1, dtype=torch.int32, device=kv.device)
                ones = torch.full((batch,), q, dtype=torch.int32, device=kv.device)
                self.stock_core(kv, table, ones, batch, q)
        return self

    def stock_core(self, cache, block_table, lengths, batch, q=1):
        """trtllm-gen into the BF16 latent, PDL chained between our kernels."""
        reqs = batch // q
        query = self.query_scratch[:batch].view(torch.float8_e4m3fn)
        query = query.view(reqs, q, *query.shape[1:])
        out = self.latent[:batch].view(reqs, q, -1, 512)
        args = cache, block_table[:reqs], lengths[:reqs], self.max_seq
        trtllm_decode(query, *args, self.stock_scales, out)

    def run(
        self, projected, out, *, cache, slots, block_table, lengths, totals=None, q=1
    ):
        """``lengths``/``block_table``: this rank's KV. ``q`` rows per request (spec
        verify; ``slots`` per row). Rows of ``projected`` beyond the requests run as
        empty requests (zero output). ``totals`` (the requests' full lengths) belongs
        to the signature the model-level callers share with a DCP core; it is not read."""
        batch, s = projected.shape[0], stream(self.device)
        reqs = batch // q
        block_table, lengths = pad_requests(reqs, block_table, lengths)
        kv = to_cute(cache.view(torch.uint8))
        mq, v, query, latent = self.kernels[batch, q]
        qnorm, kvnorm, qb, uk, uv, qinv, kinv = self.views
        q_slots, x = to_cute(slots[:batch], 8), to_cute(projected[:, :2112])
        q_args = (x, qnorm, kvnorm, qb, uk, kv, q_slots, qinv, kinv, self.eps, query)
        out_view, gate = (
            to_cute(out),
            to_cute(projected[:, 2112 : 2112 + self.heads * 128]),
        )
        lens = to_cute(lengths[:reqs], 4)
        mq(*q_args, *self.query_views, s)
        self.stock_core(cache, block_table, lengths, batch, q)
        v(latent, uv, gate, lens, out_view, s)
        return out
