# Kimi K3.1 (packed MXFP4)

| GPU | Tensor parallel | Coverage |
| --- | --- | --- |
| GB300 (SM103); 148-SM B300 (SM103) and B200/GB200 (SM100) with `sm148` | 16 (one NVLink domain); 8 | DFlash target verify steps of 8 rows a request (7 drafted tokens and the anchor) at 1 to 8 requests and of 5 rows a request at 1 to 12 requests (the 64-row envelope), without DCP or with DCP equal to TP, also as the decode role of a PD-disaggregated deployment; the DFlash2 draft decoder layers at one request; the DFlash2 Domino (corrector) draft's decoder layers at TP8 or TP16, any DFlash block size, one to eight requests. Served and measured end to end at TP16, one request; on GB200 (TP16 over four trays, `sm148`) served and measured end to end at one to four requests |

The Kimi K3.1 megakernel (`sgl_nvidia_mega/kimi_k31`) runs the DFlash target verify
step and the DFlash2 draft's decoder layers. It needs an SGLang with the Kimi K3.1
host bindings (sgl-project/sglang#48414); on an older SGLang its spec refuses every
configuration with that reason. It builds on its own
copy of the Kimi K3 base (`kimi_k31/k3` and its kernels in `kimi_k31/sm103/k3`), so
`sgl_nvidia_mega/kimi_k3` and the Kimi K3 path are unchanged.

The verify needs SGLang's KDA ReplaySSM spec rings (`--enable-linear-replayssm-spec`).
Their raw k / v records are stored in the dtype SGLang's pool declares for them, BF16
or FP32 (the same for both); the verify kernel writes that dtype and the KDA commit
folds it, so FP32 records keep the FP32 conv outputs exactly. Any other record dtype
refuses the setup at startup, with every reason.

Under DCP the verify's DSA top-k runs as one push and one merge per layer
(`dsa/exchange.py`, `sm103/dsa/topk_exchange.cuh`, adapted from radixark/sglang-k31#307):
each rank's local top-384 is multicast into every rank's symmetric slot, and one CTA
per row, launched early by PDL, takes the global top-2048 with SGLang's certificate
and exact fallback and writes this rank's KV rows and their count. It replaces
SGLang's candidate top-k, `DcpTopKMerge` and the localize step, and selects the same
set (the order of a row's keys differs). It serves DCP 8 or 16 over one NVLink domain
with multicast and contexts up to 2^24 - 1 tokens; elsewhere the verify logs why once
and keeps SGLang's chain.

Under DCP with the q mailbox, up to one wave of rows the verify's sparse attention runs
TcsDecode (4 CTAs a row), then TcsDecodePair
(2 CTAs a row), (`sm103/dsa/tcs_decode.py`, from vLLM's specialized K3.1 decode): a
cluster of CTAs per row on tcgen05 that pushes the merged rows and LSEs straight into
the head owners' mailboxes and re-arms the q mailbox, so DcpSparseValue, launched early
by PDL, only merges. It needs 96 gathered heads (DCP x heads per rank) and at most 16
owners; elsewhere the trtllm-gen core runs, its KV split sized from the rank's share
of the top-k (`dsa/mla.py` `cp_split_window`: ceil(2048 / DCP) keys, one CTA pair a
row at DCP8). The choice is logged once per width.

The verify serves up to 64 rows: 1 to 8 requests at 8 rows a request, 1 to 12 at 5 rows
(`verify_contract.served_request_batches`); every row-sized buffer and tactic table is
built for 64 rows. A captured verify size outside that is captured with SGLang's own
forward, and an SGLang that replays such a graph (instead of running the verify eagerly)
serves those rounds at its stock step; the DFlash runtime still runs the round.

The DFlash runtime composes the round from SGLang's phases where SGLang binds them. Where
SGLang splits its aux append around the accept (`aux_project` / `aux_store`), the
projection of the verify block (the context fc, the corrector's context, each draft
layer's latent and rotated k_pe) launches on the aux side stream right after the verify,
beside the accept and the KDA commit; only the committed rows' writes (the draft pool,
the draft window ring, the corrector's window) follow the accept. The draft's and the
verify's forward metadata and graph inputs are planned on a highest-priority plan stream
right after the block's preparation, beside the aux and the draft graph; the verify is
planned beside the draft graph only where SGLang keeps the draft runner's graph inputs
private (`private_graph_inputs`), since its process-wide input pool would otherwise share
them with the verify's. Both change stream order only.

A transformer-corrector draft (sgl-project/sglang#52165, e.g. the Domino projector and
2-layer corrector of Kimi-K3.1-Dflash2-Preview-v2) keeps SGLang's draft forward; inside
its draft CUDA graph the DFlash runtime replaces the corrector's head and rollout when
SGLang binds `corrector_sampler`. The block's candidate pool is selected on one NVLink
multimem all-gather of each rank's top candidates (two CuTe cluster selects, the same
pool set and base logits as SGLang's NCCL path, ties at the pool's boundary aside); the
shard's lm_head GEMM before them runs on the megakernel's split-K projection over the
block's rows (one N tile, the weight read once; up to 40 rows, wider batches keep
cuBLAS, which measured faster at 64), with its own FP32 summation order before each
logit's BF16 rounding. The whole block's rollout runs as one CuTe launch, one 8-CTA
cluster per request, instead of ~30 launches per slot: a rolled layer loop, context keys
and values staged in shared memory once, split cluster barriers, and each CTA computing
its own head's cross query (one cluster barrier fewer per layer), bitwise equal to the
first cluster kernel. The rollout's arithmetic is SGLang's with its own
summation order (tolerance numerics); a setup either kernel does not serve keeps
SGLang's head or rollout, logged once on TP rank 0. The rollout is chosen per captured
draft-graph size: sizes whose clusters fit one wave (8 CTAs a request) run it, larger
captured sizes keep SGLang's rollout and head in their graphs.

The Domino draft's five sliding-window MLA decoder layers run on the megakernel chain
(`kimi_k31/draft/domino.py`, `sm103/draft/layers.py`) at every draft-graph width of
whole blocks of up to eight requests (at TP8 up to 40 rows; wider draft graphs keep
SGLang's layers, where its GEMMs and two-shot all-reduce measured faster): the conv projections, the o-projection and down
projection with their all-reduce, residual add and RMSNorm (a tiled producer and the
target's all-reduce consumer on multicast mailboxes, sized to the widest served batch
with one parity), gate_up, and the attention's
fused_a, query (with the block's KV insert) and W_UV. The attention core stays SGLang's
rank-local window MLA, on the megakernel's FP8 query (written in place into the chain's
latent through the backend's `forward_window_latent` where SGLang has it: the same
trtllm-gen decode without the LSE, zero-key fixup and output copy a rank-local window
does not need), when the draft attention is rank-local: without DCP, or with an SGLang that runs the draft's window attention
rank-local under DCP (over its rank-local window ring next to the DCP-sharded draft
pool, which the DFlash runtime fills and writes the draft block into, or over a
replicated draft pool). With DCP-sharded draft KV (or a pool
that is not plain FP8 MLA) the chain runs SGLang's whole MLA sublayer as its attention,
logged once with the reason: the MK attention around SGLang's DCP query all-gather and
LSE combine measured no gain. Numerics are tolerance (the side-1 conv on each rank's
partial, the all-reduce's rank-order sum, the query's own accumulation order before its
FP8 rounding).

With the corrector's head and rollout on the megakernel, the whole draft (the layer chain,
the candidate-pool head and the rollout) is one draft CUDA graph per batch size. Inside
it, the rollout's inputs that the layers do not produce (the block anchors, the
corrector's context window and its validity, each slot's noise) are staged on a forked
stream from the graph's head, beside the layers, and the corrector's two input
projections run on a second forked stream after the pool head's lm_head GEMM, beside its
latency-bound selections and all-gather. Both are bitwise-neutral (the same ops in the
same order, only on other streams).

At TP8 the routed experts of 5 to 7 verify rows (one request at 4 or 5-6 draft tokens)
copy the MXFP8 plan the routing kernel writes, as at 8 rows, instead of every CTA
quantizing the FP32 rows (the same bytes; sgl-project/sgl-nvidia-mega#99).
