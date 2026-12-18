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

**Tests.** `test/e2e/test_kimi_k31_server.py` compares the megakernel with native SGLang at
GB300 TP16 (four hosts of four GPUs): GSM8K-200 accuracy and acceptance length, and decode
speed per user at 2K, 16K and 64K tokens of context, each with a verdict. The setup does
not fit SGLang's GPU CI runner, so it is not in `test/e2e/ci_models.yaml`: launch each arm by
hand with the arguments in `test/e2e/kimi_k31_server.py` and run the tests against it.

**TP8/DCP8 and TP16/DCP16.** Under DCP the verify's DSA top-k runs as one push and one
merge per layer (`dsa/exchange.py`), the query and the head partials go through NVLink
mailboxes (`sm103/dsa/mailbox.py`), the sparse core is the pushing tensor-core decode
(`sm103/dsa/tcs_decode.py`), the index front reads the indexer rows of the packed
projection (`sm103/dsa/index_front.py`, up to 32 rows) and the qkv-a projection is
TP-sharded with its latent all-gathered from the GEMM epilogue (`dsa/latent.py`). A setup
these kernels do not serve logs why once and keeps SGLang's DCP chain. The DFlash runtime
then writes SGLang's draft KV ring, splits SGLang's aux append around the accept (one
fused store kernel), plans the draft's and the verify's metadata on a plan stream beside
the draft graph, and runs a sampled batch's accept with block verification in one launch
(`dflash/topp_accept.py`). The Domino draft's layers run on the megakernel chain
(`draft/domino.py`) with SGLang's MLA sublayer as their attention; at TP16 without DCP the
draft runs the head-space window chain (`draft/serving.py`). These need the SGLang bindings
of sgl-project/sglang#54680.
