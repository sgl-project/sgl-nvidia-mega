# Muse Spark (NVFP4)

| GPU | Tensor parallel | Coverage |
| --- | --- | --- |
| GB300 (SM103) | 4 (EP4) | DFlash target verify (sliding-window and full-attention layers, the input norm, the draft's context projection) and the DFlash2 draft's boundary, at 1 to 34 requests; the PD prefill role's prefill QK norm and sharded context projection |
| GB300 (SM103) | 8 (EP8, two trays); 16 (EP16, four trays of one NVLink domain) | The one-request verify step on TensorRT-LLM's decode megakernel (`verify_mk`, layers 1-60), the DFlash2 draft's candidates and boundary; at 16 the 16-rank draft boundary and the small-M verify tail |
| GB300 (SM103) | 8 as the decode role of a PD-disaggregated deployment | Multi-request verify steps (the expert placement over the two-window ring, the router and expert calls, the attention boundary of wide steps, the verify tail) and the draft layers |

Prefill (outside the PD prefill role's two slots), extend and any step a slot does not serve run SGLang's own code. The kernels are built for sm_103 only: `--enable-nvidia-megakernel` is refused on any other GPU. The Rubin (sm_107) line keeps its own loader and is not served by the flag ([PORT-NOTES-sm103.md](../../sgl_nvidia_mega/muse_spark/PORT-NOTES-sm103.md)).

## Requirements

- 4, 8 or 16 x GB300 (8 and 16 on trays of one NVLink domain)
- `--quantization modelopt_fp4`, `--moe-runner-backend flashinfer_trtllm`, `--speculative-algorithm DFLASH`, and decode CUDA graphs on for any server that runs target verify
- `SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=0`: the slots that fuse the activation quant are built for one scale per tensor
- The 16-rank draft boundary (`draft2`) runs on the workspace of SGLang's custom all-reduce: a server with `--disable-custom-all-reduce` leaves it off, with that reason in the startup summary
- Waits on another GPU have a deadline below SGLang's watchdog; a rank that misses it faults, so no token from a failed step is returned

## Launch

TP4 on one GB300 tray:

```bash
SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=0 \
python -m sglang.launch_server \
  --model-path meta-models/Muse-Spark-Open-816B-A42B-NVFP4 \
  --trust-remote-code \
  --tp 4 --ep-size 4 \
  --quantization modelopt_fp4 \
  --moe-runner-backend flashinfer_trtllm \
  --kv-cache-dtype fp8_e4m3 \
  --page-size 128 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Muse-Spark-Open-DFlash2 \
  --speculative-num-draft-tokens 8 \
  --speculative-draft-attention-backend trtllm_mha \
  --enable-layernorm-sp --enable-megamoe-for-layernorm-sp \
  --max-running-requests 34 --cuda-graph-max-bs-decode 34 \
  --reasoning-parser muse \
  --enable-nvidia-megakernel
```

## Slots

Every kernel is a slot of `--enable-nvidia-megakernel`; no environment variable turns one on. `runtime.SHIPPED_SLOTS` lists them and `runtime/slots.py` holds each one's rule and what it does. The rules decide once per setup from what each slot's kernels are built for (the TP group, the role, the page size, the widest captured verify step, the draft attention backend), and the startup summary names every slot left off with its reason. A slot also checks each call against what it reads at run time and hands that call back to SGLang's code when it does not fit.

| Group | Slots | Where the rules turn them on |
| --- | --- | --- |
| Target verify, one request | `verify_mk` | TP8 / TP16 (TEP8, TEP16), pages of 128 |
| DFlash2 draft | `draft_candidates`, `draft_boundary`, `draft_kv_append`, `draft3`, `draft5`, `draft6` | wherever their row counts and draft backend fit |
| TP16 | `draft2`, `mintail3`, `mintail4`, `host2`, `selector_proj_overlap` | `draft2`, `mintail4` at TP16 only; the others at TP4 / TP8 / TP16 where their rows fit |
| TP4 / TP8 | `input_norm`, `prefill_qkn`, `ctx_proj_prefill_shard`, `ctx_proj_overlap`, `full_attn_wide`, `swa_t` | by role (decode / verify or prefill) and request count |
| PD decode | `rwp`, `skew2`, `m9`, `fxt1`, `pt19`, `dmoe6`, `mka`, `dmoe8`, `mkb`, `m11`, `hop3s1`, `hop2aro`, `dswa`, `dtail1` | by page size, the widest captured verify step and what each needs |

`runtime.NUMERICS_CHANGE_SLOTS` lists the slots that are not bitwise with the code they replace; they are checked with the accuracy comparison below.

`SGLANG_NVIDIA_MEGAKERNEL_SLOTS` (comma-separated) replaces the shipped list, for tests and bisecting; empty runs every step's stock code. A listed slot whose prerequisite is missing refuses the start.

## What SGLang provides

Some paths these kernels use are SGLang's own and run with or without the megakernel: the custom all-reduce's 16-rank two-shot push workspace, which `draft2` reads through SGLang's megakernel binding (`MegakernelBinding.lamport_two_shot_view()` and `uses_lamport_two_shot()`); the TP group's push all-gather, which `dtail1` checks through `GroupCoordinator.uses_push_all_gather()` before it gathers the verify tail; and SGLang's own optimizations of the decode round, PD and the MoE finalize. The package declares the names it reads in each module's `SGLANG_READS`, and `test/unit/test_contract.py` checks them.

## Tests

- Unit (CPU): `test/unit/test_muse_spark_*.py`: each slot's rule on the served points, the plan, the hooks and the refusals.
- E2E (4 x GB300, TP4, in CI as `run-ci-sglang:muse_spark`): `test_muse_spark_acc.py` (GSM8K against native SGLang, one at a time and 34 at a time, paired sign test), `test_muse_spark_perf.py` (static decode table at 1, 16 and 34 requests, no point may regress beyond the noise) and `test_muse_spark_stock_parity.py` (the flag with no slot answers exactly as native SGLang). TP8, TP16 and the PD roles need more than one tray and are not run in CI.
