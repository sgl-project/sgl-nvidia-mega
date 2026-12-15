# Muse Spark kernels on GB300 (sm_103)

This line serves GB300 (sm_103) only: `spec.REQUIREMENTS.device_targets` is `{"sm_103"}`. Every kernel is a slot of
`--enable-nvidia-megakernel` (`runtime/slots.py` holds each slot's rule); the flag decides which run on a setup, and no
environment variable turns one on or off.

## sm_103 limits, and how the kernels meet them

| sm_103 (GB300) | These kernels |
|---|---|
| 227 KiB dynamic shared memory per block (232448 B) | `draft_gemv` token tiles 32 and 64 exceed it and are guarded; every other kernel fits |
| 512 tensor-memory columns per SM | every kernel allocates at most 512 columns |
| clusters of at most 16 CTAs (non-portable) | every cluster launch is at most 16 |
| 152 SMs | grids are sized from the device's SM count at run time |

`draft_gemv` / `draft_boundary`: the default SwiGLU tactic's shared-memory ring is 240 KiB at token tile 32 and 298 KiB
at 64. `draft_gemv.fits()` compares the ring with the device's per-block opt-in, and `draft_boundary` keeps the stock
projections for a row block whose tile does not fit (counted as `draft_gemv: token tile exceeds the device's shared
memory`). At the served row bound (tiles 8 and 16) nothing changes.

## Components

The slots' components are listed in `components.COMPONENTS` (GB300-only ones in `components.SM103`) and the msfp
plugins in `msfp.SLOT_PLUGINS`. On Rubin (sm_107) the loader runs the Rubin line's loader instead: its `MUSE_VR_*`
opt-in components (`components.SM107_COMPONENTS`, the Rubin set in `muse_spark/sm107`), with the Rubin line's copies
of the modules the slots changed (`components/rubin_shared`); the flag serves GB300 only.

## One request at TP8: verify_mk

`verify_mk` (a slot of the flag) runs TensorRT-LLM's Muse Spark decode megakernel, ported to sm_103a, on
target layers 1-60 of the one-request verify step at TP8 = EP8 with FP8 KV pages of 128 and 8 draft tokens; any other
setup is refused at install, and any other step runs SGLang's layers. The loader registers it on sm_103 only
(`components.SM103`). [sm103/README.md](sm103/README.md) describes the port.

## Checked on a GB300

Historical (before the slots: the components were opt-in switches then). NVIDIA GB300 (152 SMs, CUDA 13.4), image `lmsysorg/sglang@sha256:9e6f6097...` (SGLang `306ccf6`), TP4, Muse Spark
Open 816B-A42B NVFP4 with the DFlash2 draft, real draft acceptance:

| GSM8K, 5-shot, 1319 questions, greedy (`sglang.test.few_shot_gsm8k`) | Accuracy | Invalid | Accept length |
|---|---|---|---|
| this package, `MUSE_VR_*` components on, NVFP4 KV | 0.953 | 0.000 | ~5.1 |
| stock SGLang, no components, FP8 KV | 0.951 | 0.000 | ~3.8 |

The stock run uses FP8 KV because stock SGLang rejects DFLASH over native NVFP4 KV (`nvfp4_kv`'s resolution step is
what accepts it). `bench_serving` (random, ISL 8192, OSL 512, concurrency 112, 448 prompts) with the components on: 448
of 448 completed, accept length 6.47, output 2643 tok/s, median TPOT 14.5 ms (not tuned).

Each decode step runs the DFLASH draft CUDA graph (about 1 ms) and then the target-verify CUDA graph (about 8 ms), with
the verify sampling and the draft KV append eager between them; prefill runs SGLang's breakable prefill graph.

## Open

- SGLang's all-reduce logs `multicast = False` at TP4 on a GB300: its sm_100-family table has no multicast block count
  for 4 ranks. Multicast itself works on these nodes.
