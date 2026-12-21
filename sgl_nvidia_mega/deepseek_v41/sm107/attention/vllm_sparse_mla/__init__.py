# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# vLLM 49cb2bbf7's sparse-MLA decode kernel (SparseMlaDecodeCute, vllm/models/deepseek_v41/nvidia/
# specialized_decode/attention/sparse_mla_cute.py) and the CuTe DSL helpers it imports (vllm/cute_utils), vendored
# unchanged but for two import lines (vllm.cute_utils / ...primitives -> this package) and vLLM's 8-head
# split-softmax switch (vllm.envs), fixed at its default (off). Apache-2.0;
# the SPDX headers are kept in every file. The DeepSeek-V4.1 attention step runs it on SGLang's uniform-E4M3 shadow
# of the V4 KV pools at attention TP4 (16 heads), 13-48 query rows (attnE: attention/chain.py attnE_decode).
