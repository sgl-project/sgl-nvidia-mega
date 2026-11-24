# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# current_cu_stream from vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py (vLLM 49cb2bbf7).
import cuda.bindings.driver as cuda
import torch


def current_cu_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)
