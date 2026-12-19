# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-3 vendored copy of TensorRT-LLM's sm_103__tep drafter ops (github mamingyuan-nv/TensorRT-LLM-muse-spark
@ minma/muse-spark-gb300-dep-1130 8bd9379d, models/musespark_open/muse_spark_open_816b_a42b_nvfp4__sm_103__tep/ops,
Apache-2.0): gemm/{splitk_gemm, batch_splitk_gemm, fixed_low_m_gemm, conv_coef_gemm, gate_up_silu_gemm},
spec/dflash2_block_conv, allreduce/drafter_hop (bf16 helpers only), _op (catalog/_op.py). Modified by NVIDIA: the
tensorrt_llm imports are rewritten (to ._op / ._trtstub) and the files are formatted with this repository's lint
(isort, ruff format, unquoted annotations); the kernel code is otherwise unchanged."""
