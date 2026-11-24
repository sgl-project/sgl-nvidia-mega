# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# stand-in for vllm.envs: the one flag sparse_mla_cute reads (TP8 8-head split softmax; off at 16 heads).
import os

VLLM_DSV41_SD_TP8_MLA_SPLIT_SOFTMAX = (
    os.environ.get("VLLM_DSV41_SD_TP8_MLA_SPLIT_SOFTMAX", "0") == "1"
)
