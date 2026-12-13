# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DRAFT-3: stand-ins for the two TensorRT-LLM imports the vendored drafter ops make (logger, Mapping); no tensorrt_llm
package is put on the server's path (sglang / flashinfer probe for it)."""

import logging

logger = logging.getLogger("draft3.trtops")


class Mapping:  # only used as a type annotation by drafter_hop
    pass
