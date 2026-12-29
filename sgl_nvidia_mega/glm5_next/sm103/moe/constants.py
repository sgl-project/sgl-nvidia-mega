# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fixed geometry of GLM-5.3-Flash (Glm5Next) routed-expert layers on SM103."""

HIDDEN = 4096  # model hidden size (K of FC1, N of FC2)
NUM_EXPERTS = 288  # routed experts (9 warps x 32 lanes)
TOP_K = 8  # experts per token
ROUTED_SCALE = 2.5  # routed scaling factor
SWIGLU_LIMIT = 10.0  # asymmetric gate upper / symmetric up clamp
MOE_FLASH_MAX_M = 16  # default moe_flash dispatch ceiling (M <= 16)
MAX_ROWS = 32  # packed engine / oneshot_ar_mhc max tokens (M <= 32)
# In-kernel (fused) top-8 routing ceiling. The engine's route_in_smem serves up to MAX_ROWS rows
# (8 warps, one row per warp per pass), so this is a dispatch choice, not a kernel limit: rows
# 1..8 route in one parallel pass. Default 4 keeps the original dispatch; the env below raises it
# (e.g. 6 for the TP4 MTP-5 verify, 8 for TP8) and is clamped to [0, MAX_ROWS].
MOE_FLASH_FUSED_ROUTE_MAX_M = 4
MOE_FLASH_FUSED_ROUTE_MAX_M_ENV = "SGLANG_NVIDIA_MEGA_MOE_FUSED_ROUTE_MAX_M"
SUPPORTED_INTER = (256, 512, 1024)  # TP8=256 (q=4), TP4=512 (q=8), TP2=1024 (q=16)
