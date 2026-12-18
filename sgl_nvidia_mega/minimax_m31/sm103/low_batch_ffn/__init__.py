# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The low-batch routed MoE of a MiniMax-M3.1 layer on SM103, in CuTe DSL: three
launches for the routed experts of 1-32 rows, at 768 or 384 intermediate columns a
rank (TP4 or TP8).

- ``front_cute.LowBatchFront``: the top-4 routing, the routed input's per-token NVFP4
  and the routing record (``route_cute``);
- ``gemm_cute.RoutedFc1``: FC1 with SwiGLU-OAI, which quantizes its rows per token
  tile for FC2;
- ``gemm_cute.RoutedFc2``: FC2, unweighted rows in the record's permuted order.

``ffn`` compiles them and binds them to a layer's weights and buffers; ``shapes``
holds what they are built for and imports without CuTe DSL. Nothing is imported here:
the kernel modules need ``cutlass``.
"""
