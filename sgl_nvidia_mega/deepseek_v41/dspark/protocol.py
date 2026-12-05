# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The worker names consumed by the DSpark runtime."""

DSPARK_BINDINGS = frozenset(
    {
        "graph_owners",
        "relay_lease",
        "publish_acceptance",
        "device",
        "gamma",
        "random_seed",
        "simulated_correct_len",
        "simulated_acc_len_rng",
        "verify_num_draft_tokens",
        "target_worker",
        "target_model_runner",
        "draft_model_runner",
        "draft_model",
        "kv_injector",
        "tp_sync",
        "draft_context",
        "verify_planner",
        "observers",
        "observe_acceptance",
        "commit_target_mamba_states",
        "commit_hidden",
        "propose",
        "draft_block_ids_view",
        "draft_sampler",
    }
)
DSPARK_GUARDS = {}
RUNTIME = "sgl_nvidia_mega.deepseek_v41.dspark.runtime:DSparkRuntime"
