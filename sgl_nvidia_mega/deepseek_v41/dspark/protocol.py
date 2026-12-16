# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The worker names consumed by the DSpark runtime."""

DSPARK_BINDINGS = frozenset(
    {
        "device",
        "gamma",
        "verify_num_draft_tokens",
        "target_worker",
        "target_model_runner",
        "draft_model_runner",
        "draft_model",
        "kv_injector",
        "tp_sync",
        "verify_planner",
        "observers",
        "simulated_correct_len",
        "simulated_acc_len_rng",
        "proposer",
        "draft_sampler",
        "draft_context",
        "observe_acceptance",
        "commit_target_mamba_states",
        # The FutureMap's deferred step inputs: taken for the step-input launch (SGLang
        # gathers them now for a round without it), then recorded after a launch that
        # read them from the relay
        "take_step_input_relay",
        "note_relay_step_inputs",
        # the draft graph's input slots, for the step-input launch to fill
        "fused_input_slots",
        # declared: every served round waits for the previous step's result readback
        # itself, right before its verify (DSparkRuntime._round)
        "wait_result_readback",
    }
)
RUNTIME = "sgl_nvidia_mega.deepseek_v41.dspark.runtime:DSparkRuntime"
