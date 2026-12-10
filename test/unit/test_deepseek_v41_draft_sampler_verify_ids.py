# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""SGLang hands the DSpark draft steps its verify ids buffer only where the factory says
it takes it (``takes_verify_ids``); the flag must hold where build_steps takes it."""

import inspect

from sgl_nvidia_mega.deepseek_v41 import draft, sampler


def test_the_factory_says_it_takes_the_verify_ids():
    proposal = draft.DraftProposal.__new__(draft.DraftProposal)
    assert getattr(proposal._draft_sampler, "takes_verify_ids", False) is True


def test_the_flag_matches_build_steps():
    assert "verify_ids" in inspect.signature(sampler.build_steps).parameters
