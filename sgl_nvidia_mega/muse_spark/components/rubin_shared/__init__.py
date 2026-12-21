# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""The Rubin line's copies of the ``components`` modules that the ``--enable-nvidia-megakernel`` slots changed, as the
Rubin line runs them (its ``MUSE_VR_*`` opt-in switches).

Not imported as this package: on an sm_107 device ``components._register_all_sm107`` imports each copy under the name
of the module it replaces, with that module's file location (``components.RUBIN_SHARED``), so each finds its CUDA
sources and its sibling modules as the Rubin line has them. Keep each copy as the Rubin line has it.
"""
