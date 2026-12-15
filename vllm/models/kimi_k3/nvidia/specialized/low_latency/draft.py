# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency drafters, per draft architecture (see `speculator.py`)."""

from vllm.models.kimi_k3.nvidia.drafter.gqa import SpecializedQwen3DSparkForCausalLM
from vllm.models.kimi_k3.nvidia.drafter.model import SpecializedK3DSparkForCausalLM

__all__ = ["SpecializedK3DSparkForCausalLM", "SpecializedQwen3DSparkForCausalLM"]
