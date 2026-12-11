# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency MiniMax-M3.1 DSpark draft model: fused Markov sampling, the
TP-split context projection and fused norms (`drafter.py`)."""

from vllm.config import VllmConfig
from vllm.models.minimax_m3.common.dspark import MiniMaxM3DSparkForCausalLM

from .drafter import attach_drafter


class LowLatencyMiniMaxM3DSpark(MiniMaxM3DSparkForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        attach_drafter(self, vllm_config)
