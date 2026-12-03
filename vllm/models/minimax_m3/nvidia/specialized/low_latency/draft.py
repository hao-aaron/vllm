# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency MiniMax-M3.1 DSpark draft model: fused Markov sampling, the
TP-split context projection and fused norms."""

from typing import Any

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.models.minimax_m3.nvidia.dspark import MiniMaxM3DSparkForCausalLM
from vllm.models.model import Model

from .drafter import FusedMarkovSampler, ShardedContextFc, build_drafter

logger = init_logger(__name__)


class LowLatencyMiniMaxM3DSpark(Model, MiniMaxM3DSparkForCausalLM):
    # Warmed up by the speculator (`LowLatencyDSpark.warmup`).
    sampler: FusedMarkovSampler | None = None
    _sampler_ran = False
    _context_fc: ShardedContextFc | None = None

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if self.sampler is None:
            self.sampler = build_drafter(self, get_current_vllm_config())
            self._context_fc = ShardedContextFc(self, super().combine_hidden_states)

    def sample_sequential(
        self, speculator: Any, num_reqs: int, head_hidden: torch.Tensor
    ) -> bool:
        """The Markov steps on fused kernels; False leaves a step to the stock loop.
        A draft hook: DSpark probes it to decide batch-sharded sampling."""
        if self.sampler is None or not self.sampler(speculator, num_reqs, head_hidden):
            return False
        self._sampler_ran = True
        logger.info_once(
            "Fused DSpark sampler ran (sample_sequential)", scope="process"
        )
        logger.info_once(
            "Fused DSpark sampler %s %d-request steps",
            "captures" if torch.cuda.is_current_stream_capturing() else "runs",
            num_reqs,
            scope="process",
        )
        return True

    def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._context_fc is None:
            return super().combine_hidden_states(hidden_states)
        return self._context_fc(hidden_states)
