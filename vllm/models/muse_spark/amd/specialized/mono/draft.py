# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mono DSpark draft: its layers as one FlyDSL launch a step and its Markov
rounds as one launch a round, where they cover the step."""

import torch

from vllm.config import VllmConfig
from vllm.models.model import Model
from vllm.models.muse_spark.amd.dspark import MuseSparkDSparkForCausalLM

from . import fused_markov
from .drafter import DSparkDrafter, attach_drafter


class MonoMuseSparkDSpark(Model, MuseSparkDSparkForCausalLM):
    mono: DSparkDrafter | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # Batch-sharded sampling keeps the speculator's own sharded loop.
        if not vllm_config.parallel_config.enable_batch_sharded_sampling:
            self.sample_sequential = fused_markov.sample_sequential  # type: ignore[assignment]

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        if self.mono is not None:  # a reload: rebuild over the new weights
            attach_drafter(self)
        if hasattr(self, "sample_sequential"):
            # The fused rounds sample in draft ids, so they need d2t = 0.
            self.d2t_is_identity = not self.draft_id_to_target_id.any().item()

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Ahead of the draft model's compiled __call__: the kernels or stock.
        if self.mono is not None:
            out = self.mono.try_forward(self.model, input_ids, positions, inputs_embeds)
            if out is not None:
                return out
        return super().forward(input_ids, positions, inputs_embeds)
