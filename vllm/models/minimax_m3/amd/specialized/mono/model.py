# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mono MiniMax-M3 language model: the general class, with supported decode
steps routed to the whole-layer mono kernels."""

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.models.minimax_m3.amd.model import MiniMaxM3SparseForCausalLM
from vllm.models.model import options

from . import DECODE, Options


class MonoMiniMaxM3(MiniMaxM3SparseForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._mono = None
        self._mono_steps = 0
        if DECODE not in options(vllm_config, Options).kernels:
            return
        from .dispatch import MonoDecode, config_refusal

        # Checks only the built layers can answer; the deployment passed supports().
        if why := config_refusal(vllm_config, self.model):
            raise ValueError(f"MiniMax-M3 mono decode unsupported: {why}")
        self._mono = MonoDecode(self.model, vllm_config)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {} if self._mono is None else {"mono steps": self._mono_steps}

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        mono = self._mono
        if mono is not None and mono.supports(
            input_ids, positions, intermediate_tensors, inputs_embeds
        ):
            self._mono_steps += 1
            return mono.forward(input_ids, positions, inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
