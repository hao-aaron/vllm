# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mono MiniMax-M3 language model: the general class, with supported decode
steps routed to the mono kernels."""

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.models.minimax_m3.amd.model import MiniMaxM3SparseForCausalLM
from vllm.models.model import options

from . import MonoOptions
from .dispatch import MonoDecode

logger = init_logger(__name__)


class MonoMiniMaxM3(MiniMaxM3SparseForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        check = options(vllm_config, MonoOptions).mono_check
        self._mono = MonoDecode(self.model, check=check)
        self._mono_steps = 0

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"mono steps": self._mono_steps}

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        if self._mono.supports(
            input_ids, positions, intermediate_tensors, inputs_embeds
        ):
            self._mono_steps += 1
            logger.info_once(
                "MiniMax-M3 mono decode %s %d-token steps",
                "captures" if torch.cuda.is_current_stream_capturing() else "runs",
                positions.numel(),
                scope="process",
            )
            return self._mono.forward(input_ids, positions, inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
