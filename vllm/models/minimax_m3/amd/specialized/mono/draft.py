# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mono MiniMax-M3.1 DSpark draft model: supported draft steps run the draft
layers on the drafter kernels."""

from vllm.config import VllmConfig
from vllm.models.minimax_m3.amd.dspark import (
    MiniMaxM3DSparkForCausalLM,
    MiniMaxM3DSparkModel,
)

from .drafter.dispatch import DrafterDecode


class MonoMiniMaxM3DSparkModel(MiniMaxM3DSparkModel):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        super().__init__(
            vllm_config=vllm_config, start_layer_id=start_layer_id, prefix=prefix
        )
        self._mono_drafter = DrafterDecode(self, vllm_config)
        self._mono_steps = 0

    def __call__(self, *args, **kwargs):
        # Ahead of torch.compile's wrapper: the kernels launch outside the graph.
        out = self._mono_drafter.maybe_forward(*args, **kwargs)
        if out is not None:
            self._mono_steps += 1
            return out
        return super().__call__(*args, **kwargs)


class MonoMiniMaxM3DSpark(MiniMaxM3DSparkForCausalLM):
    model_cls = MonoMiniMaxM3DSparkModel
