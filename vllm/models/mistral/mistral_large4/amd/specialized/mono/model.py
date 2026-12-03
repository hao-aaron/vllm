# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mono Mistral Large 4 text model: the general class whose backbone runs
covered decode steps as one FlyDSL launch per MoE layer."""

import weakref
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.models.mistral.mistral_large4.amd.model import (
    MistralLarge4ForCausalLM,
    MistralLarge4Model,
)

from .runtime import decode_config
from .runtime.decode import SpecializedDecode


class MonoMistralLarge4Backbone(MistralLarge4Model):
    """The general backbone; `forward` runs planned steps on the kernels."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.decode_config = decode_config(vllm_config)
        self.max_model_len = vllm_config.model_config.max_model_len
        self.specialized_decode: SpecializedDecode | None = None

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: object = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self.specialized_decode
        if decode is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )
        step = decode.plan(positions, intermediate_tensors)
        hidden = (
            decode.run(step, input_ids, positions, inputs_embeds)
            if step is not None
            else self._stock_forward(input_ids, positions, inputs_embeds)
        )
        decode.after_step()
        return hidden


class MonoMistralLarge4(MistralLarge4ForCausalLM):
    model_cls = MonoMistralLarge4Backbone

    def warmup(self) -> None:
        # After load, before memory profiling, so the repacked weights count.
        super().warmup()
        backbone = self.model
        decode = SpecializedDecode(
            backbone, backbone.decode_config, backbone.max_model_len
        )
        backbone.specialized_decode = decode
        finalizer: Any = weakref.finalize(self, decode.close)
        finalizer.atexit = False

    def _fast_path(self) -> dict[str, Any]:
        """Whether this rank ran any step on the kernels (tests/specialized/e2e.py)."""
        decode = self.model.specialized_decode
        return {"mono_decode": decode is not None and decode.mono_steps > 0}
