# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The general DeepSeek-V4 model whose eligible decoder layers run decode steps
as the mono layer; other steps and layers run the general code."""

from typing import Any

import torch

from vllm.models.deepseek_v4.amd.model import (
    DeepseekV4DecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4Model,
)

from .decode import MonoDecodeLayer


class MonoDeepseekV4DecoderLayer(DeepseekV4DecoderLayer):
    def __init__(self, vllm_config, *args: Any, **kwargs: Any) -> None:
        super().__init__(vllm_config, *args, **kwargs)
        self.mono = MonoDecodeLayer.create(self, vllm_config)
        self.mono_rows: set[int] = set()

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
    ]:
        if self.mono is not None:
            out = self.mono(self, x, positions, input_ids, post_mix, res_mix, residual)
            if out is not None:
                self.mono_rows.add(x.shape[0])
                return out
        return super().forward(x, positions, input_ids, post_mix, res_mix, residual)


class MonoDeepseekV4Model(DeepseekV4Model):
    decoder_layer_cls = MonoDeepseekV4DecoderLayer


class MonoDeepseekV4(DeepseekV4ForCausalLM):
    model_cls = MonoDeepseekV4Model

    def process_weights_after_loading(self) -> None:
        # The kernels read the weights after the general preshuffle.
        super().process_weights_after_loading()
        for layer in self._mono_layers():
            layer.mono.prepare(layer)

    def _mono_layers(self) -> list[MonoDeepseekV4DecoderLayer]:
        return [
            m
            for m in self.modules()
            if isinstance(m, MonoDeepseekV4DecoderLayer) and m.mono is not None
        ]

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        rows = set().union(*(m.mono_rows for m in self._mono_layers()))
        return {"decode rows": sorted(rows)}
