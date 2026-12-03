# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency GLM-5.3-Flash MTP draft model."""

import weakref
from typing import Any

import torch
import torch.nn as nn

from vllm.models.glm5next.common.mtp import Glm5NextMTP, Glm5NextMultiTokenPredictor
from vllm.models.model import Model

from .runtime import DecodeConfig
from .runtime.draft import SpecializedDraft


class _Predictor(Glm5NextMultiTokenPredictor):
    _decode: SpecializedDraft | None = None
    prefill_rows: torch.Tensor | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        previous_hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if self._decode is not None:
            step = self._decode.plan(positions)
            if step is not None:
                layer = self._mtp_layers[spec_step_idx % self.num_mtp_layers]
                return self._decode.run(
                    layer,
                    step,
                    input_ids,
                    inputs_embeds,
                    previous_hidden_states,
                    self.prefill_rows,
                )
        return super().forward(
            input_ids, positions, previous_hidden_states, inputs_embeds, spec_step_idx
        )


class LowLatencyGlm5NextMTP(Model, Glm5NextMTP):
    predictor_cls = _Predictor
    _target: weakref.ref | None = None  # not a submodule

    def link_target(self, target: nn.Module) -> None:
        """The target whose indexer key pool this draft shares."""
        self._target = weakref.ref(target)

    def build_executor(self, config: DecodeConfig) -> None:
        """From the speculator's `warmup`; collective across TP ranks."""
        self.model._decode = SpecializedDraft(self.model, config)

    def indexer_kpool_stage(self) -> Any:
        target = None if self._target is None else self._target()
        return None if target is None else target.indexer_kpool_stage()

    def set_prefill_rows(self, rows: torch.Tensor) -> None:
        """The speculator's [max_num_reqs] last-token rows of a draft prefill."""
        self.model.prefill_rows = rows
