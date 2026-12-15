# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4-35B mono models: the general ROCm models whose eligible decode and
MTP verify steps run as FlyDSL launches, built in warmup()."""

from typing import Any

import torch

from vllm.models.qwen4_exp.amd.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
)
from vllm.sequence import IntermediateTensors

from .runtime import MonoDecode


class MonoQwen4ExpModel(Qwen4ExpModel):
    mono: MonoDecode | None = None

    def _fused_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
        ngram_context: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """A planned step's launches. With the vision encoder loaded the runner
        also passes `inputs_embeds`; a planned step has no prefill, so they are
        the plain embedding of `input_ids`, which the launches compute."""
        if self.mono is None or intermediate_tensors is not None or input_ids is None:
            return None
        step = self.mono.plan(positions, input_ids, ngram_context)
        if step is None:
            return None
        hidden_states = self.mono.forward(
            step, input_ids, positions, query_start_loc, ngram_context
        )
        if self.mono.capture_warmup():
            return None  # and the general forward, for the size's PIECEWISE graph
        return hidden_states


class MonoQwen4Exp(Qwen4ExpForCausalLM):
    model_cls = MonoQwen4ExpModel

    def warmup(self) -> None:
        super().warmup()
        # Packs the layers' views after every module's post-load processing.
        if self.model.mono is None:
            self.model.mono = MonoDecode(self.model, self.vllm_config)
            self.model.mono.build()

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        mono = self.model.mono
        return {"decode steps": sorted(mono.engaged) if mono is not None else []}


class MonoQwen4ExpVL(Qwen4ExpForConditionalGeneration):
    language_model_cls = MonoQwen4Exp
