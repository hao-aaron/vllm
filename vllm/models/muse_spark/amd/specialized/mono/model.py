# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Muse Spark mono models: the general ROCm models whose eligible verify
steps run decoder layers 1-60 as FlyDSL launches, built in warmup()."""

from typing import Any

import torch

from vllm.models.model import Model
from vllm.models.muse_spark.amd.model import MuseSparkForCausalLM, MuseSparkModel
from vllm.models.muse_spark.amd.multimodal import MuseSparkForConditionalGeneration

from .attach import build_mono
from .decoder import MuseSparkMono


class MonoMuseSparkModel(MuseSparkModel):
    mono: MuseSparkMono | None = None

    def _fused_layers(self, positions, x, aux_hidden_states):
        if self.mono is None:
            return None
        return self.mono.try_forward(self, positions, x, aux_hidden_states)


class _Mono(Model):
    """The mono text stack over either Muse Spark class."""

    model_cls = MonoMuseSparkModel

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        mono = self.model.mono
        if mono is not None:  # a reload replaced the parameters it views
            mono.refresh_weights(self.model)

    def warmup(self) -> None:
        super().warmup()
        # Collective; needs the experts' post-load layout and the materialized
        # residual coefficients and folded router weights.
        if self.model.mono is None:
            self.model.mono = build_mono(self.model, self.vllm_config)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self.model.mono is not None:
            self.model.mono.poll_health()
        return super().compute_logits(hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.model.mono is not None:
            self.model.mono.poll_health()
        return super().compute_logits_local(hidden_states)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        mono = self.model.mono
        return {"verify steps": sorted(mono._engaged) if mono is not None else []}


class MonoMuseSpark(_Mono, MuseSparkForCausalLM):
    pass


class MonoMuseSparkOmni(_Mono, MuseSparkForConditionalGeneration):  # ty: ignore[unsupported-base]
    pass
