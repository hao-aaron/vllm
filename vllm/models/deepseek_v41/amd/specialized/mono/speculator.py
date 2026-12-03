# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the mono draft: its layers run draft steps on a
runner of their own (gfx950) or take the FFN launch (gfx942)."""

from typing import Any

from vllm.models.deepseek_v41.amd.dspark import (
    DSparkDeepseekV4ForCausalLM,
    DSparkDeepseekV4Model,
)
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .decode import flush, link_layers
from .model import MonoDeepseekV4DecoderLayer, mono_rows


class MonoDSparkDeepseekV4Model(DSparkDeepseekV4Model):
    decoder_layer_cls = MonoDeepseekV4DecoderLayer
    _linked = False

    def _finish_layers(self) -> None:
        flush()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        if not self._linked:
            link_layers(list(self.layers))
            self._linked = True
        return super().forward(*args, **kwargs)


class MonoDSparkDeepseekV4(DSparkDeepseekV4ForCausalLM):
    model_cls = MonoDSparkDeepseekV4Model


class MonoDSpark(DSparkSpeculator):
    draft_model_class = MonoDSparkDeepseekV4

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        return {"draft decode rows": mono_rows(self.model)}
