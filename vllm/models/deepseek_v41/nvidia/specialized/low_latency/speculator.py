# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the low-latency draft, whose executor the target
builds next to its own."""

from typing import Any

import torch.nn as nn

from vllm.v1.worker.gpu.model_states.accessors import get_language_model
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .draft import LowLatencyDSparkDeepseekV4
from .model import LowLatencyDeepseekV41LLM


class LowLatencyDSpark(DSparkSpeculator):
    draft_model_class = LowLatencyDSparkDeepseekV4

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        target = get_language_model(target_model)
        if isinstance(target, LowLatencyDeepseekV41LLM) and isinstance(
            self.model, LowLatencyDSparkDeepseekV4
        ):
            # The target's warmup builds the draft's executor next to its own.
            target.link_draft(self.model)

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        fast_path = getattr(self.model, "_fast_path", None)
        return {} if fast_path is None else fast_path()
