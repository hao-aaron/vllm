# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the low-latency draft model."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .draft import LowLatencyMuseSparkDSpark


class LowLatencyDSpark(DSparkSpeculator):
    draft_model_class = LowLatencyMuseSparkDSpark

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        model = self.model
        return {
            "fused draft": getattr(model.model, "specialized_draft", None) is not None,
            "fused sampler": getattr(model, "_markov_sampler", None) is not None,
        }
