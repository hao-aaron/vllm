# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the low-latency drafter."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .drafter.model import SpecializedK3DSparkForCausalLM


class LowLatencyDSpark(DSparkSpeculator):
    draft_model_class = SpecializedK3DSparkForCausalLM

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        return {"draft linears": getattr(self.model, "_draft_gemms", 0)}
