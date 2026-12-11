# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the low-latency drafter."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator


class LowLatencyDSpark(DSparkSpeculator):
    # MLA drafts (K3) and GQA drafts (K3.1), by draft architecture.
    draft_model_class = {
        "K3DSparkModel": "draft:SpecializedK3DSparkForCausalLM",
        "Qwen3DSparkModel": "draft:SpecializedQwen3DSparkForCausalLM",
    }

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        return {"draft linears": getattr(self.model, "_draft_gemms", 0)}
