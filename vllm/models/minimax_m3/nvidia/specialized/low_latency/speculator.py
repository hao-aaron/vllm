# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the low-latency draft model."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .draft import LowLatencyMiniMaxM3DSpark


class LowLatencyDSpark(DSparkSpeculator):
    draft_model_class = LowLatencyMiniMaxM3DSpark

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        return {"fused sampler": bool(getattr(self.model, "_sampler_ran", False))}

    def warmup(self) -> None:
        # Collective; after the target's warmup.
        sampler = getattr(self.model, "sampler", None)
        if sampler is not None and self.num_speculative_steps:
            sampler.warm_up(int(self.num_speculative_steps))
