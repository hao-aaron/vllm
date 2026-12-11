# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the low-latency draft model."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .draft import LowLatencyMiniMaxM3DSpark
from .drafter import FusedMarkovSampler


class LowLatencyDSpark(DSparkSpeculator):
    draft_model_class = LowLatencyMiniMaxM3DSpark

    def _sampler(self) -> FusedMarkovSampler | None:
        sampler = getattr(self.model, "sample_sequential", None)
        return sampler if isinstance(sampler, FusedMarkovSampler) else None

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        sampler = self._sampler()
        return {} if sampler is None else {"fused sampler": sampler.ran}

    def warmup(self) -> None:
        super().warmup()
        # Collective; after the target's warmup built its executor.
        sampler = self._sampler()
        if sampler is not None and self.num_speculative_steps:
            sampler.warm_up(int(self.num_speculative_steps))
