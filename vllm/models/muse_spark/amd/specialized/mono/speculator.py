# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the mono draft."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .draft import MonoMuseSparkDSpark
from .drafter import attach_drafter


class MonoDSpark(DSparkSpeculator):
    draft_model_class = MonoMuseSparkDSpark

    def warmup(self) -> None:
        super().warmup()
        # Collective; allocates the draft launches' peer buffers.
        attach_drafter(self.model)

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        drafter = self.model.mono
        return {
            "fused draft": sorted(drafter._engaged) if drafter is not None else [],
            "fused sampler": hasattr(self.model, "sample_sequential"),
        }
