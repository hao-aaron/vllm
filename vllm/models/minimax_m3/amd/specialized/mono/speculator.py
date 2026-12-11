# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator with the mono draft model."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

from .draft import MonoMiniMaxM3DSpark


class MonoDSpark(DSparkSpeculator):
    draft_model_class = MonoMiniMaxM3DSpark

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        drafter = getattr(self.model.model, "_mono_drafter", None)
        if drafter is None:
            return {}
        return {"drafter steps": self.model.model._mono_steps}
