# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP speculator with the mono draft."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from .draft import MonoQwen4ExpMTP


class MonoMTP(MTPSpeculator):
    draft_model_class = MonoQwen4ExpMTP

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        mono = getattr(self.model, "mono", None)
        return {"draft steps": sorted(mono.engaged) if mono else []}
