# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP speculator with the low-latency draft."""

from typing import Any

from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from .draft import LowLatencyGlm5NextMTP
from .runtime import decode_config


class LowLatencyMTP(MTPSpeculator):
    draft_model_class = LowLatencyGlm5NextMTP

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        decode = getattr(self.model.model, "_decode", None)
        return {"draft sizes": sorted(getattr(decode, "fast_sizes", ()))}

    def warmup(self) -> None:
        super().warmup()
        # Collective; after the target's warmup set up the key pool both share.
        if isinstance(self.model, LowLatencyGlm5NextMTP):
            spec = self.vllm_config.speculative_config
            assert spec is not None
            draft = spec.apply_draft_overrides(self.vllm_config)
            self.model.build_executor(decode_config(draft))
