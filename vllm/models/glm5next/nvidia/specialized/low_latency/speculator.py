# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MTP speculator with the low-latency draft, which shares the target's
indexer key pool."""

from typing import Any

import torch.nn as nn

from vllm.v1.worker.gpu.model_states.accessors import get_language_model
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

from .draft import LowLatencyGlm5NextMTP
from .model import LowLatencyGlm5Next
from .runtime import decode_config


class LowLatencyMTP(MTPSpeculator):
    draft_model_class = LowLatencyGlm5NextMTP

    def load_model(self, target_model: nn.Module) -> None:
        super().load_model(target_model)
        target = get_language_model(target_model)
        if isinstance(target, LowLatencyGlm5Next) and isinstance(
            self.model, LowLatencyGlm5NextMTP
        ):
            self.model.link_target(target)

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        decode = getattr(self.model.model, "_decode", None)
        return {"draft sizes": sorted(getattr(decode, "fast_sizes", ()))}

    def warmup(self) -> None:
        # Collective; after the target's warmup built the key pool it shares.
        if isinstance(self.model, LowLatencyGlm5NextMTP):
            self.model.build_executor(decode_config(self.vllm_config))
