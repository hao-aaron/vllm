# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency GLM-5.3-Flash language model: the general class plus a decode
executor built from the processed weights, run inside FULL decode graphs."""

from typing import Any

import torch

from vllm.models.glm5next.common.model import Glm5NextForCausalLM

from .runtime import decode_config
from .runtime.decode import SpecializedDecode


class LowLatencyGlm5Next(Glm5NextForCausalLM):
    _decode: SpecializedDecode | None = None

    def warmup(self) -> None:
        super().warmup()
        # Built here, so the directory can't list weight_reload. Collective; the
        # MTP speculator's warmup builds the draft's executor next.
        if self._decode is not None:
            return
        self._decode = SpecializedDecode(self.model, decode_config(self.vllm_config))
        self._decode.build_logits(self.logits_processor, self.lm_head)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode sizes": sorted(getattr(self._decode, "fast_sizes", ()))}

    def indexer_kpool_stage(self) -> Any:
        return None if self._decode is None else self._decode.kpool

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self._decode is not None:
            self._decode.prepare_kv()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        decode = self._decode
        if decode is not None and intermediate_tensors is None:
            step = decode.plan(positions, intermediate_tensors)
            if step is not None:
                return decode.run(step, input_ids, inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        decode = self._decode
        if decode is not None:
            logits = decode.compute_logits(
                self.logits_processor, self.lm_head, hidden_states
            )
            if logits is not None:
                return logits
        return super().compute_logits(hidden_states)
