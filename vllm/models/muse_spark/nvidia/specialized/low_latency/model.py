# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Muse Spark model: the general class plus a decode executor
built after the weights load, run inside FULL decode graphs."""

from typing import Any

import torch

from vllm.models.muse_spark.nvidia.multimodal import MuseSparkForConditionalGeneration

from .runtime import decode_config
from .runtime.decode import SpecializedDecode


class LowLatencyMuseSpark(MuseSparkForConditionalGeneration):
    _decode: SpecializedDecode | None = None

    def process_weights_after_loading(self) -> None:
        if self._decode is not None:
            # The captured decode steps read buffers built from the weights.
            raise RuntimeError(
                "The Muse Spark low-latency decode does not support reloading "
                "the model's weights"
            )
        super().process_weights_after_loading()

    def warmup(self) -> None:
        super().warmup()
        # Collective; after the speculator set the aux layers the executor reads.
        if self._decode is None:
            self._decode = SpecializedDecode(
                self.model, decode_config(self.vllm_config)
            )

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        logged = getattr(self._decode, "logged", ())
        ran = [m for m in logged if m.endswith(": specialized decode")]
        return {"decode graphs": sorted(ran)}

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
        if decode is not None:
            step = decode.plan(positions, intermediate_tensors)
            if step is not None:
                return decode.run(step, input_ids, inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
