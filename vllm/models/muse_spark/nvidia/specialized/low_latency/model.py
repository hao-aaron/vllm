# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Muse Spark model: the general class plus a decode executor
built in warmup, run inside FULL decode graphs."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.models.muse_spark.nvidia.multimodal import MuseSparkForConditionalGeneration
from vllm.sequence import IntermediateTensors

from .runtime import decode_config
from .runtime.decode import SpecializedDecode

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables


class LowLatencyMuseSpark(MuseSparkForConditionalGeneration):  # ty: ignore[unsupported-base]
    _decode: SpecializedDecode | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._decode_config = decode_config(vllm_config)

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
            self._decode = SpecializedDecode(self.model, self._decode_config)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        logged = getattr(self._decode, "logged", ())
        return {
            "decode graphs": sorted(
                m for m in logged if m.endswith("specialized decode")
            )
        }

    def initialize_kv_cache(
        self, kv_cache_config: "KVCacheConfig", block_tables: "BlockTables"
    ) -> None:
        # Every bound KV cache: the profiling cache, then the real one.
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self._decode is not None:
            self._decode.prepare_kv()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self._decode
        if decode is not None:
            step = decode.plan(positions, intermediate_tensors)
            if step is not None:
                return decode.run(step, input_ids, inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
