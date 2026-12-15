# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Ergo model: the general class plus a decode executor built in
warmup, run inside FULL decode graphs of one request verifying all its tokens."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.models.ergo.nvidia.model import ErgoForCausalLM
from vllm.sequence import IntermediateTensors

from . import DecodeConfig
from .decode import SpecializedDecode

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables


class LowLatencyErgo(ErgoForCausalLM):
    _decode: SpecializedDecode | None = None

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        spec = vllm_config.speculative_config
        self._decode_config = DecodeConfig(
            tp=vllm_config.parallel_config.tensor_parallel_size,
            q=1 + (spec.num_speculative_tokens if spec is not None else 0),
        )

    def warmup(self) -> None:
        super().warmup()
        # Collective; after the weights are loaded.
        if self._decode is None:
            self._decode = SpecializedDecode(self.model, self._decode_config)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        decode = self._decode
        return {"decode sizes": [] if decode is None else sorted(decode.ran)}

    def initialize_kv_cache(
        self, kv_cache_config: "KVCacheConfig", block_tables: "BlockTables"
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self._decode is not None:
            self._decode.prepare_kv()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self._decode
        if decode is not None and decode.plan(positions):
            return decode.run(positions, input_ids, inputs_embeds)
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )
