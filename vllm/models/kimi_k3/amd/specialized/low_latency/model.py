# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Kimi-K3 language model on MI355X: the general class plus the
FlyDSL layer kernels, built in `warmup()` and planned per step."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.linear import KimiLinearForCausalLM
from vllm.sequence import IntermediateTensors

from .runtime import decode_config
from .runtime.decode import SpecializedDecode

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables

logger = init_logger(__name__)


class LowLatencyKimiK3(KimiLinearForCausalLM):
    _decode: SpecializedDecode | None = None

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._decode_config = decode_config(vllm_config)
        self._fast_widths: set[int] = set()

    def warmup(self) -> None:
        super().warmup()
        # Collective: checks the loaded weights on every rank and compiles.
        if self._decode is None:
            self._decode = SpecializedDecode(self.model, self._decode_config)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode widths": sorted(self._fast_widths)}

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
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        decode = self._decode
        step = None if decode is None else decode.plan(positions, intermediate_tensors)
        if step is not None:
            self._fast_widths.add(step.width)
        return self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, step, **kwargs
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # Raises on every rank once a rank gave up an in-kernel wait.
        if self._decode is not None:
            self._decode.after_step()
        return super().compute_logits(hidden_states)
