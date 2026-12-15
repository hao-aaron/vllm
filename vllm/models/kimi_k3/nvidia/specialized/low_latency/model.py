# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Kimi K3 language model: the general class plus a CuTe decode
executor built in warmup, run inside FULL decode graphs."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM
from vllm.sequence import IntermediateTensors

from .recoverssm.state import DeferredRecoverSSMState
from .runtime import decode_config
from .runtime.decode import SpecializedDecode

if TYPE_CHECKING:
    from vllm.config import CUDAGraphMode
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.utils import AttentionGroup

logger = init_logger(__name__)


class LowLatencyKimiK3(KimiLinearForCausalLM):
    _decode: SpecializedDecode | None = None
    # The deferred RecoverSSM's pending counts.
    _deferred: DeferredRecoverSSMState | None = None

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._fast_sizes: set[int] = set()

    def warmup(self) -> None:
        super().warmup()
        # Collective; after the weights are loaded and the aux layers set.
        if self._decode is not None:
            return
        self._decode = SpecializedDecode(self.model, decode_config(self.vllm_config))
        if self.vllm_config.cache_config.use_kda_recoverssm:
            self._deferred = DeferredRecoverSSMState(self.max_num_reqs, self.device)
        self._decode.bind(self)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode sizes": sorted(self._fast_sizes)}

    def process_weights_after_loading(self) -> None:
        # The executor packs the DSA projections its own way, and refreshes the
        # copies it derived from the weights after a reload.
        if self._decode is not None:
            self._decode.process_weights_after_loading()

    def initialize_kv_cache(
        self, kv_cache_config: "KVCacheConfig", block_tables: "BlockTables"
    ) -> None:
        # Every bound KV cache: the profiling cache, then the real one.
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self._decode is not None:
            self._decode.prepare_kv()

    def add_request(self, req_index: int, new_req_data: "NewRequestData") -> None:
        super().add_request(req_index, new_req_data)
        if self._deferred is not None:
            self._deferred.add_request(req_index)

    def prepare_attn(
        self,
        input_batch: "InputBatch",
        cudagraph_mode: "CUDAGraphMode",
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: "list[list[AttentionGroup]]",
        kv_cache_config: "KVCacheConfig",
        for_capture: bool = False,
        ubatch_idx: int = 0,
    ) -> dict[str, Any]:
        # The deferring KDA builders take the step's request slots before the build.
        if self._deferred is not None:
            slots = None if for_capture else input_batch.idx_mapping
            self._deferred.bind(attn_groups, slots)
        return super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture,
            ubatch_idx,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._decode is not None:
            return self._decode.embed_input_ids(input_ids)
        return super().embed_input_ids(input_ids)

    def forward(  # type: ignore[override]
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        decode = self._decode
        if decode is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        step = decode.plan(positions, intermediate_tensors)
        if step is not None:
            self._fast_sizes.add(positions.shape[0])
            logger.info_once(
                "Kimi K3 specialized decode captures %d-token steps",
                positions.shape[0],
                scope="process",
            )
            return decode.run(step, input_ids, inputs_embeds)
        # Once built, every step returns normalized hidden states: the executor's
        # last AttnRes applies the final norm, so fallback steps apply it here.
        return decode.normalize(
            super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self._decode is None:
            return super().compute_logits(hidden_states)
        return self.logits_processor(self.lm_head, hidden_states)
