# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Kimi K3 language model: the general class plus a CuTe decode
executor built after loading, run inside FULL decode graphs."""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM

from .recoverssm.state import DeferredRecoverSSMState
from .runtime import decode_config
from .runtime.decode import SpecializedDecode

logger = init_logger(__name__)


class LowLatencyKimiK3(KimiLinearForCausalLM):
    # The executor packs the DSA projections its own way.
    packs_dsa_projections = False
    _decode: SpecializedDecode | None = None
    _deferred: DeferredRecoverSSMState | None = None

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._decode_config = decode_config(vllm_config)
        self._cache_config = vllm_config.cache_config
        self._fast_sizes: set[int] = set()

    def warmup(self) -> None:
        super().warmup()
        # Collective; after the draft loaded and the aux layers were set.
        if self._decode is not None:
            return
        self._decode = SpecializedDecode(self.model, self._decode_config)
        self._decode.bind(self)
        if self._cache_config.use_kda_recoverssm:
            self._deferred = DeferredRecoverSSMState(self.max_num_reqs, self.device)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode sizes": sorted(self._fast_sizes)}

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        # After a reload: refresh the executor's copies derived from the weights.
        if self._decode is not None:
            self._decode.process_weights_after_loading()

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        if self._decode is not None:
            self._decode.prepare_kv()

    def add_request(self, req_index: int, new_req_data) -> None:
        super().add_request(req_index, new_req_data)
        if self._deferred is not None:
            self._deferred.add_request(req_index)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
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
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self._decode is not None:
            return self._decode.embed_input_ids(input_ids)
        return super().embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        decode = self._decode
        if decode is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        step = decode.plan(positions, intermediate_tensors)
        if step is not None:
            self._fast_sizes.add(positions.shape[0])
            logger.info_once(
                "Kimi-K3 low-latency decode captures %d-row steps",
                positions.shape[0],
                scope="process",
            )
            return decode.run(step, input_ids, inputs_embeds)
        # Once built, forward returns normalized hidden states on every step: the
        # executor's last AttnRes applies the final norm, so fallbacks apply it here.
        return decode.normalize(
            super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if self._decode is None:
            return super().compute_logits(hidden_states)
        return self.logits_processor(self.lm_head, hidden_states)
