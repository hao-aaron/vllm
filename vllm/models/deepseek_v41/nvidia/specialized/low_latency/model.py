# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency DeepSeek-V4.1 model: the general classes plus decode
executors built once the weights are loaded, run inside FULL decode graphs."""

import weakref
from typing import Any

import torch

from vllm.models.deepseek_v41.nvidia.model import DeepseekV41LLMForCausalLM
from vllm.models.deepseek_v41.nvidia.vl_model import DeepseekV41ForCausalLM
from vllm.sequence import IntermediateTensors

from .config import decode_config
from .draft import LowLatencyDSparkDeepseekV4
from .logits.logits import SpecializedDecodeLogitsProcessor
from .runtime.decode import SpecializedDecode
from .runtime.draft import check_low_batch_graph
from .runtime.warmup import warm_up


class LowLatencyDeepseekV41LLM(DeepseekV41LLMForCausalLM):
    specialized_decode: SpecializedDecode | None = None
    _draft: weakref.ref | None = None  # not a submodule

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        # The executors' steps replay recorded metadata builds, as on SM80/SM90.
        self.records_decode_metadata = True
        self._fast_rows: set[int] = set()

    def link_draft(self, draft: LowLatencyDSparkDeepseekV4) -> None:
        """The DSpark draft whose executor runs on this model's."""
        self._draft = weakref.ref(draft)

    def warmup(self) -> None:
        # Collective, in the same order on every TP rank: the target's executor,
        # then the draft's on it, then tuning and compiling both.
        if self.specialized_decode is not None:
            return
        super().warmup()
        vllm_config = self.model.vllm_config
        decode = SpecializedDecode.for_target(
            self.model, decode_config(vllm_config), self.lm_head
        )
        self.specialized_decode = decode
        self.logits_processor = SpecializedDecodeLogitsProcessor(
            self.config.vocab_size, decode.all_gather
        )
        draft = None if self._draft is None else self._draft()
        drafts = [] if draft is None else [draft.build_specialized_decode(decode)]
        if drafts:
            check_low_batch_graph(vllm_config)
        warm_up(decode, vllm_config, drafts)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode rows": sorted(self._fast_rows)}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        decode = self.specialized_decode
        step = None if decode is None else decode.plan(positions, intermediate_tensors)
        if step is not None:
            self._fast_rows.add(positions.shape[0])
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            lookback_token_ids=lookback_token_ids,
            decode_step=step,
        )


class LowLatencyDeepseekV41(DeepseekV41ForCausalLM):
    """The general VL wrapper around the low-latency text model."""

    language_model_cls = LowLatencyDeepseekV41LLM
