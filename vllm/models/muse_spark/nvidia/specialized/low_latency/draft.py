# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency Muse Spark DSpark draft: a column-parallel fc, a
vocab-parallel Markov head, the fused draft forward and the fused Markov loop."""

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    ReplicatedLinear,
    UnquantizedLinearMethod,
)
from vllm.models.muse_spark.nvidia.dspark import (
    MuseSparkDSparkForCausalLM,
    MuseSparkDSparkModel,
)
from vllm.models.muse_spark.nvidia.fused.runtime.draft import (
    DraftDecode,
    build_draft_decode,
)
from vllm.models.muse_spark.nvidia.fused.runtime.markov import (
    MarkovSampler,
    VocabParallelMarkovHead,
    build_markov_sampler,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

logger = init_logger(__name__)


def _draft_logits_values(speculator: "DSparkSpeculator") -> torch.Tensor | None:
    """The speculator's draft logits cache, [max_num_reqs, steps, vocab], or
    None. Replicated: the speculator shards it only for a draft without the
    `sample_sequential` hook."""
    cache = speculator.draft_logits
    if cache is None:
        return None
    assert cache.row_mapping is None
    return cache.values


class LowLatencyMuseSparkDSparkModel(MuseSparkDSparkModel):
    """The draft backbone whose forward and context K/V run the fused draft
    decode (built at load) where it covers a step."""

    markov_head_cls = VocabParallelMarkovHead
    specialized_draft: DraftDecode | None = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        # Token counts the fused draft ran: what the fast path covers.
        self.fast_rows: set[int] = set()

    def _make_fc(
        self, vllm_config: VllmConfig, input_size: int, prefix: str
    ) -> ReplicatedLinear | ColumnParallelLinear:
        hidden_size = self.config.hidden_size
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size == 1 or hidden_size % tp_size != 0:
            logger.warning_once(
                "The column-parallel DSpark draft fc needs a tensor parallel size "
                "above 1 that divides the draft hidden size %d (got %d); using the "
                "replicated DSpark draft fc.",
                hidden_size,
                tp_size,
            )
            return super()._make_fc(vllm_config, input_size, prefix)
        fc = ColumnParallelLinear(
            input_size=input_size,
            output_size=hidden_size,
            bias=False,
            gather_output=False,
            params_dtype=vllm_config.model_config.dtype,
            quant_config=self.quant_config,
            prefix=prefix,
            return_bias=False,
        )
        if not isinstance(fc.quant_method, UnquantizedLinearMethod):
            logger.warning_once(
                "The column-parallel DSpark draft fc supports only an unquantized "
                "draft fc (got %s); using the replicated DSpark draft fc.",
                type(fc.quant_method).__name__,
            )
            return super()._make_fc(vllm_config, input_size, prefix)
        logger.info_once("Using the column-parallel DSpark draft fc.", scope="process")
        return fc

    def _fuse_context_kv(self) -> None:
        # The fused draft decode plans its own context K/V chain at load.
        pass

    def context_kv_modules(self) -> list[nn.Module]:
        if self.specialized_draft is not None:
            return [self]  # its fused context K/V chain may read any weight
        return super().context_kv_modules()

    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor | list[torch.Tensor | None] | None = None,
    ) -> None:
        if self.specialized_draft is not None and (
            self.specialized_draft.store_context_kv(
                context_states, context_positions, context_slot_mapping
            )
        ):
            return
        super().precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.specialized_draft is None:
            return super().forward(input_ids, positions, input_embeds)
        hidden_states = (
            self.embed_input_ids(input_ids) if input_embeds is None else input_embeds
        )
        if positions.shape[0] not in self.fast_rows:
            self.fast_rows.add(positions.shape[0])
            logger.info(
                "Muse Spark low-latency draft runs %d-token steps",
                positions.shape[0],
            )
        return self.specialized_draft.run(positions, hidden_states)


class LowLatencyMuseSparkDSpark(MuseSparkDSparkForCausalLM):
    model_cls = LowLatencyMuseSparkDSparkModel
    _markov_sampler: MarkovSampler | None = None

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if getattr(self.config, "dspark_draft_topk", None) is not None:
            # The speculator's top-k loop never calls sample_sequential.
            raise ValueError(
                "The Muse Spark low-latency decode runs the fused DSpark Markov "
                "loop, which does not run here: dspark_draft_topk is set"
            )

    def sample_markov_chain(self, *args, **kwargs) -> torch.Tensor | None:
        # sample_sequential samples every step.
        return None

    def sample_sequential(
        self,
        speculator: "DSparkSpeculator",
        num_reqs: int,
        head_hidden: torch.Tensor,
    ) -> bool:
        """The fused Markov loop samples the drafts; the speculator asks this
        first, and its presence keeps the draft logits replicated."""
        if self._markov_sampler is None:
            # Built on the first call (the memory-profiling run), from the
            # speculator's sampling state.
            self._markov_sampler = self._build_markov_sampler(speculator)
        draft_logits = _draft_logits_values(speculator)
        assert draft_logits is not None
        self._markov_sampler.sample(
            num_reqs,
            head_hidden,
            sample_indices=speculator.sample_indices,
            sample_idx_mapping=speculator.sample_idx_mapping,
            sample_pos=speculator.sample_pos,
            input_ids=speculator.input_buffers.input_ids,
            anchor_idx=speculator._anchor_idx,
            seeds=speculator.seeds,
            temperature=speculator.temperature,
            draft_tokens=speculator.draft_tokens,
            draft_logits=draft_logits,
        )
        return True

    def _build_markov_sampler(self, speculator: "DSparkSpeculator") -> MarkovSampler:
        if speculator.use_confidence_head or speculator.use_acceptance_estimator:
            raise ValueError(
                "The Muse Spark low-latency decode's fused DSpark Markov loop "
                "computes neither the confidence head's outputs nor the "
                "acceptance estimates: it does not run with adaptive verification."
            )
        return build_markov_sampler(
            self,
            draft_logits=_draft_logits_values(speculator),
            draft_topk=speculator._draft_topk,
            watermarked=speculator.draft_watermarker is not None,
            use_fp64_gumbel=speculator.use_fp64_gumbel,
            sample_from_anchor=speculator.sample_from_anchor,
            max_num_reqs=speculator.max_num_reqs,
            num_steps=speculator.num_speculative_steps,
        )

    def process_weights_after_loading(self) -> None:
        if self.model.specialized_draft is not None or self._markov_sampler is not None:
            # The captured draft steps read buffers built from the weights.
            raise RuntimeError(
                "The Muse Spark low-latency decode does not support reloading "
                "the DSpark draft's weights"
            )
        super().process_weights_after_loading()

    def _fuse_draft_layers(self) -> None:
        self.model.specialized_draft = build_draft_decode(
            self.model, self.model._compilation_mode
        )
