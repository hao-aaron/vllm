# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency MiniMax-M3.1 language model: the general class plus a decode
executor built in warmup, run inside FULL decode graphs."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.models.minimax_m3.nvidia.model import (
    FUSED_MOE_FINALIZE_MAX_TOKENS,
    MiniMaxM3Model,
    MiniMaxM3SparseForCausalLM,
)
from vllm.sequence import IntermediateTensors

from .config import MAX_REQUESTS, MAX_ROWS, MAX_SPECULATIVE_TOKENS, decode_config
from .peer_logits import PeerPushedLogits, peer_logits, peer_logits_unsupported
from .runtime.decode import SpecializedDecode
from .runtime.warmup import warm_up

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


class _Backbone(MiniMaxM3Model):
    # Every executor step defers its MoE finalize to the next input boundary, so
    # the general layers do too, up to the executor's rows.
    fused_finalize_max_tokens = max(FUSED_MOE_FINALIZE_MAX_TOKENS, MAX_ROWS)


class LowLatencyMiniMaxM3(MiniMaxM3SparseForCausalLM):
    model_cls = _Backbone
    _decode: SpecializedDecode | None = None
    _peer_logits: PeerPushedLogits | None = None
    # Peer logits serve one call per step (the sampler's): the buffer is safe to
    # reuse only after the next forward's collectives (prompt logprobs fall back).
    _peer_logits_armed = False

    def warmup(self) -> None:
        super().warmup()
        # Collective, once, on every rank in the same order, before memory
        # profiling: the executor, then the peer logits. The DSpark speculator's
        # warmup builds the draft's next.
        if self._decode is not None:
            return
        self._decode = SpecializedDecode.for_target(
            self.model, decode_config(self.vllm_config), self.lm_head
        )
        warm_up(self._decode, self.vllm_config)
        reason = peer_logits_unsupported(self.lm_head, self.logits_processor)
        if reason:
            logger.info("Target logits stay gathered: %s.", reason)
            return
        self._peer_logits = peer_logits(
            self.lm_head,
            self.logits_processor,
            MAX_REQUESTS * (1 + MAX_SPECULATIVE_TOKENS),
            "target_logits",
        )
        logger.info("Target logits: through peer memory.")
        self._peer_logits.warm_up()

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode rows": sorted(getattr(self._decode, "fast_sizes", ()))}

    def prepare_inputs(
        self,
        input_batch: "InputBatch",
        req_states: "RequestState",
        scheduled_encoder_inputs: dict[str, list[int]] | None,
    ) -> dict[str, Any]:
        # Real steps only, and not when the sampler takes local logits instead.
        self._peer_logits_armed = (
            scheduled_encoder_inputs is not None
            and not self.vllm_config.parallel_config.enable_batch_sharded_sampling
        )
        return super().prepare_inputs(input_batch, req_states, scheduled_encoder_inputs)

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
        if step is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        # The executor runs the layers and the final norm (no pipeline parallelism).
        return step.run(inputs_embeds, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # The same on every TP rank: every rank samples every request.
        armed, self._peer_logits_armed = self._peer_logits_armed, False
        if self._peer_logits is not None and armed:
            logits = self._peer_logits(hidden_states)
            if logits is not None:
                return logits
        return super().compute_logits(hidden_states)
