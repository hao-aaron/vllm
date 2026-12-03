# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency MiniMax-M3.1 language model: the general class plus a decode
executor built from the processed weights, run inside FULL decode graphs."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.models.minimax_m3.nvidia.model import MiniMaxM3SparseForCausalLM

from .config import MAX_REQUESTS, MAX_SPECULATIVE_TOKENS, decode_config
from .peer_logits import peer_logits, peer_logits_unsupported
from .runtime.decode import SpecializedDecode
from .runtime.warmup import warm_up

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


class LowLatencyMiniMaxM3(MiniMaxM3SparseForCausalLM):
    _decode: SpecializedDecode | None = None
    _peer_logits = None

    def process_weights_after_loading(self) -> None:
        super().process_weights_after_loading()
        # Built once: no deployment with weight reload routes here. Collective, on
        # every rank in the same order: the executor, then the peer logits.
        if self._decode is not None:
            return
        cfg = decode_config(get_current_vllm_config())
        self._decode = SpecializedDecode.for_target(self.model, cfg, self.lm_head)
        reason = peer_logits_unsupported(self.lm_head, self.logits_processor)
        if reason:
            logger.info("Target logits stay gathered: %s.", reason)
        else:
            self._peer_logits = peer_logits(
                self.lm_head,
                self.logits_processor,
                MAX_REQUESTS * (1 + MAX_SPECULATIVE_TOKENS),
                "target_logits",
            )

    def warmup(self) -> None:
        super().warmup()
        # Collective: the executor's kernels, then the peer logits.
        if self._decode is not None:
            warm_up(self._decode, get_current_vllm_config())
        if self._peer_logits is not None:
            self._peer_logits.warm_up()

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode rows": sorted(getattr(self._decode, "fast_sizes", ()))}

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors=None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ):
        decode = self._decode
        step = None if decode is None else decode.plan(positions, intermediate_tensors)
        if decode is None or step is None:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
            )
        if inputs_embeds is None:
            inputs_embeds = self.model.embed_input_ids(input_ids)
        # The executor runs the layers and the final norm (no pipeline parallelism).
        return decode.run(step, inputs_embeds, positions)

    # Peer logits serve one call per step (the sampler's): the buffer is safe to
    # reuse only after the next forward's collectives (prompt logprobs fall back).
    _peer_logits_armed = False

    def prepare_inputs(
        self,
        input_batch: "InputBatch",
        req_states: "RequestState",
        scheduled_encoder_inputs: dict[str, list[int]] | None,
    ) -> dict[str, Any]:
        self._peer_logits_armed = True
        return super().prepare_inputs(input_batch, req_states, scheduled_encoder_inputs)

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        self._peer_logits_armed = True
        return super().prepare_dummy_inputs(num_reqs, num_tokens)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # The same on every TP rank; falls back for rows the peer logits don't
        # cover.
        armed, self._peer_logits_armed = self._peer_logits_armed, False
        if self._peer_logits is not None and armed:
            logits = self._peer_logits(hidden_states)
            if logits is not None:
                logger.info_once(
                    "MiniMax-M3.1 low-latency peer logits run %d-row steps",
                    logits.shape[0],
                    scope="process",
                )
                return logits
        return super().compute_logits(hidden_states)
