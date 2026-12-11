# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency DeepSeek-V4.1 DSpark draft model, whose executor runs on the
target's."""

from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.nvidia.dspark import DSparkDeepseekV4ForCausalLM
from vllm.models.deepseek_v41.nvidia.ops.fused_markov import FusedMarkovSampler

from .logits.logits import SpecializedDecodeLogitsProcessor

if TYPE_CHECKING:
    from .runtime.decode import SpecializedDecode
    from .runtime.draft import DraftDecode

logger = init_logger(__name__)


class LowLatencyDSparkDeepseekV4(DSparkDeepseekV4ForCausalLM):
    specialized_decode: "DraftDecode | None" = None

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._fast_rows: set[int] = set()

    def _fused_markov_requested(self, extra: dict) -> bool:
        # The executor's sharded Markov chain wraps the fused loop.
        return True

    def build_specialized_decode(self, target: "SpecializedDecode") -> "DraftDecode":
        """Build this model's executor on `target`'s, compute logits with the
        low-batch LM head and, at small batches, sample on the vocabulary-sharded
        Markov chain. Collective: every TP rank calls it in the same order."""
        self.specialized_decode = target.for_draft(self.model)
        self.logits_processor = SpecializedDecodeLogitsProcessor(self.config.vocab_size)
        fused = getattr(self, "sample_sequential", None)
        if isinstance(fused, FusedMarkovSampler):
            from .sampling.sharded_markov import build_sharded_markov_sampling

            self.sample_sequential = build_sharded_markov_sampling(self, fused)
        return self.specialized_decode

    def _fast_path(self) -> dict[str, Any]:
        """What the draft's fast path covers, for `tests/specialized/e2e.py`."""
        return {"draft rows": sorted(self._fast_rows)}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        decode = self.specialized_decode
        step = None if decode is None else decode.plan(positions)
        if step is not None:
            rows = positions.shape[0]
            self._fast_rows.add(rows)
            logger.info_once(
                "DeepSeek-V4.1 specialized draft captures %d-row steps",
                rows,
                scope="process",
            )
        return self.model(input_ids, positions, inputs_embeds, decode_step=step)
