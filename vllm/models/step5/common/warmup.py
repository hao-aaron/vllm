# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5's scored-prefill warmup.

Startup dummy runs are short, so every row selects its whole history and the
indexer scoring path would otherwise JIT on the first prefill longer than top-k
regions; under DP every rank stalls on that rank.
"""

from collections.abc import Callable

from vllm.config import VllmConfig
from vllm.logger import init_logger

logger = init_logger(__name__)


def run_scored_prefill_warmup(
    run: Callable[..., bool], vllm_config: VllmConfig, topk: int
) -> bool:
    """Run one mixed step whose prefill row scores more than `topk` regions."""
    # One region past "select every region" (top-k x 8 tokens), plus the decode
    # token of the mixed step; the 16-token margin covers one correction slot
    # for each of its two requests.
    num_tokens = topk * 8 + 17
    scheduler = vllm_config.scheduler_config
    if (
        num_tokens > scheduler.max_num_batched_tokens
        or num_tokens > vllm_config.model_config.max_model_len
    ):
        logger.warning(
            "Skipping Step5 scored-prefill warmup: needs %d tokens per step.",
            num_tokens,
        )
        return False
    logger.info("Warming up Step5 scored prefill with %d tokens.", num_tokens)
    return run(num_tokens, 2 if scheduler.max_num_seqs >= 2 else 1)
