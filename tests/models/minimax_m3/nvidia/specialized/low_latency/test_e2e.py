# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 low_latency against the general model (TP4, SM100/SM103)."""

import pytest

from tests.specialized.e2e import Thresholds, check_scored_by_general

# The general model against itself (GB200, max_num_batched_tokens 4096 vs the
# default) gave KL 0.041 / 0.54 (mean / p99), logprob difference 0.090 / 1.01
# and 0.33% gross positions (MXFP8 weights, FP8 caches); these are 1.5x that.
THRESHOLDS = Thresholds(
    kl_mean=0.063, kl_p99=0.8, dlp_mean=0.135, dlp_p99=1.5, gross_rate=0.005
)

# The fused DSpark sampler engages only under probabilistic drafting.
DSPARK3 = {
    "method": "dspark",
    "num_speculative_tokens": 3,
    "draft_sample_method": "probabilistic",
}


@pytest.mark.parametrize("spec", [None, DSPARK3], ids=["nospec", "dspark3"])
def test_scored_by_general(spec):
    # Both arms get the directory's preset, so they run the same deployment.
    check_scored_by_general(
        "MINIMAX_M3_1_FLASH",
        "low_latency",
        thresholds=THRESHOLDS,
        chat={"reasoning_effort": "low"},
        kv_cache_dtype="fp8",
        block_size=128,
        attention_config={"indexer_kv_dtype": "fp8"},
        **({"speculative_config": spec} if spec else {}),
    )
