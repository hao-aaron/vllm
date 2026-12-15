# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 low_latency against the general model (TP4 with DSpark, SM103)."""

from tests.specialized.e2e import check_scored_by_general


def test_scored_by_general():
    # The preset's flags, typed so the general run gets them too.
    check_scored_by_general(
        "DSV41_FLASH",
        "low_latency",
        tokenizer_mode="deepseek_v41",
        kv_cache_dtype="fp8",
        attention_config={
            "backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        },
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
            "enable_adaptive_verification": False,
        },
    )
