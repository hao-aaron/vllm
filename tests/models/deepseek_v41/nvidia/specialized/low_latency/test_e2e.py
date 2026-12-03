# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash low_latency against the general model (TP4, GB300)."""

import pytest

from tests.specialized.e2e import check_against_general
from vllm.platforms import current_platform


@pytest.mark.skipif(
    not current_platform.is_device_capability(103), reason="runs on GB300 (SM103)"
)
def test_matches_general():
    # Pinned: the directory is not on by default. Both arms get the settings it
    # requires, so the comparison is on the same deployment.
    check_against_general(
        "DEEPSEEK_V4_1_FLASH",
        "low_latency",
        chat={},
        kv_cache_dtype="fp8",
        attention_backend="FLASHINFER_MLA_SPARSE_DSV41",
        attention_config={"indexer_kv_dtype": "mxfp4", "indexer_sparse_logits": True},
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 5,
            "draft_sample_method": "probabilistic",
        },
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
        tokenizer_mode="deepseek_v41",
        language_model_only=True,
    )
