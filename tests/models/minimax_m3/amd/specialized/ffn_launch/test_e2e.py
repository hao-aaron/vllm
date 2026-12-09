# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 ffn_launch against the general model (TP4, MI355X)."""

import os

import pytest

from tests.specialized.e2e import check_against_general


@pytest.mark.parametrize("draft", [False, True], ids=["nospec", "eagle3"])
def test_matches_general(draft):
    # Both arms get the settings the directory requires (its preset).
    spec = {}
    if draft:
        model = os.environ.get("MINIMAX_M3_EAGLE3")
        if not model:
            pytest.skip("needs $MINIMAX_M3_EAGLE3 pointing at the EAGLE3 draft")
        spec = {
            "speculative_config": {
                "method": "eagle3",
                "model": model,
                "num_speculative_tokens": 3,
            }
        }
    check_against_general(
        "MINIMAX_M3_MXFP4",
        "ffn_launch",
        chat={"reasoning_effort": "low"},
        kv_cache_dtype="fp8",
        block_size=128,
        moe_backend="aiter",
        attention_config={"indexer_kv_dtype": "fp8"},
        **spec,
    )
