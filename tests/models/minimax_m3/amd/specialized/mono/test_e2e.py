# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 mono against the general model (TP4, MI355X)."""

import os

import pytest

from tests.specialized.e2e import check_against_general


@pytest.mark.parametrize("draft", [False, True], ids=["nospec", "dspark7"])
def test_matches_general(draft):
    # Both arms get the settings the directory requires (its preset).
    spec = {}
    if draft:
        model = os.environ.get("MINIMAX_M3_DSPARK")
        if not model:
            pytest.skip("needs $MINIMAX_M3_DSPARK pointing at the DSpark draft")
        spec = {
            "speculative_config": {
                "method": "dspark",
                "model": model,
                "num_speculative_tokens": 7,
            }
        }
    check_against_general(
        "MINIMAX_M3_MXFP4",
        "mono",
        chat={"reasoning_effort": "low"},
        kv_cache_dtype="fp8",
        block_size=128,
        attention_config={"indexer_kv_dtype": "fp8"},
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        **spec,
    )
