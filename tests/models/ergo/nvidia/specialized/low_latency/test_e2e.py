# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo low_latency against the general model (TP8 / EP8, SM100/SM103)."""

import os

import pytest

from tests.specialized.e2e import check_scored_by_general


@pytest.mark.parametrize("dspark", [False, True], ids=["nospec", "dspark8"])
def test_scored_by_general(dspark):
    draft = os.environ.get("ERGO_DSPARK")
    if dspark and not draft:
        pytest.skip("needs $ERGO_DSPARK pointing at the DSpark draft")
    spec = {"method": "dspark", "model": draft, "num_speculative_tokens": 8}
    # Both arms get the preset's flags.
    check_scored_by_general(
        "ERGO",
        "low_latency",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        **({"speculative_config": spec} if dspark else {}),
    )
