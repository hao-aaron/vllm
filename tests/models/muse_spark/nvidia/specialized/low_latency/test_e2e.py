# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark low_latency against the general model (TP4, EP, DSpark 7, SM100
family)."""

import os

import pytest

from tests.specialized.e2e import check_scored_by_general


def test_scored_by_general():
    # Runs only with its DSpark draft; both arms get the settings it requires.
    draft = os.environ.get("MUSE_SPARK_DSPARK")
    if not draft:
        pytest.skip("needs $MUSE_SPARK_DSPARK pointing at the DSpark draft")
    check_scored_by_general(
        "MUSE_SPARK_OPEN",
        "low_latency",
        enable_expert_parallel=True,
        block_size=16,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
        speculative_config={
            "method": "dspark",
            "model": draft,
            "num_speculative_tokens": 7,
            "draft_sample_method": "probabilistic",
        },
    )
