# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark mono against the general model (TEP8, DSpark 7, MI355X)."""

import os

import pytest

from tests.specialized.e2e import check_against_general


def test_matches_general():
    draft = os.environ.get("MUSE_SPARK_DSPARK")
    if not draft:
        pytest.skip("needs $MUSE_SPARK_DSPARK pointing at the DSpark draft")
    check_against_general(
        "MUSE_SPARK_AMD",
        "mono",
        chat={},
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=16,
        speculative_config={
            "method": "dspark",
            "model": draft,
            "num_speculative_tokens": 7,
        },
    )
