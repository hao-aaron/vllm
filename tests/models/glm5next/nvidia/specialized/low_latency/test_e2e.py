# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash low_latency against the general model (TP4, SM100/SM103)."""

import pytest

from tests.specialized.e2e import check_scored_by_general


@pytest.mark.parametrize(
    "spec",
    [None, {"method": "mtp", "num_speculative_tokens": 3}],
    ids=["nospec", "mtp3"],
)
def test_scored_by_general(spec):
    check_scored_by_general(
        "GLM_5_3_FLASH",
        "low_latency",
        limit_mm_per_prompt={"image": 0, "video": 0},
        **({"speculative_config": spec} if spec else {}),
    )
