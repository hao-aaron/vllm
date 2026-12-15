# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B mono against the general model (TP1, MI355X)."""

import pytest

from tests.specialized.e2e import check_scored_by_general


@pytest.mark.parametrize(
    "spec",
    [None, {"method": "mtp", "num_speculative_tokens": 3}],
    ids=["nospec", "mtp3"],
)
def test_scored_by_general(spec, monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    check_scored_by_general(
        "QWEN4_35B_A3B",
        "mono",
        tensor_parallel_size=1,
        limit_mm_per_prompt={"image": 0, "video": 0},
        **({"speculative_config": spec} if spec else {}),
    )
