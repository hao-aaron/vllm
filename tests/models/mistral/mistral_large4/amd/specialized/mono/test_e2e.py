# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 mono against the general model (TP4, gfx950)."""

import pytest

from tests.specialized.e2e import check_scored_by_general


@pytest.mark.parametrize(
    "spec",
    [None, {"method": "dspark", "num_speculative_tokens": 3}],
    ids=["nospec", "dspark3"],
)
def test_scored_by_general(spec, monkeypatch):
    # Block-FP8 checkpoints: the kernels run the routed experts as a4w4 MXFP4.
    monkeypatch.setenv("VLLM_FP8_MOE_REQUANT", "mxfp4")
    monkeypatch.setenv("VLLM_FP8_MOE_REQUANT_ACT", "a4w4")
    check_scored_by_general(
        "MISTRAL_LARGE_4",
        "mono",
        dtype="bfloat16",
        **({"speculative_config": spec} if spec else {}),
    )
