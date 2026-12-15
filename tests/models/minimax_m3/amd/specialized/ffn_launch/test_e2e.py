# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 ffn_launch against the general model (TP4, MI355X)."""

from tests.specialized.e2e import check_scored_by_general


def test_scored_by_general(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    check_scored_by_general(
        "MINIMAX_M3", "ffn_launch", limit_mm_per_prompt={"image": 0, "video": 0}
    )
