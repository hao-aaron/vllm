# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 ffn_launch against the general model (TP4, MI355X)."""

from tests.specialized.e2e import Thresholds, check_scored_by_general

# The family's GB200 calibration (see its nvidia low_latency test_e2e.py), not
# yet recalibrated on MI355.
THRESHOLDS = Thresholds(
    kl_mean=0.063, kl_p99=0.8, dlp_mean=0.135, dlp_p99=1.5, gross_rate=0.005
)


def test_scored_by_general(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    check_scored_by_general(
        "MINIMAX_M3",
        "ffn_launch",
        thresholds=THRESHOLDS,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
