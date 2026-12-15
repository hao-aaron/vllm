# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 low_latency against the general model (SM100/SM103, with DSpark)."""

import os

from tests.specialized.e2e import check_scored_by_general


def test_scored_by_general():
    check_scored_by_general(
        "KIMI_K3_1_PRO",
        "low_latency",
        tensor_parallel_size=int(os.environ.get("KIMI_K3_1_PRO_TP", "8")),
        decode_context_parallel_size=int(os.environ.get("KIMI_K3_1_PRO_TP", "8")),
        mamba_ssm_cache_dtype="float32",
        limit_mm_per_prompt={"image": 0, "video": 0},
        speculative_config={
            "method": "dspark",
            "num_speculative_tokens": 4,
            "model": os.environ.get("KIMI_K3_1_PRO_DSPARK"),
        },
    )
