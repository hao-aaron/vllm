# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark mono against the general model (TP8 + EP, DSpark, MI355X)."""

import os

from tests.specialized.e2e import check_scored_by_general

DSPARK = {
    "method": "dspark",
    "model": os.environ.get("MUSE_SPARK_DSPARK", "Inferact/Muse-Spark-Open-DSpark"),
    "num_speculative_tokens": 7,
    "draft_sample_method": "probabilistic",
    "rejection_sample_method": "block",
    "enable_adaptive_verification": False,
    "attention_backend": "ROCM_AITER_FA",
}


def test_scored_by_general(monkeypatch):
    # The kernels read bf16 KV pages in the LBHNC layout.
    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBHNC")
    monkeypatch.setenv("AITER_UNIFIED_ATTN_SHORT_QUERY_3D", "1")
    check_scored_by_general(
        "MUSE_SPARK",
        "mono",
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        block_size=16,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        speculative_config=DSPARK,
    )
