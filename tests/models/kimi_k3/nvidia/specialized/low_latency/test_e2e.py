# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3.1 low_latency against the general model (TP4, SM100/SM103). At TP4 the
directory serves only the hybrid layout: K3.1's DSA layers, expert parallel MegaMoE."""

from tests.specialized.e2e import check_against_general


def test_matches_general():
    # Pinned: the directory is not on by default. Both arms get the settings it
    # requires, so the comparison is on the same deployment.
    check_against_general(
        "KIMI_K3_1",
        "low_latency",
        enable_expert_parallel=True,
        moe_backend="deep_gemm_mega_moe",
        kv_cache_dtype="fp8",
        language_model_only=True,
        trust_remote_code=True,
    )
