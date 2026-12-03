# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 low_latency against the general model on MI355X (TP8, DCP8)."""

from tests.specialized.e2e import check_against_general


def test_matches_general():
    # Pinned: the directory is not on by default. Both arms get the settings it
    # requires, so the comparison is on the same deployment.
    check_against_general(
        "KIMI_K3",
        "low_latency",
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        dcp_comm_backend="a2a",
        kv_cache_dtype="fp8",
        language_model_only=True,
        trust_remote_code=True,
    )
