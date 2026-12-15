# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency decode against the general model on Kimi-K3 at TP8 / DCP8 on
MI355X, with the fast path engaged on every rank."""

import os

import pytest

from tests.specialized.e2e import check_scored_by_general


@pytest.mark.parametrize("spec", ["nospec", "dspark7"])
def test_scored_by_general(spec, monkeypatch):
    for name in ("", "_MOE", "_MLA", "_FP4BMM"):
        monkeypatch.setenv(f"VLLM_ROCM_USE_AITER{name}", "1")
    kwargs = {}
    if spec == "dspark7":
        draft = os.environ.get("VLLM_TEST_KIMI_K3_DSPARK")
        if not draft:
            pytest.skip("needs $VLLM_TEST_KIMI_K3_DSPARK pointing at the draft")
        kwargs["speculative_config"] = {
            "method": "dspark",
            "model": draft,
            "num_speculative_tokens": 7,
            "attention_backend": "ROCM_AITER_MLA",
        }
    check_scored_by_general(
        "VLLM_TEST_KIMI_K3",
        "low_latency",
        tensor_parallel_size=8,
        decode_context_parallel_size=8,
        dcp_comm_backend="a2a",
        kv_cache_dtype="fp8",
        max_num_seqs=1,
        language_model_only=True,
        trust_remote_code=True,
        compilation_config={"cudagraph_mode": "FULL_AND_PIECEWISE"},
        **kwargs,
    )
