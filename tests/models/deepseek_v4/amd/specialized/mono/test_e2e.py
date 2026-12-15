# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4-Pro mono against the general model (TP8, MI355X)."""

import pytest

from tests.specialized.e2e import check_scored_by_general
from vllm.platforms import current_platform


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm directory")
def test_scored_by_general(monkeypatch):
    for name in ("", "_MOE", "_LINEAR"):
        monkeypatch.setenv(f"VLLM_ROCM_USE_AITER{name}", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS", "0")
    check_scored_by_general(
        "DEEPSEEK_V4_PRO",
        "mono",
        tensor_parallel_size=8,
        moe_backend="aiter",
        kv_cache_dtype="fp8",
        block_size=256,
        tokenizer_mode="deepseek_v4",
    )
