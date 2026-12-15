# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1-Flash mono against the general model (TP4, MI355X or MI300X /
MI325X), with and without its DSpark draft."""

import pytest

from tests.specialized.e2e import check_scored_by_general
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "spec",
    [None, {"method": "dspark", "num_speculative_tokens": 5}],
    ids=["nospec", "dspark5"],
)
@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm directory")
def test_scored_by_general(monkeypatch, spec):
    from vllm.platforms.rocm import on_gfx942

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    # gfx950 reads the MXFP4 indexer cache in 128-token blocks; gfx942 keeps
    # vLLM's FP8 indexer in 64-token blocks.
    indexer: dict = dict(block_size=64)
    if not on_gfx942():
        indexer = dict(
            attention_config={
                "indexer_kv_dtype": "mxfp4",
                "indexer_sparse_logits": True,
            },
            block_size=128,
        )
    check_scored_by_general(
        "DEEPSEEK_V4_1_FLASH",
        "mono",
        tensor_parallel_size=4,
        moe_backend="aiter",
        tokenizer_mode="deepseek_v41",
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY"},
        **indexer,
        **({"speculative_config": spec} if spec else {}),
    )
