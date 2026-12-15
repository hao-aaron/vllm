# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1-Flash mono against the general model (TP4, MI355X), and the
whole-layer decode surviving an external prefix restore."""

import os
import tempfile

import pytest

from tests.specialized.e2e import Thresholds, check_scored_by_general

# The family's GB200 calibration (see its nvidia low_latency test_e2e.py), not
# yet recalibrated on MI355.
THRESHOLDS = Thresholds(
    kl_mean=0.063, kl_p99=0.8, dlp_mean=0.135, dlp_p99=1.5, gross_rate=0.005
)

ENV = {
    "VLLM_ROCM_USE_AITER": "1",
    "VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT": "1",
    "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS": "0",
}
# The engine settings the mono decode needs beyond its preset.
ENGINE = dict(
    quantization_config={"moe": "mxfp4"},
    attention_backend="ROCM_AITER_FA",
    disable_hybrid_kv_cache_manager=True,
    language_model_only=True,
)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for name, value in ENV.items():
        monkeypatch.setenv(name, value)


@pytest.mark.parametrize("spec", [False, True], ids=["nospec", "dspark7"])
def test_scored_by_general(spec):
    extra = {}
    if spec:
        draft = os.environ.get("MINIMAX_M3_1_FLASH_DSPARK")
        if not draft:
            pytest.skip("needs $MINIMAX_M3_1_FLASH_DSPARK pointing at the draft")
        extra["speculative_config"] = {
            "method": "dspark",
            "model": draft,
            "num_speculative_tokens": 7,
        }
    check_scored_by_general(
        "MINIMAX_M3_1_FLASH", "mono", thresholds=THRESHOLDS, **ENGINE, **extra
    )


def _gfx950_x4() -> bool:
    import torch

    from vllm.platforms import current_platform

    if not current_platform.is_rocm() or torch.accelerator.device_count() < 4:
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


def _whole_layer_decode_active(worker):
    lm = worker.get_model().get_language_model()
    mono = lm._mono
    return (
        mono is not None
        and mono._enabled
        and mono._runner is not None
        and mono._slots_verified
    )


@pytest.fixture
def umbp_lookup_dir():
    """Keep AF_UNIX paths short regardless of CI's TMPDIR or pytest basetemp."""
    with tempfile.TemporaryDirectory(prefix="umbp-", dir="/tmp") as directory:
        yield directory


@pytest.mark.skipif(not _gfx950_x4(), reason="needs 4 gfx950 GPUs")
def test_m31_umbp_restore_keeps_whole_layer_decode(vllm_runner, umbp_lookup_dir):
    """M3.1 keeps its whole-layer runner after an external prefix restore."""
    from tests.models.utils import check_logprobs_close
    from tests.v1.kv_connector.umbp_integration.test_mori_token_e2e import (
        _external_tokens,
        _reset_gpu_prefix_cache,
    )
    from vllm import SamplingParams

    with vllm_runner(
        "MiniMaxAI/MiniMax-M3.1-Flash",
        skip_tokenizer_init=True,
        tensor_parallel_size=4,
        quantization_config={"moe": "mxfp4"},
        kernel_config={"moe_backend": "aiter"},
        specialized_model="mono",
        kv_cache_dtype="fp8",
        block_size=128,
        attention_backend="ROCM_AITER_FA",
        attention_config={"indexer_kv_dtype": "fp8"},
        enforce_eager=True,
        disable_hybrid_kv_cache_manager=True,
        enable_prefix_caching=True,
        disable_log_stats=False,
        language_model_only=True,
        max_model_len=4096,
        max_num_seqs=1,
        kv_transfer_config={
            "kv_connector": "UMBPStoreConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "mode": "embedded",
                "capacity_bytes": 1 << 30,
                "lookup_dir": umbp_lookup_dir,
                "dram_prefault": False,
                "load_async": True,
            },
        },
    ) as runner:
        llm = runner.llm
        prompt = {"prompt_token_ids": [1 + (i * 37) % 4095 for i in range(2307)]}
        params = SamplingParams(
            temperature=0,
            max_tokens=8,
            logprobs=5,
            detokenize=False,
            ignore_eos=True,
        )
        expected = llm.generate(prompt, params, use_tqdm=False)
        assert all(llm.collective_rpc(_whole_layer_decode_active))
        _reset_gpu_prefix_cache(llm)
        before = _external_tokens(llm)
        restored = llm.generate(prompt, params, use_tqdm=False)
        assert _external_tokens(llm) - before == 2304
        assert restored[0].num_cached_tokens == 2304
        assert all(llm.collective_rpc(_whole_layer_decode_active))
        check_logprobs_close(
            outputs_0_lst=[
                (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in expected
            ],
            outputs_1_lst=[
                (o.outputs[0].token_ids, "", o.outputs[0].logprobs) for o in restored
            ],
            name_0="M3.1 recompute",
            name_1="M3.1 UMBP restore",
            always_check_logprobs=True,
        )
