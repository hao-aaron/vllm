# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 low-latency decode: an executor for FULL-graph decode steps of up
to `MAX_ROWS` rows over the general backbone, at TP4 on SM100/SM103, with a
fused DSpark drafter. Other steps run the general layers.
"""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .config import (
    INDEXER_KV_DTYPES,
    KV_CACHE_DTYPES,
    MAX_PAGES,
    MAX_SPECULATIVE_TOKENS,
    PAGE_SIZE,
    STEP_LEVEL_KV_CONNECTORS,
    SUPPORTED_TP_SIZES,
)


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"sm100", "sm103"},
        libraries={"nvidia-cutlass-dsl": "4.0"},
        checkpoint={"modelopt_mxfp8"},
        expert_quantization={"nvfp4"},
        kv_cache_dtype=set(KV_CACHE_DTYPES),
        indexer_kv_dtype=set(INDEXER_KV_DTYPES),
        # Connectors with per-layer hooks would run inside the executor's layers.
        kv_connector={None, *STEP_LEVEL_KV_CONNECTORS},
        # MegaMoE replaces the TRTLLM-gen experts the executor reads.
        moe_backend={"auto", "flashinfer_trtllm"},
        tp=set(SUPPORTED_TP_SIZES),
        pp={1},
        dp={1},
        ep={1},
        dcp={1},
        pcp={1},
        micro_batching=False,
        graph_mode={"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"},
        compile=False,
        speculation={None, "dspark"},
        num_speculative_tokens=set(range(MAX_SPECULATIVE_TOKENS + 1)),
        block_size={PAGE_SIZE},
        max_model_len=range(1, MAX_PAGES * PAGE_SIZE + 1),
        role={"colocated"},
    )
    s = cfg.settings
    if s.scheduler_config.async_scheduling is False:
        out.append("async scheduling off")
    attention = s.attention_config
    if attention.indexer_decode_cp or attention.minimax_m3_indexer_cp:
        out.append("indexer context parallelism")
    spec = s.speculative_config
    if spec is not None and spec.enable_adaptive_verification:
        out.append("adaptive verification")
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"MiniMaxM3SparseForCausalLM": "model:LowLatencyMiniMaxM3"},
    supports=supports,
    features={"multimodal", "kv_transfer"},
    # Not yet validated for `auto`: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:LowLatencyDSpark"},
    preset={
        "kv_cache_dtype": "fp8",
        "block_size": PAGE_SIZE,
        "attention_config": {"indexer_kv_dtype": "fp8"},
    },
)
