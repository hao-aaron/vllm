# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3.1 low-latency decode: an executor for FULL-graph decode steps of up
to `MAX_ROWS` rows over the general backbone, at TP4 on SM100/SM103, with a fused
DSpark drafter. Other steps run the general layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .config import (
    INDEXER_KV_DTYPES,
    KV_CACHE_DTYPES,
    MAX_PAGES,
    MAX_SPECULATIVE_TOKENS,
    PAGE_SIZE,
    STEP_LEVEL_KV_CONNECTORS,
    SUPPORTED_TP_SIZES,
    max_rows,
)


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"sm100", "sm103"},
        # MXFP8 attention and dense linears with NVFP4 routed experts.
        checkpoint={"modelopt_mxfp8"},
        kv_cache_dtype=set(KV_CACHE_DTYPES),
        indexer_kv_dtype=set(INDEXER_KV_DTYPES),
        # Connectors with per-layer hooks would run inside the executor's layers.
        kv_connector={None, *STEP_LEVEL_KV_CONNECTORS},
        tp=set(SUPPORTED_TP_SIZES),
        pp={1},
        dp={1},
        ep={1},
        dcp={1},
        pcp={1},
        micro_batching=False,
        # FULL graphs for decode batches only; mixed steps run the general layers.
        graph_mode={"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"},
        # The decode loop runs in forward; a compiled forward would trace it.
        compile=False,
        speculation={None, "dspark"},
        num_speculative_tokens=set(range(MAX_SPECULATIVE_TOKENS + 1)),
        block_size={PAGE_SIZE},
        max_model_len=range(1, MAX_PAGES * PAGE_SIZE + 1),
    )
    # The executor reads the default (TRTLLM-gen) experts.
    if cfg.moe_backend == "deep_gemm_mega_moe":
        out.append("moe_backend is 'deep_gemm_mega_moe' (set --moe-backend auto)")
    s = cfg.settings
    if getattr(s.quant_config, "moe_quant_algo", None) != "NVFP4":
        out.append("routed experts are not NVFP4 (moe_quant_algo)")
    if not s.scheduler_config.async_scheduling:
        out.append("async scheduling is off")
    attention = s.attention_config
    if attention.indexer_decode_cp or attention.minimax_m3_indexer_cp:
        out.append("indexer context parallelism")
    spec = s.speculative_config
    if spec is not None and spec.enable_adaptive_verification:
        out.append("adaptive verification")
    cap = max_rows(1 + cfg.num_speculative_tokens)
    if not any(n <= cap for n in s.compilation_config.cudagraph_capture_sizes or []):
        out.append(f"no CUDA graph capture size of at most {cap} rows")
    import vllm.envs as envs

    # The eager run before each capture compiles the stock stages' kernels.
    if envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
        out.append("VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME is set")
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"MiniMaxM3SparseForCausalLM": "model:LowLatencyMiniMaxM3"},
    supports=supports,
    # Multimodal prefill runs the general layers; step-level KV connectors only.
    features={"multimodal", "kv_transfer", "kv_offload"},
    # Off by default, as decode_backend was: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:LowLatencyDSpark"},
    preset={
        "kv_cache_dtype": "fp8",
        "block_size": PAGE_SIZE,
        "attention_config": {"indexer_kv_dtype": "fp8"},
    },
)
