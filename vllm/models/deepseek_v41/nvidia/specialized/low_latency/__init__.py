# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 low-latency decode: executors for FULL-graph decode steps of the
target and its DSpark draft, at TP4 on GB300 (SM103). Other steps run the
general layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"sm103"},
        kv_cache_dtype={"fp8"},
        indexer_kv_dtype={"mxfp4"},
        attention_backend={"FLASHINFER_MLA_SPARSE_DSV41"},
        tp={4},
        pp={1},
        dp={1},
        ep={1},
        dcp={1},
        pcp={1},
        micro_batching=False,
        # FULL decode graphs run the executors; mixed steps must not be FULL.
        graph_mode={"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY"},
        # The decode loop runs in forward; a compiled forward would trace it.
        compile=False,
        speculation={"dspark"},
        # The fused all-reduce + mHC boundaries: DeepGEMM's prenorm kernel and an
        # NVLink multicast mailbox, for this hidden size and hc_mult.
        nvlink_multicast=True,
        libraries={"deep_gemm": "0"},
        model_shape={"hidden_size": 5120, "hc_mult": 4},
    )
    from vllm.utils.deep_gemm import is_deep_gemm_supported

    if not is_deep_gemm_supported():
        out.append(
            "DeepGEMM is unusable (VLLM_USE_DEEP_GEMM=0, or no nvcc >= 12.9); "
            "the fused mHC needs it"
        )
    s = cfg.settings
    spec = s.speculative_config
    if spec is not None and spec.enable_adaptive_verification:
        out.append(
            "adaptive verification is on (set --speculative-config "
            "enable_adaptive_verification false)"
        )
    if not s.attention_config.indexer_sparse_logits:
        out.append("indexer sparse logits are off (set -ac.indexer_sparse_logits true)")
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper's subclass builds the low-latency text model.
    replaces={"DeepseekV41ForCausalLM": "model:LowLatencyDeepseekV41"},
    supports=supports,
    features={"multimodal", "prompt_embeds"},
    # Opt-in: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:LowLatencyDSpark"},
    preset={
        "kv_cache_dtype": "fp8",
        "attention_config": {
            "backend": "FLASHINFER_MLA_SPARSE_DSV41",
            "indexer_kv_dtype": "mxfp4",
            "indexer_sparse_logits": True,
        },
        "speculative_config": {
            "method": "dspark",
            "num_speculative_tokens": 5,
            "enable_adaptive_verification": False,
        },
    },
)
