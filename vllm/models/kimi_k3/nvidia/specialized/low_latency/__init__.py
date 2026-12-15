# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 / K3.1 low-latency decode: a CuTe executor for FULL-graph decode steps
over the general backbone on SM100/SM103, with the specialized DSpark drafter.
Other steps run the general layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

# The one-group sigmoid top-16 SiTU MoE the kernels implement.
MOE_SHAPE = {
    "hidden_act": "situ",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "num_experts": 896,
    "num_experts_per_token": 16,
    "num_expert_group": 1,
    "topk_group": 1,
    "moe_router_activation_func": "sigmoid",
}
# The per-tensor FP8 caches the MLA cores read; the DSA caches the FlashInfer sparse
# MLA kernels read; every DSA cache the DSA layers run on.
MLA_CACHE_DTYPES = ("fp8", "fp8_e4m3")
FI_CACHE_DTYPES = ("fp8", "fp8_e4m3", "nvfp4_ds_mla")
DSA_CACHE_DTYPES = ("fp8_ds_mla", "fp8", "fp8_e4m3", "nvfp4_ds_mla")


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    import vllm.envs as envs

    s = cfg.settings
    spec = s.speculative_config
    ep = bool(s.parallel_config.enable_expert_parallel)
    # Kimi K3.1: sparse (DSA) MLA layers next to the MLA ones.
    dsa = getattr(cfg.hf_config, "dsa_config", None) is not None
    tp1 = cfg.tp == 1
    out = mismatches(
        cfg,
        arch={"sm100", "sm101", "sm102", "sm103"},
        model_shape=MOE_SHAPE,
        tp={1, 4, 8, 16} if ep else {1, 8, 16},
        pp={1},
        dcp={1, cfg.tp},
        micro_batching=False,
        # The decode loop runs in forward; a compiled forward would trace it.
        compile=False,
        # The loop runs only in FULL decode graphs; other steps run the general
        # layers.
        graph_mode={"FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"},
        speculation={None, "dspark"},
        # The verify kernels take at most 8 tokens per request (KdaSplit).
        num_speculative_tokens=set(range(8)),
    )
    # Expert parallelism: DEP (TP1 attention per DP rank) or the hybrid (TP-G
    # attention groups, routed experts EP over every rank), both over MegaMoE.
    if ep and not tp1:
        if not dsa:
            out.append("expert parallelism with TP > 1 without DSA layers")
        if cfg.moe_backend != "deep_gemm_mega_moe":
            out.append(
                "expert parallelism with TP > 1 on MoE backends but MegaMoE "
                "(set --moe-backend deep_gemm_mega_moe)"
            )
        # The hybrid step all-reduces o_proj's full-row partial.
        if envs.VLLM_ENABLE_GEMM_RS:
            out.append("expert parallelism with TP > 1 under VLLM_ENABLE_GEMM_RS=1")
    if tp1 and not dsa:
        out.append("TP1 (DEP) without DSA layers (Kimi K3 MLA)")
    if spec is not None:
        # DraftDcp compiles each exact (n, k) at the eager warmup before capture.
        if cfg.dcp > 1 and envs.VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME:
            out.append(
                "DSpark with decode context parallelism under "
                "VLLM_CUDAGRAPH_WARMUP_ONCE_PER_REGIME=1"
            )
        if spec.enable_adaptive_verification:
            out.append("adaptive verification")
        if envs.VLLM_KIMI_K3_AUX_ATTN_RES_STREAM:
            out.append("the AttnRes aux stream (VLLM_KIMI_K3_AUX_ATTN_RES_STREAM=1)")
    # The KDA cores keep an FP32 recurrent state and a BF16 or FP32 conv state.
    if not _kda_dtypes_supported(s):
        out.append(
            "KDA cache dtypes other than a BF16 or FP32 conv state and an FP32 "
            "recurrent state (set --mamba-ssm-cache-dtype float32)"
        )
    kv = str(s.cache_config.cache_dtype)
    if not dsa and kv not in MLA_CACHE_DTYPES:
        out.append(f"MLA layers on kv_cache_dtype {kv!r} (set --kv-cache-dtype fp8)")
    # TP1: the split query writes FlashInfer's per-tensor FP8 query (96 heads).
    if tp1 and kv not in FI_CACHE_DTYPES:
        out.append(f"TP1 (DEP) on kv_cache_dtype {kv!r}, needs fp8 or nvfp4_ds_mla")
    if dsa:
        if kv not in DSA_CACHE_DTYPES:
            out.append(f"DSA layers on kv_cache_dtype {kv!r}, needs {DSA_CACHE_DTYPES}")
        out += _dsa_reasons(s, cfg.hf_config.dsa_config, kv)
    return out


def _kda_dtypes_supported(s) -> bool:
    import torch

    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator

    cache = s.cache_config
    dtypes = MambaStateDtypeCalculator.kda_state_dtype(
        s.model_config.dtype, cache.mamba_cache_dtype, cache.mamba_ssm_cache_dtype
    )
    return tuple(dtypes) in (
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
    )


def _dsa_reasons(s, dsa, kv: str) -> list[str]:
    """The DSA kernels implement the K3.1 indexer (no indexer RoPE, LayerNorm
    keys); on a FlashInfer sparse cache they need FlashInfer's prims_ts kernel."""
    out = []
    if getattr(dsa, "index_rope_dim", 0) != 0:
        out.append("DSA indexer RoPE (index_rope_dim > 0)")
    if getattr(dsa, "index_k_norm_type", None) != "layernorm":
        out.append("DSA indexer keys normalized other than by LayerNorm")
    if kv in FI_CACHE_DTYPES:
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
            _prims_ts_unsupported_reason,
        )

        if (reason := _prims_ts_unsupported_reason(s, kv)) is not None:
            out.append(
                f"DSA layers on a {kv} cache without FlashInfer prims_ts: {reason}"
            )
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"KimiLinearForCausalLM": "model:LowLatencyKimiK3"},
    supports=supports,
    # Multimodal prefill runs the general layers; decode is text only. KV transfer:
    # the P/D decode workers; EPLB: the hybrid EP layout; a weight reload refreshes
    # the executor's derived copies.
    features={"multimodal", "kv_transfer", "eplb", "weight_reload"},
    default_on=False,
    speculators={"dspark": "speculator:LowLatencyDSpark"},
    preset={"kv_cache_dtype": "fp8"},
)
