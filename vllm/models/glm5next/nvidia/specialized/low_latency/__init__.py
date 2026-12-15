# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash low-latency decode: an executor for FULL-graph decode steps over
the general backbone, at TP4 on SM100/SM103 and TP4/TP8 on SM90. Other steps
run the general layers."""

from dataclasses import dataclass, field

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches


@dataclass(frozen=True)
class Options:
    """--model-options for this directory."""

    # Overrides of the per-token-count dispatch by stage name (see `policy.py`),
    # e.g. {"moe": "1-4:per_route,8-16:grouped"}.
    policy: dict[str, str] = field(default_factory=dict)


# The model geometry the kernels are specialized for: hidden size, KDA heads and
# head dim, conv width, MLA heads / latent / NoPE dims, indexer, mHC streams, MoE.
GEOMETRY = {
    "hidden_size": 4096,
    "linear_num_heads": 64,
    "linear_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "num_attention_heads": 64,
    "q_lora_rank": 1536,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 256,
    "qk_rope_head_dim": 0,
    "v_head_dim": 256,
    "index_topk": 2048,
    "index_kpool": 4,
    "hc_mult": 4,
    "n_routed_experts": 288,
    "num_experts_per_tok": 8,
    "n_group": 1,
    "topk_group": 1,
    "scoring_func": "sigmoid",
    "moe_intermediate_size": 2048,
    "mhc": True,
}


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    hopper = cfg.arch == "sm90"
    out = mismatches(
        cfg,
        arch={"sm90", "sm100", "sm103"},
        libraries={"nvidia-cutlass-dsl": "4.0"},
        checkpoint={"fp8"},
        model_shape=GEOMETRY,
        dtype={"bfloat16"},
        tp={4, 8} if hopper else {4},
        # FP8 E4M3 on Blackwell, as the general model defaults to there.
        **({} if hopper else {"kv_cache_dtype": {"fp8"}}),
        pp={1},
        dp={1},
        ep={1},
        dcp={1},
        pcp={1},
        micro_batching=False,
        # The decode loop runs in forward; a compiled forward would trace it.
        compile=False,
        # The loop runs only in FULL decode graphs; other steps run the general
        # layers.
        graph_mode={"FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "FULL"},
        speculation={None, "mtp"},
        num_speculative_tokens=set(range(8)),
    )
    s = cfg.settings
    quant = s.quant_config
    if quant is not None and (
        not getattr(quant, "is_checkpoint_fp8_serialized", False)
        or getattr(quant, "weight_block_size", None) != [128, 128]
    ):
        out.append("checkpoint is not native block-FP8 (128x128)")
    # The KDA decode reads its projection weights directly as BF16.
    if getattr(quant, "online_quantization_config", None) is not None:
        out.append("online quantization (--quantization-config)")
    if s.parallel_config.use_sequence_parallel_moe:
        out.append("sequence-parallel MoE")
    from .policy import unsupported_platform

    return out + unsupported_platform(cfg)


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"Glm5NextForCausalLM": "model:LowLatencyGlm5Next"},
    supports=supports,
    # Multimodal prefill runs the general layers; decode is text only.
    features={"multimodal"},
    default_on=True,
    speculators={"mtp": "speculator:LowLatencyMTP"},
    options=Options,
    preset={"kv_cache_dtype": "fp8"},
)
