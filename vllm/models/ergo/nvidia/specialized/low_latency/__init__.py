# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo low-latency decode: an executor over the general backbone for one
request verifying `1 + num_speculative_tokens` tokens (9 with the released
DSpark draft) at TP8 / EP8 on SM100/SM103, with the GQA DSpark drafter. Other
steps run the general layers."""

from dataclasses import dataclass

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

# The one text config the providers are built for.
ERGO_CONFIG = {
    "hidden_size": 8192,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 4096,
    "shared_intermediate_size": 8192,
    "num_dense_blocks": 1,
}
TP_SIZES = (8,)
# Rows every executor buffer and mailbox is sized for.
MAX_TOKENS = 16


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    tp: int
    # Tokens per request in a step (1 + draft tokens).
    q: int


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"sm100", "sm101", "sm102", "sm103"},
        model_shape=ERGO_CONFIG,
        tp=set(TP_SIZES),
        pp={1},
        dp={1},
        # The routing places expert e on rank e // (experts / EP): EP = TP.
        ep=set(TP_SIZES),
        dcp={1},
        micro_batching=False,
        # The loop runs only under FULL graph capture; other steps run general.
        graph_mode={"FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE"},
        num_speculative_tokens=set(range(MAX_TOKENS)),
    )
    if cfg.moe_backend == "deep_gemm_mega_moe":
        out.append("moe_backend is 'deep_gemm_mega_moe' (set --moe-backend auto)")
    spec = cfg.settings.speculative_config
    if spec is not None and spec.enable_adaptive_verification:
        out.append("adaptive verification")
    return out


MODEL_INFO = ModelInfo(
    replaces={"ErgoForCausalLM": "model:LowLatencyErgo"},
    supports=supports,
    # Off by default, as decode_backend was: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:LowLatencyDSpark"},
    preset={"enable_expert_parallel": True},
)
