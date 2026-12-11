# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark mono decode on MI355X: decoder layers 1-60 of DSpark verify steps
(1-16 requests x 8 tokens) and the draft layers as persistent FlyDSL launches,
at TP8 with expert parallelism. Other steps run the general layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .shape import KERNEL_CONFIG, KV_BLOCK_SIZE, NUM_CUS, ROWS_PER_REQUEST, WORLD_SIZE


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"gfx950"},
        model_shape=KERNEL_CONFIG,
        dtype={"bfloat16"},
        kv_cache_dtype={"bfloat16"},
        attention_backend={None, "ROCM_AITER_FA"},
        # The kernels read bf16 LBHNC pages of 16 tokens.
        block_size={KV_BLOCK_SIZE},
        tp={WORLD_SIZE},
        pp={1},
        dp={1},
        dcp={1},
        pcp={1},
        # Verify steps are 8 rows a request.
        num_speculative_tokens={ROWS_PER_REQUEST - 1},
        # Every CTA of a launch stays resident: a partitioned GPU deadlocks.
        compute_units={NUM_CUS},
        # AITER's FlyDSL helpers (amd-aiter) are not probed.
        libraries={"flydsl": "0"},
    )
    if cfg.ep != cfg.tp:
        out.append("expert parallelism off (set --enable-expert-parallel)")
    placement = cfg.settings.parallel_config.expert_placement_strategy
    if placement != "linear":
        out.append(f"expert placement {placement}, needs linear")
    return out


MODEL_INFO = ModelInfo(
    replaces={
        "MuseSparkForCausalLM": "model:MonoMuseSpark",
        # The Omni towers stay general; the text stack runs the launches.
        "MuseSparkForConditionalGeneration": "model:MonoMuseSparkOmni",
    },
    supports=supports,
    features={"multimodal", "prompt_embeds"},
    # Opt-in: runs only when named.
    default_on=False,
    speculators={"dspark": "speculator:MonoDSpark"},
    preset={
        "enable_expert_parallel": True,
        "block_size": KV_BLOCK_SIZE,
        "speculative_config": {
            "method": "dspark",
            "model": "Inferact/Muse-Spark-Open-DSpark",
            "num_speculative_tokens": ROWS_PER_REQUEST - 1,
            "draft_sample_method": "probabilistic",
            "rejection_sample_method": "block",
            "enable_adaptive_verification": False,
            "attention_backend": "ROCM_AITER_FA",
        },
    },
)
