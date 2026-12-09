# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 mono decode: one persistent FlyDSL launch per MoE layer for
pure decode steps of 1, 2 or 4 rows (or one DSpark verify block) at TP4 on
gfx950. Other steps run the general layers.
"""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

# The kernel's step rows at most (`kernels/kernel.py`: 1 <= S <= 12).
MAX_ROWS = 12


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"gfx950"},
        # The fused indexer's q_b split needs 16 local heads.
        tp={4},
        pp={1},
        dp={1},
        ep={1},
        dcp={1},
        pcp={1},
        micro_batching=False,
        compile=False,
        kv_cache_dtype={"bfloat16", "fp8"},
        speculation={None, "dspark"},
        num_speculative_tokens=set(range(MAX_ROWS)),
        # One CTA a CU, all resident (`runtime/spec.py`: blocks).
        compute_units={256},
        # AITER's FlyDSL helpers (amd-aiter) are not probed.
        libraries={"flydsl": "0"},
    )
    if cfg.block_size is not None and cfg.block_size % 16:
        # The DSA indexer's FP8 key cache shares the KV cache's block ids.
        out.append(f"block_size is {cfg.block_size}, needs a multiple of 16")
    import vllm.envs as envs

    # Block-FP8 checkpoints must re-quantize the routed experts to a4w4 MXFP4.
    if cfg.settings.model_config.quantization == "fp8" and (
        envs.VLLM_FP8_MOE_REQUANT.lower() != "mxfp4"
        or envs.VLLM_FP8_MOE_REQUANT_ACT.lower() != "a4w4"
    ):
        out.append(
            "block-FP8 experts not re-quantized to MXFP4 a4w4 (set "
            "VLLM_FP8_MOE_REQUANT=mxfp4 VLLM_FP8_MOE_REQUANT_ACT=a4w4)"
        )
    return out


MODEL_INFO = ModelInfo(
    # The Pixtral wrapper stays general and builds this text model by architecture.
    replaces={"MistralLarge4ForCausalLM": "model:MonoMistralLarge4"},
    supports=supports,
    # Image prefill runs the general layers; decode reads the embeddings it is given.
    features={"multimodal", "prompt_embeds"},
    # Opt-in: runs only when named.
    default_on=False,
)
