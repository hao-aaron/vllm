# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4-Pro mono decode on MI355X: each backbone layer of a decode step
as two persistent FlyDSL launches at TP8, TP all-reduces in-kernel (README.md).
"""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .common.plan import BLOCKS


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    import vllm.envs as envs

    # The kernels read every routed expert TP-sharded: no expert or data parallel.
    out = mismatches(
        cfg,
        arch={"gfx950"},
        tp={8},
        ep={1},
        dp={1},
        # Every CTA stays resident: a partitioned GPU deadlocks the persistent grid.
        compute_units=range(BLOCKS, 1025),
        # AITER's FlyDSL helpers (amd-aiter) are not probed.
        libraries={"flydsl": "0"},
    )
    if envs.VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4:
        out.append("needs AITER's A8W4 MoE (unset VLLM_ROCM_USE_AITER_MOE_A4W4_DSV4)")
    # They read vLLM's preshuffled, padded AITER FP8 linears.
    if not (envs.VLLM_ROCM_USE_AITER and envs.VLLM_ROCM_USE_AITER_LINEAR):
        out.append(
            "needs AITER's FP8 linears (VLLM_ROCM_USE_AITER=1, "
            "VLLM_ROCM_USE_AITER_LINEAR=1)"
        )
    if not envs.VLLM_ROCM_FP8_PADDING:
        out.append("needs padded FP8 weight rows (VLLM_ROCM_FP8_PADDING=1)")
    return out


MODEL_INFO = ModelInfo(
    # The VL wrapper stays general and builds this text model through the registry.
    replaces={"DeepseekV4ForCausalLM": "model:MonoDeepseekV4"},
    supports=supports,
    # Prefill and multimodal steps run the general layers; reload refills the
    # kernels' derived scales in place.
    features={"multimodal", "prompt_embeds", "weight_reload"},
    # Opt-in: runs only when named.
    default_on=False,
)
