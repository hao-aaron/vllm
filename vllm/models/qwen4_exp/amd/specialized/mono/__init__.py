# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B mono decode on MI355X at TP1: pure decode or uniform MTP verify
steps of up to 16 rows (20 in full mode) run the decoder layers as persistent
FlyDSL launches, one per run of GDN layers; full mode also takes the QSA layers,
the PLE block, the final mixer and the MTP drafter. Other steps run the general
layers."""

from vllm.models.model_info import DeploymentConfig, ModelInfo, mismatches

from .shape import MAX_L, MODEL_SHAPE, NUM_CUS


def supports(cfg: DeploymentConfig) -> list[str]:
    """Reasons this directory declines `cfg`; empty accepts."""
    out = mismatches(
        cfg,
        arch={"gfx950"},
        libraries={"flydsl": "0"},
        model_shape=MODEL_SHAPE,
        dtype={"bfloat16"},
        tp={1},
        pp={1},
        dp={1},
        dcp={1},
        pcp={1},
        speculation={None, "mtp"},
        num_speculative_tokens=set(range(MAX_L)),
    )
    # A launch keeps one workgroup on every CU: a partitioned GPU deadlocks.
    if cfg.compute_units < NUM_CUS:
        out.append(f"compute_units is {cfg.compute_units}, needs >= {NUM_CUS}")
    s = cfg.settings
    if s.parallel_config.enable_expert_parallel:
        out.append("expert parallelism (unset --enable-expert-parallel)")
    if s.parallel_config.use_sequence_parallel_moe:
        out.append("sequence-parallel MoE / HC")
    if s.cache_config.use_replayssm:
        out.append("ReplaySSM")
    return out


MODEL_INFO = ModelInfo(
    replaces={
        "Qwen4ExpForCausalLM": "model:MonoQwen4Exp",
        # The vision tower stays general; the text stack runs the launches.
        "Qwen4ExpForConditionalGeneration": "model:MonoQwen4ExpVL",
    },
    supports=supports,
    # Image prefill runs the general layers; the launches embed decode token ids.
    features={"multimodal"},
    # Was behind --monokernel: runs only when named.
    default_on=False,
    speculators={"mtp": "speculator:MonoMTP"},
)
