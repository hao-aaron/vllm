# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A tiny real Muse Spark checkpoint config for the ROCm model tests."""

from typing import Any

import pytest
import torch

from vllm.platforms import current_platform

NUM_LAYERS = 62
# The text config of Muse-Spark-Open-816B-A42B (the shape the kernels build).
CHECKPOINT_TEXT: dict[str, Any] = {
    "model_type": "muse_spark_text",
    "attention_bias": False,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "final_logit_softcapping": 20.0,
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 8192,
    "intermediate_size": 16384,
    "max_position_embeddings": 1048576,
    "moe_hidden_size": 4096,
    "moe_intermediate_size": 4096,
    "num_attention_heads": 128,
    "num_experts_per_tok": 8,
    "num_hidden_layers": NUM_LAYERS,
    "num_key_value_heads": 16,
    "num_local_experts": 256,
    "num_shared_experts": 0,
    "output_multiplier": 0.17677669529663687,
    "post_norm_eps": 1e-08,
    "qk_scale_factor": 5.4730064863875,
    "residual_gate_temperature": 0.3,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "routed_scaling_factor": 1.0,
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "vocab_size": 202048,
    # Full attention (and no RoPE) every 4th layer from layer 1.
    "layer_types": [
        "full_attention" if i % 4 == 1 else "sliding_attention"
        for i in range(NUM_LAYERS)
    ],
    "layer_rope_theta": [0 if i % 4 == 1 else 500000.0 for i in range(NUM_LAYERS)],
    "mlp_layer_types": ["sparse"] * NUM_LAYERS,
}
# One TP rank of the checkpoint's layout at TP = EP = 1.
TINY_TEXT = CHECKPOINT_TEXT | {
    "hidden_size": 512,
    "intermediate_size": 512,
    "moe_hidden_size": 256,
    "moe_intermediate_size": 256,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "num_local_experts": 8,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
}
_MX_FP4 = {
    "dtype": "fp4",
    "qscheme": "per_group",
    "ch_axis": -1,
    "group_size": 32,
    "round_method": "half_even",
    "scale_type": "float",
    "scale_format": "e8m0",
    "scale_calculation_mode": "even",
    "observer_cls": "PerBlockMXObserver",
    "is_scale_quant": False,
}


def _quark_exclude(num_experts: int) -> list[str]:
    """The checkpoint's exclusions: everything but the experts of layers 1-60."""
    names = ["lm_head"]
    for i in range(NUM_LAYERS):
        layer = f"model.language_model.layers.{i}"
        names += [f"{layer}.self_attn.{p}_proj" for p in ("q", "k", "v", "o", "gate")]
        names += [f"{layer}.mlp.{p}" for p in ("gate", "pre_expert_proj")]
        names.append(f"{layer}.mlp.post_expert_proj")
        if i in (0, NUM_LAYERS - 1):
            names += [
                f"{layer}.mlp.experts.{e}.{p}_proj"
                for e in range(num_experts)
                for p in ("gate", "up", "down")
            ]
    return names


def _checkpoint_config(text: dict[str, Any]) -> dict[str, Any]:
    return {
        "architectures": ["MuseSparkForConditionalGeneration"],
        "model_type": "muse_spark",
        "dtype": "bfloat16",
        "image_token_id": 500,
        "audio_token_id": 501,
        "video_token_id": 502,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 64,
        "out_hidden_size": 256,
        "text_config": text,
        "vision_config": {
            "model_type": "muse_spark_vision",
            "hidden_act": "gelu",
            "hidden_size": 64,
            "intermediate_size": 128,
            "layer_norm_eps": 1e-05,
            "layer_types": ["full_attention"],
            "max_position_embeddings": 64,
            "merge_size": 2,
            "num_attention_heads": 2,
            "num_hidden_layers": 1,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
        },
        "audio_config": {
            "model_type": "muse_spark_audio",
            "conv_kernel_size": 7,
            "depths": [1],
            "hidden_act": "gelu",
            "hidden_sizes": [64],
            "mlp_ratio": 4.0,
            "num_hidden_layers": 1,
            "out_hidden_size": text["hidden_size"],
            "patch_sizes": [16],
            "rms_norm_eps": 1e-06,
        },
        "quantization_config": {
            "quant_method": "quark",
            "global_quant_config": {
                "input_tensors": _MX_FP4 | {"is_dynamic": True},
                "weight": _MX_FP4 | {"is_dynamic": False},
                "output_tensors": None,
                "bias": None,
            },
            "exclude": _quark_exclude(text["num_local_experts"]),
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "kv_cache_quant_config": {},
            "export": {"kv_cache_group": [], "pack_method": "reorder"},
        },
    }


# The target_layer_ids of Muse-Spark-Open-DSpark.
DSPARK_TARGETS = [13, 29, 45, 57, 61]


def _on_gfx950() -> bool:
    if not (current_platform.is_rocm() and torch.cuda.is_available()):
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950(), reason="Muse Spark on ROCm needs AITER's gfx950 kernels"
)
