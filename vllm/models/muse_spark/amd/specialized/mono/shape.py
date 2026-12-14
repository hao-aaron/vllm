# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The deployment the kernels are built for; import-light (read by routing)."""

ROWS_PER_REQUEST = 8
WORLD_SIZE = 8
NUM_CUS = 256
KV_BLOCK_SIZE = 16

# The model shape the K3 build is specialized for.
KERNEL_CONFIG: dict[str, float] = {
    "hidden_size": 8192,
    "moe_hidden_size": 4096,
    "moe_intermediate_size": 4096,
    "num_local_experts": 256,
    "num_experts_per_tok": 8,
    "head_dim": 64,
    "num_attention_heads": 128,
    "num_key_value_heads": 16,
    "num_hidden_layers": 62,
    "routed_scaling_factor": 1.0,
    "rms_norm_eps": 1e-5,
    "post_norm_eps": 1e-8,
    "residual_gate_temperature": 0.3,
}
