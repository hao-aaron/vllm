# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4-35B-A3B geometry the launches are built for; import-light (read by
routing)."""

# the text config's shapes, which the kernel builds in
HIDDEN = 2048
HC = 4
HC_LOWRANK = 256
# Gated DeltaNet
GDN_HK = 16
GDN_HV = 32
GDN_DK = 128
GDN_DV = 128
GDN_CONV_K = 4  # conv1d kernel width
# MoE: 256 routed experts, top-8, and the shared expert at index 256
N_EXPERTS = 256
TOPK = 8
MOE_INTER = 512

# a launch's rows: R requests x L verify tokens (row t: request t // L, step t % L)
MAX_R = 16
MAX_L = 4
MAX_T = 32

# One workgroup per CU, all resident (`kernels.common.plan.BLOCKS`).
NUM_CUS = 256

# hf_text_config attributes -> the values the kernel is built for.
MODEL_SHAPE = {
    "hidden_size": HIDDEN,
    "hc_count": HC,
    "hc_lowrank": HC_LOWRANK,
    "linear_num_value_heads": GDN_HV,
    "linear_num_key_heads": GDN_HK,
    "linear_key_head_dim": GDN_DK,
    "linear_value_head_dim": GDN_DV,
    "linear_conv_kernel_dim": GDN_CONV_K,
    "num_experts": N_EXPERTS,
    "num_experts_per_tok": TOPK,
    "moe_intermediate_size": MOE_INTER,
    "shared_expert_intermediate_size": MOE_INTER,
    "output_gate_type": "sigmoid",
}
