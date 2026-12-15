# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The EpMoeLayer schedule over a general MegaMoE layer's weights, run by the
hybrid EP decode and the low-latency DEP step."""


class DepMoe:
    """One MegaMoE layer of a DEP step: the EpMoeLayer schedule over the stock
    module's weights (its batches up to FRONT_MAX; wider: the stock module)."""

    def __init__(self, module, batches, side_stream, *, front_gemm=False):
        from .layer import EpMoeLayer, pack_front

        norm = module.routed_expert_norm
        weights = dict(
            gate=module.gate.weight,
            bias=module.gate.e_score_correction_bias,
            front=pack_front(module),
            shared_down=module.shared_experts.down_proj.weight,
            norm=norm.weight,
            up=module.routed_expert_up_proj.weight,
            eps=norm.variance_epsilon,
            renormalize=module.moe_renormalize,
            scale=module.routed_scaling_factor,
        )
        experts = module.experts

        def routed(latent, topk_weights, topk_ids):
            return experts(latent, topk_weights, topk_ids)

        act = module.shared_experts.act_fn
        self.layer = EpMoeLayer(
            weights,
            act,
            routed,
            batches,
            side_stream=side_stream,
            front_gemm=front_gemm,
        )

    def serves(self, batch):
        return batch in self.layer.batches

    def run(self, x):
        return self.layer(x)


def dep_moe_supported(module) -> bool:
    """Whether a DEP MoE layer runs DepMoe: a MegaMoE latent MoE with a shared
    expert and a latent RMSNorm, routed by one-group sigmoid top-16 (EpMoeLayer.topk;
    else stock)."""
    return (
        getattr(module, "use_mega_moe", False)
        and getattr(module.experts, "top_k", None) == 16
        and module.shared_experts is not None
        and module.routed_expert_norm is not None
        and module.use_grouped_topk
        and module.num_expert_group == 1
        and module.topk_group == 1
        and module.moe_router_activation_func == "sigmoid"
    )
