# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from transformers.configuration_utils import PreTrainedConfig


class Bienenelfe1Config(PreTrainedConfig):
    """Aleph Alpha Bienenelfe 1 MoE text models.

    Every fifth layer (1-indexed) is full attention without RoPE; the others
    are RoPE sliding-window layers.
    """

    model_type = "bienenelfe1"

    def __init__(
        self,
        vocab_size: int = 128000,
        hidden_size: int = 2560,
        num_hidden_layers: int = 50,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 262144,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        sliding_window: int | None = 513,
        layer_types: list[str] | None = None,
        num_experts: int = 384,
        num_experts_per_tok: int = 6,
        moe_intermediate_size: int = 512,
        shared_expert_intermediate_size: int = 512,
        norm_topk_prob: bool = False,
        attention_dropout: float = 0.0,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = 127901,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = 127906,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.layer_types = layer_types or [
            "full_attention" if (i + 1) % 5 == 0 else "sliding_attention"
            for i in range(num_hidden_layers)
        ]
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.norm_topk_prob = norm_topk_prob
        self.attention_dropout = attention_dropout
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
