# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm import ModelRegistry
from vllm.models.model_info import ModelInfo


def register():
    # Test directly passing the model
    from .my_opt import MyOPTForCausalLM, MyOPTRawInputTokensForCausalLM

    if "MyOPTForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MyOPTForCausalLM", MyOPTForCausalLM, ModelInfo(features={"lora", "pp"})
        )

    if "MyOPTRawInputTokensForCausalLM" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MyOPTRawInputTokensForCausalLM",
            MyOPTRawInputTokensForCausalLM,
            ModelInfo(features={"lora", "pp"}, inputs={"raw_tokens"}),
        )

    # Test passing lazy model
    if "MyGemma2Embedding" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MyGemma2Embedding",
            "vllm_add_dummy_model.my_gemma_embedding:MyGemma2Embedding",
            # Not a full vLLM model (no embed_input_ids), as inspection saw it.
            ModelInfo(tasks=set()),
        )

    if "MyLlava" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "MyLlava",
            "vllm_add_dummy_model.my_llava:MyLlava",
            ModelInfo(features={"lora", "multimodal", "pp"}, may_use_target_embed=True),
        )
