# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The FFN-launch MiniMax-M3 language model: the general class, whose sparse
layers run the fused FFN launch on supported decode steps."""

import weakref
from typing import Any

import torch

from vllm.models.minimax_m3.amd.model import (
    MiniMaxM3Model,
    MiniMaxM3SparseForCausalLM,
)

from .runtime.decode import SpecializedDecode
from .runtime.spec import decode_config


class FfnLaunchMiniMaxM3Model(MiniMaxM3Model):
    # Built by the top-level model's warmup().
    specialized_decode: SpecializedDecode | None = None

    def run_layers(
        self,
        positions,
        intermediate_tensors,
        hidden_states,
        residual,
        aux_hidden_states,
    ):
        decode = self.specialized_decode
        if decode is None:
            return super().run_layers(
                positions,
                intermediate_tensors,
                hidden_states,
                residual,
                aux_hidden_states,
            )
        layers = self.layers[self.start_layer : self.end_layer]
        step = decode.plan(positions, intermediate_tensors)
        failure: Exception | None = None
        try:
            for idx, layer in enumerate(layers, start=self.start_layer):
                kernel = step.layer(layer.layer_id) if step else None
                hidden_states, residual = (kernel or layer)(
                    positions, hidden_states, residual
                )
                self._maybe_add_hidden_state(
                    aux_hidden_states, idx + 1, hidden_states, residual
                )
        except Exception as err:
            failure = err
        decode.after_step(step, failure)
        return hidden_states, residual


class FfnLaunchMiniMaxM3(MiniMaxM3SparseForCausalLM):
    model_cls = FfnLaunchMiniMaxM3Model

    def warmup(self) -> None:
        super().warmup()
        # Collective on every TP rank: weight views, the peer buffer and the
        # compiled launches.
        backbone = self.model
        if backbone.specialized_decode is not None:
            return
        cfg = decode_config(self.config.num_hidden_layers)
        backbone.specialized_decode = decode = SpecializedDecode.build(backbone, cfg)
        finalizer: Any = weakref.finalize(self, decode.close)
        finalizer.atexit = False

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        decode = self.model.specialized_decode
        return {"ffn launch steps": 0 if decode is None else decode.mono_steps}

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        decode = self.model.specialized_decode
        if decode is not None:
            decode.bind_caches()

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
        decode = self.model.specialized_decode
        if decode is not None:
            decode.executor.output_step()
