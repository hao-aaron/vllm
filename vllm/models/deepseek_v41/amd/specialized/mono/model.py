# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The general DeepSeek-V4.1 model whose eligible decoder layers run decode steps
as the mono layer (or its FFN launch); other steps and layers run the general
code."""

from itertools import islice
from typing import Any

import torch

from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.kernels.linear.mxfp8 import aiter
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.deepseek_v41.amd import ops
from vllm.models.deepseek_v41.amd.model import (
    DeepseekV4DecoderLayer,
    DeepseekV4Model,
    DeepseekV4MoE,
    DeepseekV41LLMForCausalLM,
)
from vllm.models.deepseek_v41.amd.vl_model import DeepseekV41ForCausalLM

from .decode import MonoDecodeLayer, flush, link_layers


class MonoDeepseekV4MoE(DeepseekV4MoE):
    """On gfx942, decode steps too large for the mono layer run this block on
    the large-step kernels (`largestep.moe`), set when the runner is built."""

    largestep: Any = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        x_quant: QuantizedActivation | None = None,
    ) -> torch.Tensor:
        ls = self.largestep
        if ls is not None and ls.takes(hidden_states):
            return ls.forward(self, hidden_states, input_ids)
        return super().forward(hidden_states, input_ids, x_quant)


class MonoDeepseekV4DecoderLayer(DeepseekV4DecoderLayer):
    """A target or DSpark draft layer with its mono path, when eligible."""

    moe_cls = MonoDeepseekV4MoE

    def __init__(self, vllm_config, *args: Any, **kwargs: Any) -> None:
        super().__init__(vllm_config, *args, **kwargs)
        self.mono = MonoDecodeLayer.create(self, vllm_config)
        self.mono_rows: set[int] = set()
        if self.mono is not None and self.mono.ffn_only:
            # A decode step hands wo_b's TP partial to the FFN launch;
            # `_attn_output` reduces it on the others.
            self.attn.wo_b.reduce_results = False

    def process_weights_after_loading(self) -> None:
        # Collective: every rank builds its runner at the same layer.
        if self.mono is not None:
            self.mono.build_runner(self.attn_norm.weight.device, self)
        super().process_weights_after_loading()

    def forward(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        pre_mix: torch.Tensor | None = None,
        post_mix: torch.Tensor | None = None,
        res_mix: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        engram_hashes: torch.Tensor | None = None,
        engram_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mono is not None:
            # An FFN-only layer always returns None here, after flushing.
            out = self.mono(
                self,
                x,
                positions,
                residual,
                post_mix,
                res_mix,
                pre_mix,
                engram_hashes,
                engram_mask,
            )
            if out is not None:
                self.mono_rows.add(x.shape[0])
                return out
        return super().forward(
            x,
            positions,
            input_ids,
            pre_mix,
            post_mix,
            res_mix,
            residual,
            engram_hashes,
            engram_mask,
        )

    def _attn_output(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        res_mix: torch.Tensor,
        attn_pre: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
        if self.mono is None or not self.mono.ffn_only:
            return x, None
        out = self.mono.ffn(self, x, residual, post_mix, res_mix, attn_pre)
        if out is not None:
            self.mono_rows.add(x.shape[0])
            return x, out
        return tensor_model_parallel_all_reduce(x), None


def mono_rows(model: torch.nn.Module) -> list[int]:
    """Step sizes any of `model`'s layers ran on the mono path."""
    layers = [m for m in model.modules() if isinstance(m, MonoDeepseekV4DecoderLayer)]
    return sorted(set().union(*(m.mono_rows for m in layers)))


class MonoDeepseekV4Model(DeepseekV4Model):
    decoder_layer_cls = MonoDeepseekV4DecoderLayer
    _link_key: tuple[int, ...] | None = None

    def _finish_layers(self) -> None:
        flush()

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        # A layer defers its last launch into the next unless an aux hidden
        # state is read between them.
        key = tuple(self.aux_hidden_state_layers)
        if key != self._link_key:
            self._link_key = key
            link_layers(
                list(islice(self.layers, self.start_layer, self.end_layer)), key
            )
        return super().forward(*args, **kwargs)


class MonoDeepseekV41LLM(DeepseekV41LLMForCausalLM):
    model_cls = MonoDeepseekV4Model

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        # Before the layers are built: the attention picks its indexer by it,
        # and the kernels read the MXFP8 linears' 32x32 block scales.
        ops.use_mono_helpers()
        aiter.keep_block_scales()
        super().__init__(vllm_config=vllm_config, prefix=prefix)

    def _fast_path(self) -> dict[str, Any]:
        """What the fast path covers, for `tests/specialized/e2e.py`."""
        return {"decode rows": mono_rows(self)}


class MonoDeepseekV41(DeepseekV41ForCausalLM):
    """The general VL wrapper around the mono text model."""

    language_model_cls = MonoDeepseekV41LLM
