# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5's scored-prefill warmup on the NVIDIA model."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch.nn as nn

from vllm.models.model import Model
from vllm.models.step5.common.warmup import run_scored_prefill_warmup
from vllm.models.step5.nvidia import model as step5
from vllm.models.step5.nvidia.sparse_attention import Step5DSAAttentionImpl


def _config(max_tokens: int = 8192, max_len: int = 8192):
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=max_tokens, max_num_seqs=4
        ),
        model_config=SimpleNamespace(max_model_len=max_len),
    )


def test_skips_steps_over_budget():
    run = MagicMock(return_value=True)
    # 512 regions of 8 tokens + 17 = 4113 tokens.
    assert not run_scored_prefill_warmup(run, _config(max_tokens=4112), 512)
    assert not run_scored_prefill_warmup(run, _config(max_len=4112), 512)
    run.assert_not_called()
    assert run_scored_prefill_warmup(run, _config(), 512)
    run.assert_called_once_with(4113, 2)


@pytest.mark.parametrize("ran", [True, False])
def test_scores_prefill_only_after_warmup_step(monkeypatch, ran):
    monkeypatch.setattr(Model, "warmup_kernels", lambda self, run: None)
    monkeypatch.setattr(Model, "device", property(lambda self: "cuda"))
    lm = step5.Step5ForCausalLM.__new__(step5.Step5ForCausalLM)
    nn.Module.__init__(lm)
    lm.vllm_config = _config()
    adapter = MagicMock()
    impl = MagicMock(spec=Step5DSAAttentionImpl)
    impl.adapter = adapter
    impl.sparse_topk, impl.max_num_regions, impl.indexer_heads = 512, 4096, 4
    lm.attn = nn.Module()
    lm.attn.impl = impl
    lm.warmup_kernels(MagicMock(return_value=ran))
    assert adapter.warmup_prefill_scoring.called is ran
    if ran:
        adapter.warmup_prefill_scoring.assert_called_once_with(4096, 512, 4, "cuda")
