# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The model-owned side of the deferred RecoverSSM (`DeferredRecoverSSMState`) and
how the low-latency model's hooks drive it on the KDA metadata builders: CPU only,
the general model's hook defaults mocked."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder
from vllm.models.kimi_k3.nvidia.model import KimiLinearForCausalLM
from vllm.models.kimi_k3.nvidia.specialized.low_latency.model import LowLatencyKimiK3
from vllm.models.kimi_k3.nvidia.specialized.low_latency.recoverssm.state import (
    DeferredRecoverSSMState,
)


def _kda_builder(use_recoverssm: bool = True) -> KimiK3KDAMetadataBuilder:
    builder = KimiK3KDAMetadataBuilder.__new__(KimiK3KDAMetadataBuilder)
    builder.use_recoverssm = use_recoverssm
    builder.recoverssm_context = None
    builder.device = torch.device("cpu")
    builder.vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=6)
    )
    return builder


class _Group:
    def __init__(self, builder) -> None:
        self.builder = builder
        self.metadata_builders = [builder]

    def get_metadata_builder(self, ubatch_id: int = 0):
        assert ubatch_id == 0
        return self.builder


def _groups():
    deferring = [_kda_builder(), _kda_builder()]
    others = [SimpleNamespace(), _kda_builder(use_recoverssm=False)]
    groups = [
        [_Group(deferring[0]), _Group(others[0])],
        [_Group(deferring[1]), _Group(others[1])],
    ]
    return groups, deferring, others


def test_add_request_zeroes_the_pending_count() -> None:
    state = DeferredRecoverSSMState(4, torch.device("cpu"))
    assert state.pending.dtype == torch.int32 and state.pending.tolist() == [0] * 4
    state.pending.copy_(torch.tensor([3, 2, 4, 1], dtype=torch.int32))
    state.add_request(2)
    assert state.pending.tolist() == [3, 2, 0, 1]


def test_bind_installs_only_on_recoverssm_kda_builders() -> None:
    state = DeferredRecoverSSMState(4, torch.device("cpu"))
    groups, deferring, others = _groups()
    idx_mapping = torch.tensor([2, 0], dtype=torch.int32)
    state.bind(groups, idx_mapping)
    for builder in deferring:
        assert builder.recoverssm_pending is state.pending
        assert builder.recoverssm_request_slots is idx_mapping
        assert builder.recoverssm_record_rows.tolist() == [-1] * 6
        # Per-instance overrides; the class is unchanged.
        assert "build" in vars(builder)
        assert "_get_recoverssm_context" in vars(builder)
        assert type(builder) is KimiK3KDAMetadataBuilder
    for other in others:
        assert not hasattr(other, "recoverssm_pending")
        assert not hasattr(other, "recoverssm_request_slots")
        assert "build" not in vars(other)

    # Capture / dummy batches own no request: no slots, the same pending buffer,
    # installed once.
    builds = [builder.build for builder in deferring]
    state.bind(groups, None)
    for builder, build in zip(deferring, builds):
        assert builder.recoverssm_pending is state.pending
        assert builder.recoverssm_request_slots is None
        assert builder.build is build


def _model() -> LowLatencyKimiK3:
    """The low-latency model with its deferred RecoverSSM, as `warmup()` builds it."""
    model = LowLatencyKimiK3.__new__(LowLatencyKimiK3)
    model.__dict__["_deferred"] = DeferredRecoverSSMState(8, torch.device("cpu"))
    return model


def test_add_request_hook_resets_the_slot_after_the_base() -> None:
    calls = []

    def base_add_request(self, req_index, new_req_data):
        calls.append((req_index, self._deferred.pending[req_index].item()))

    model = _model()
    model._deferred.pending.fill_(3)
    with patch.object(KimiLinearForCausalLM, "add_request", base_add_request):
        model.add_request(5, SimpleNamespace())
    assert calls == [(5, 3)]
    assert model._deferred.pending.tolist() == [3] * 5 + [0] + [3] * 2


def test_prepare_attn_hook_binds_before_the_metadata_build() -> None:
    groups, deferring, _ = _groups()
    idx_mapping = torch.tensor([1, 4, 0], dtype=torch.int32)
    input_batch = SimpleNamespace(idx_mapping=idx_mapping)
    seen = []

    def base_prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        seen.append(
            [
                (
                    getattr(b, "recoverssm_pending", None) is self._deferred.pending,
                    b.recoverssm_request_slots,
                )
                for b in deferring
            ]
        )
        return {"for_capture": for_capture}

    model = _model()
    with patch.object(KimiLinearForCausalLM, "prepare_attn", base_prepare_attn):
        out = model.prepare_attn(input_batch, None, (), None, groups, None)
        assert out == {"for_capture": False}
        assert seen[-1] == [(True, idx_mapping), (True, idx_mapping)]

        out = model.prepare_attn(
            input_batch, None, (), None, groups, None, for_capture=True
        )
        assert out == {"for_capture": True}
        assert seen[-1] == [(True, None), (True, None)]
