# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scale-down recovery reloads lost experts into the slots it reassigned them
to, without killing a rank: lost slots are only marked dead."""

from collections import Counter

import pytest
import torch

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_test
from vllm import LLM, SamplingParams

# a pre-quantized checkpoint, and online quantization of a BF16 one, which
# quantizes on load
MODELS = {
    "fp8": ("Qwen/Qwen3-30B-A3B-FP8", None),
    "online-fp8": ("Qwen/Qwen3-30B-A3B-Instruct-2507", "fp8_per_block"),
}
PROMPTS = ["The capital of France is", "def fibonacci(n):"]


def _checksum(t: torch.Tensor) -> int:
    x = t.contiguous().view(torch.uint8).view(-1).to(torch.int64)
    return int((x * (torch.arange(x.numel(), device=x.device) % 65521 + 1)).sum())


def _slots(worker) -> dict:
    """{(layer, physical slot): (logical expert, checksums)} of this rank."""
    from vllm.distributed.parallel_state import get_ep_group

    (state,) = worker.model_runner.eplb_state.model_states.values()
    p2l = state.physical_to_logical_map.tolist()
    ep = get_ep_group()
    num_local = len(p2l[0]) // ep.world_size
    slots = {}
    for layer, tensors in enumerate(state.model.expert_weights):
        for local in range(num_local):
            slot = ep.rank_in_group * num_local + local
            sums = tuple(_checksum(t[local]) for t in tensors)
            slots[(layer, slot)] = (p2l[layer][slot], sums)
    return slots


def _move_experts(worker) -> None:
    """Rotate every layer's placement, as an EPLB rebalance does."""
    from vllm.distributed.eplb.rebalance_execute import (
        rearrange_expert_weights_inplace,
    )
    from vllm.distributed.parallel_state import get_ep_group

    (state,) = worker.model_runner.eplb_state.model_states.values()
    old = state.physical_to_logical_map.cpu()
    new = old.roll(old.shape[1] // 2 + 1, dims=1)
    rearrange_expert_weights_inplace(
        old,
        new,
        state.model.expert_weights,
        state.expert_buffer,
        get_ep_group().device_group,
        state.communicator,
    )
    state._commit_eplb_maps(new)
    torch.accelerator.synchronize()


def _lose_and_recover(worker) -> int:
    """Mark two single-replica experts per layer dead, then recover as
    `WorkerSentinel._redistribute_experts` does."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import get_ep_group
    from vllm.v1.worker.sentinel.eplb_redistribute import (
        check_expert_reload,
        redistribute_expert_placement,
        reload_experts_from_disk,
    )

    (state,) = worker.model_runner.eplb_state.model_states.values()
    p2l = state.physical_to_logical_map.clone()
    for row in p2l:
        counts = Counter(row.tolist())
        lost = [s for s, e in enumerate(row.tolist()) if counts[e] == 1][:2]
        row[lost] = -1
    reassignments = redistribute_expert_placement(
        p2l,
        state.logical_replica_count.shape[1],
        p2l.shape[1] // get_ep_group().world_size,
    )
    check_expert_reload(worker.model_runner.get_model())
    state._commit_eplb_maps(p2l.cpu())
    with set_current_vllm_config(worker.vllm_config):  # as the sentinel runs it
        reload_experts_from_disk(worker.model_runner)
    return len(reassignments)


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("checkpoint", MODELS)
def test_scale_down_reload_fills_reassigned_slots(monkeypatch, checkpoint):
    """Every slot holds its expert's weights after recovery, also after EPLB
    moved experts before the fault."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    model, quantization = MODELS[checkpoint]
    llm = LLM(
        model,
        quantization=quantization,
        tensor_parallel_size=2,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config={"num_redundant_experts": 4},
        enforce_eager=True,
        max_model_len=1024,
        gpu_memory_utilization=0.7,
        # fault tolerance records the checkpoint layout too, but needs
        # external DP load balancing
        weight_transfer_config={"backend": "ipc"},
    )
    params = SamplingParams(temperature=0.0, max_tokens=16, logprobs=5)

    def generate() -> list:
        return [
            (o.outputs[0].token_ids, o.outputs[0].text, o.outputs[0].logprobs)
            for o in llm.generate(PROMPTS, params)
        ]

    before = generate()

    llm.collective_rpc(_move_experts)
    expert_sums = {
        (layer, expert): sums
        for rank in llm.collective_rpc(_slots)
        for (layer, _), (expert, sums) in rank.items()
    }
    assert llm.collective_rpc(_lose_and_recover)[0] > 0

    wrong = [
        key
        for rank in llm.collective_rpc(_slots)
        for key, (expert, sums) in rank.items()
        if expert >= 0 and sums != expert_sums[(key[0], expert)]
    ]
    assert not wrong, f"{len(wrong)} slots hold other weights, e.g. {wrong[:4]}"
    # replicas on other ranks may reorder the expert reduction
    check_logprobs_close(
        outputs_0_lst=before, outputs_1_lst=generate(), name_0="before", name_1="after"
    )
