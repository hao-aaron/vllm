# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared end-to-end check: a pinned specialized directory against the general
model on the same checkpoint, TP4, with its fast path engaged on every rank."""

import os

import pytest
import torch

from tests.models.utils import check_logprobs_close

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n",
    "List the first ten prime numbers:",
    "Question: What is 17 * 23? Answer:",
    "Once upon a time, in a small village by the sea,",
    "The three laws of thermodynamics are",
]


def _fast_path_reports(worker) -> dict[str, dict | None]:
    """On a worker: `_fast_path()` of the target and, when a specialized directory
    built it, the speculator; {} where that method is missing."""
    runner = worker.model_runner
    model = runner.model
    lm = getattr(model, "get_language_model", lambda: model)()
    spec = runner.speculator
    if spec is not None and ".specialized." not in type(spec).__module__:
        spec = None
    out: dict[str, dict | None] = {}
    for role, obj in (("target", lm), ("speculator", spec)):
        fn = getattr(obj, "_fast_path", None)
        out[role] = None if obj is None else (fn() if fn is not None else {})
    return out


def _specialized_choice(worker) -> str:
    return worker.model_runner.vllm_config.model_config.specialized_choice


def check_fast_path(llm) -> list[dict]:
    """Fail unless every rank reports every fast-path component of the target and
    its specialized speculator covered. Call after generating."""
    # Callables reach the workers only with pickle-based serialization enabled.
    assert os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION") == "1"
    reports = llm.collective_rpc(_fast_path_reports)
    for rank, report in enumerate(reports):
        for role, got in report.items():
            if got is None:
                continue
            assert got, f"rank {rank}: no {role} fast-path report"
            off = [k for k, v in got.items() if not v]
            assert not off, f"rank {rank}: {role} fast path not engaged: {off} {got}"
    return reports


def _generate(model: str, specialized: str, chat: dict | None, **kwargs):
    from vllm import LLM, SamplingParams
    from vllm.distributed import cleanup_dist_env_and_memory

    kwargs = {"tensor_parallel_size": 4, **kwargs}
    llm = LLM(model=model, specialized_model=specialized, max_model_len=4096, **kwargs)
    # The ranks choose; every rank must report the same directory.
    choices = set(llm.collective_rpc(_specialized_choice))
    assert len(choices) == 1, choices
    choice = choices.pop()
    params = SamplingParams(temperature=0, max_tokens=32, logprobs=5)
    if chat is None:
        outs = llm.generate(PROMPTS, params)
    else:  # chat models degenerate on raw completions
        messages = [[{"role": "user", "content": p}] for p in PROMPTS]
        outs = llm.chat(messages, params, chat_template_kwargs=chat)
    results = [
        (list(o.outputs[0].token_ids), o.outputs[0].text, o.outputs[0].logprobs)
        for o in outs
    ]
    if choice:
        check_fast_path(llm)
    del llm
    cleanup_dist_env_and_memory()
    return choice, results


def check_against_general(
    env_var: str, name: str, chat: dict | None = None, **kwargs
) -> None:
    model = os.environ.get(env_var)
    gpus = kwargs.get("tensor_parallel_size", 4)
    if not model or torch.accelerator.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs and ${env_var} pointing at the checkpoint")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        choice, fast = _generate(model, name, chat, **kwargs)
        assert choice.endswith("." + name)
        general_choice, ref = _generate(model, "off", chat, **kwargs)
    assert general_choice == ""
    # Different kernels round differently; vLLM's usual greedy check: where the
    # tokens diverge, each must be in the other's top logprobs.
    check_logprobs_close(
        outputs_0_lst=fast, outputs_1_lst=ref, name_0=name, name_1="general"
    )
