# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared end-to-end check (RFC §7 "Each cell"): a named specialized directory
generates greedily, the general model scores those tokens with teacher forcing,
and the fast path must have run on every rank."""

import math
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pytest
import torch

TOP_K = 20
NUM_PROMPTS = 64
MAX_TOKENS = 256
MAX_MODEL_LEN = 10240
SINGLE = 4  # prompts generated alone (concurrency 1)
LONG_TOKENS = (2048, 8192)

# About 1.5x the noise of the general model against itself under another valid
# setting (GB200, GLM-5.3-Flash and MiniMax-M3.1-Flash); a family may pass its
# own `Thresholds` (a review item).
GROSS_MARGIN = 2.0  # nats below the general model's best token
# Prefill and decode of one model disagree past the margin at ~0.1% of
# positions, so the gross check bounds their share rather than requiring none.
GROSS_RATE = 0.002
KL_MEAN, KL_P99 = 0.025, 0.4
DLP_MEAN, DLP_P99 = 0.06, 0.9
ACCEPT_DROP = 0.05  # fraction of the general speculator's acceptance length

BASES = [
    "The capital of France is",
    "def fibonacci(n):\n",
    "List the first ten prime numbers:",
    "Question: What is 17 * 23? Answer:",
    "Once upon a time, in a small village by the sea,",
    "The three laws of thermodynamics are",
    "Translate to German: The weather is nice today.",
    "Write a haiku about autumn leaves.",
    "Explain how a hash map works.",
    "SELECT name FROM users WHERE",
    "The mitochondria is",
    "Summarize the plot of Hamlet in two sentences.",
    "import numpy as np\n\n# Compute the moving average of",
    "Give three tips for writing clear documentation.",
    "In 1969, the first humans",
    "Solve for x: 3x + 7 = 22.",
]


@dataclass(frozen=True)
class Thresholds:
    gross_margin: float = GROSS_MARGIN
    gross_rate: float = GROSS_RATE
    kl_mean: float = KL_MEAN
    kl_p99: float = KL_P99
    dlp_mean: float = DLP_MEAN
    dlp_p99: float = DLP_P99
    accept_drop: float = ACCEPT_DROP


@dataclass
class Report:
    """Per-position metrics of one side scored by the general model."""

    kl: list[float] = field(default_factory=list)
    dlp: list[float] = field(default_factory=list)
    gap: list[float] = field(default_factory=list)  # general best - chosen
    where: list[tuple[int, int]] = field(default_factory=list)  # (request, step)
    accept: tuple[float | None, float | None] = (None, None)  # side, general
    speculating: bool = False
    seconds: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, float]:
        kl, dlp, gap = (np.asarray(x) for x in (self.kl, self.dlp, self.gap))
        return {
            "positions": len(kl),
            "kl_mean": kl.mean(),
            "kl_p99": np.quantile(kl, 0.99),
            "dlp_mean": dlp.mean(),
            "dlp_p99": np.quantile(dlp, 0.99),
            "gap_max": gap.max(),
            "gross_rate": float((gap > GROSS_MARGIN).mean()),
        }

    def failures(self, t: Thresholds) -> list[str]:
        s = self.summary()
        out = [
            f"{k} {s[k]:.4f} > {limit}"
            for k, limit in (
                ("kl_mean", t.kl_mean),
                ("kl_p99", t.kl_p99),
                ("dlp_mean", t.dlp_mean),
                ("dlp_p99", t.dlp_p99),
            )
            if not s[k] <= limit  # NaN fails too
        ]
        gap = np.asarray(self.gap)
        gross = float((gap > t.gross_margin).mean())
        if gross > t.gross_rate:
            worst = [self.where[i] for i in np.argsort(-gap)[:5]]
            out.append(
                f"{gross:.2%} of positions chose a token > {t.gross_margin} nats "
                f"below the general model's best (limit {t.gross_rate:.2%}); "
                f"worst (request, step): {worst}"
            )
        side, general = self.accept
        if self.speculating and (side is None or general is None):
            out.append(f"no acceptance length recorded (side, general): {self.accept}")
        elif side is not None and side < general * (1 - t.accept_drop):
            out.append(f"acceptance length {side:.3f} < general {general:.3f}")
        return out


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


def _long_prompt(tokens: int, question: str) -> str:
    # ~17 tokens per line.
    facts = [
        f"Item {i}: the code for box {i} is {(i * 7919) % 10007}."
        for i in range(tokens // 17)
    ]
    return "\n".join(facts) + f"\n\n{question}"


def _prompts(n: int) -> list[str]:
    return [
        f"{BASES[i % len(BASES)]}" + (f" (variant {i})" if i >= len(BASES) else "")
        for i in range(n)
    ]


def _llm(model: str, chat: dict | None, kwargs: dict):
    from vllm import LLM

    kwargs = {
        "tensor_parallel_size": 4,
        "max_model_len": MAX_MODEL_LEN,
        "disable_log_stats": False,
        **kwargs,
    }
    return LLM(model=model, **kwargs)


def _run(llm, prompts: list[str], chat: dict | None, max_tokens: list[int]):
    from vllm import SamplingParams

    params = [
        SamplingParams(temperature=0, max_tokens=m, logprobs=TOP_K, ignore_eos=True)
        for m in max_tokens
    ]
    if chat is None:
        return llm.generate(prompts, params, use_tqdm=False)
    # Chat models degenerate on raw completions.
    messages = [[{"role": "user", "content": p}] for p in prompts]
    return llm.chat(messages, params, chat_template_kwargs=chat, use_tqdm=False)


def _acceptance(llm) -> float | None:
    counts = {m.name: getattr(m, "value", 0) for m in llm.get_metrics()}
    drafts = counts.get("vllm:spec_decode_num_drafts", 0)
    if not drafts:
        return None
    return 1 + counts["vllm:spec_decode_num_accepted_tokens"] / drafts


def generate_cells(llm, chat: dict | None) -> tuple[list, dict[str, float]]:
    """The prompt set of RFC §7: staggered lengths at concurrency high enough to
    run every captured decode size, long prompts prefilled in chunks alongside
    decodes, single requests, and a prefix-cache hit. Returns (prompt ids, token
    ids, top-k logprobs per step) per request and timings."""
    cfg = llm.llm_engine.vllm_config
    spec = cfg.speculative_config
    per_req = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    sizes = cfg.compilation_config.cudagraph_capture_sizes or [1]
    n = min(
        max(NUM_PROMPTS, math.ceil(max(sizes) / per_req)),
        cfg.scheduler_config.max_num_seqs,
    )
    # Lengths shrink one request at a time, so the batch walks n..1.
    lens = [32 + (MAX_TOKENS - 32) * i // max(n - 1, 1) for i in range(n)]
    long = [_long_prompt(t, "Which box has the largest code?") for t in LONG_TOKENS]
    timings, outs = {}, []
    start = time.perf_counter()
    outs += _run(llm, _prompts(n) + long, chat, lens + [MAX_TOKENS] * len(long))
    timings["concurrent"] = time.perf_counter() - start
    start = time.perf_counter()
    for p in _prompts(SINGLE):
        outs += _run(llm, [p], chat, [MAX_TOKENS])
    # Shares the cached blocks of the first long prompt.
    hit = _long_prompt(LONG_TOKENS[0], "Which box has the smallest code?")
    outs += _run(llm, [hit], chat, [MAX_TOKENS])
    timings["single"] = time.perf_counter() - start
    cells = []
    for o in outs:
        c = o.outputs[0]
        steps = [{t: lp.logprob for t, lp in step.items()} for step in c.logprobs]
        cells.append((list(o.prompt_token_ids), list(c.token_ids), steps))
    return cells, timings


def score(llm, cells: list, report: Report) -> None:
    """Teacher-force each request's tokens through `llm` (the general model) and
    add the per-position metrics to `report`."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    prompts, params, ids = [], [], []
    for prompt, out, steps in cells:
        topk = np.full((len(out), TOP_K), -1, dtype=np.int32)
        for j, step in enumerate(steps):
            row = sorted(step, key=step.get, reverse=True)[:TOP_K]
            topk[j, : len(row)] = row
        ids.append(topk)
        prompts.append(TokensPrompt(prompt_token_ids=prompt + out))
        params.append(
            SamplingParams(
                max_tokens=1,
                prompt_logprobs=1,
                prompt_logprob_token_ids=topk,
                prompt_logprob_start=len(prompt) - 1,
            )
        )
    for i, ((prompt, out, steps), topk, o) in enumerate(
        zip(cells, ids, llm.generate(prompts, params, use_tqdm=False))
    ):
        general = o.prompt_token_id_logprobs
        rows = o.prompt_logprobs[len(prompt) :]
        for j, tok in enumerate(out):
            best = max(lp.logprob for lp in rows[j].values())
            chosen = rows[j][tok].logprob
            report.gap.append(best - chosen)
            report.where.append((i, j))
            report.dlp.append(abs(steps[j][tok] - chosen))
            valid = topk[j] >= 0
            p = np.array([steps[j][t] for t in topk[j][valid]])
            q = np.asarray(general[j][valid], dtype=np.float64)
            # KL over the side's top-k, each renormalized there.
            p, q = p - np.logaddexp.reduce(p), q - np.logaddexp.reduce(q)
            report.kl.append(float(np.sum(np.exp(p) * (p - q))))


def _with_preset(kwargs: dict, directory: str) -> dict:
    """`kwargs` plus the directory's preset flags they leave unset; dict-valued
    flags merge per key, `kwargs` winning."""
    import importlib

    out = dict(kwargs)
    preset = importlib.import_module(directory).MODEL_INFO.preset or {}
    for key, value in preset.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = {**value, **out[key]}
        else:
            out.setdefault(key, value)
    return out


def scored_by_general(
    model: str,
    side: dict,
    general: dict,
    chat: dict | None = None,
    worker_fn=None,
) -> Report:
    """Generate with engine kwargs `side`, score with engine kwargs `general`
    (same process, same node). `worker_fn` runs on every worker of `side` after
    load (tests perturb outputs with it)."""
    from vllm.distributed import cleanup_dist_env_and_memory

    report = Report()
    start = time.perf_counter()
    llm = _llm(model, chat, side)
    report.seconds["side_load"] = time.perf_counter() - start
    choices = set(llm.collective_rpc(_specialized_choice))
    assert len(choices) == 1, choices  # every rank chose the same
    choice = choices.pop()
    name = side.get("specialized_model")
    if name not in (None, "auto", "off"):
        assert choice.endswith("." + name)
    if choice and general.get("specialized_model") == "off":
        # The general arm runs the deployment the directory's preset made.
        general = _with_preset(general, choice)
    if worker_fn is not None:
        llm.collective_rpc(worker_fn)
    cells, t = generate_cells(llm, chat)
    report.seconds.update({f"side_{k}": v for k, v in t.items()})
    side_accept = _acceptance(llm)
    if name not in (None, "auto", "off"):
        check_fast_path(llm)
    del llm
    cleanup_dist_env_and_memory()

    start = time.perf_counter()
    llm = _llm(model, chat, general)
    report.seconds["general_load"] = time.perf_counter() - start
    report.speculating = bool(general.get("speculative_config"))
    if report.speculating:
        start = time.perf_counter()
        generate_cells(llm, chat)
        report.accept = (side_accept, _acceptance(llm))
        report.seconds["general_generate"] = time.perf_counter() - start
    start = time.perf_counter()
    score(llm, cells, report)
    report.seconds["score"] = time.perf_counter() - start
    del llm
    cleanup_dist_env_and_memory()
    return report


def check_scored_by_general(
    env_var: str,
    name: str,
    chat: dict | None = None,
    thresholds: Thresholds | None = None,
    **kwargs,
) -> None:
    """The directory `name` generates; the general model (`off`, same engine
    kwargs) scores every position. Fails on a gross error, on numerical error
    above `thresholds`, on an acceptance-length drop, or if the fast path did
    not run on every rank."""
    model = os.environ.get(env_var)
    gpus = kwargs.get("tensor_parallel_size", 4)
    if not model or torch.accelerator.device_count() < gpus:
        pytest.skip(f"needs {gpus} GPUs and ${env_var} pointing at the checkpoint")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
        report = scored_by_general(
            model,
            {**kwargs, "specialized_model": name},
            {**kwargs, "specialized_model": "off"},
            chat,
        )
    summary = {**report.summary(), "accept": report.accept, **report.seconds}
    print(
        f"{name} scored by general: "
        + ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in summary.items()
        )
    )
    failures = report.failures(thresholds or Thresholds())
    assert not failures, f"{name} vs general: {failures}"
