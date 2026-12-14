# Specialized Models

Some models ship **specialized implementations**: fast paths for particular
deployments, such as a low-latency decode runtime for one GPU and parallel
layout. vLLM picks one at startup when your deployment fits it and otherwise
runs the model's general implementation, which supports every deployment and
feature. The [design document](../design/specialized_models.md) explains how
the choice is made.

## Choosing an implementation

`--specialized-model` (default `auto`):

| Value | Runs |
| --- | --- |
| `auto` | The first specialized implementation that is on by default and accepts the deployment; otherwise the general model. Never changes a setting |
| `off` | Always the general model |
| `<name>` | Exactly that implementation, e.g. `low_latency` or `mono`, or startup fails with the reasons. Its preset fills the flags it needs |

New implementations start off by default: they run only when named, until
their CI passes for every deployment they accept. Each model's recipe says
which implementations it has and the flags they are tested with.

```bash
# Run the low-latency decode of MiniMax-M3.1-Flash on 4x GB300
vllm serve MiniMaxAI/MiniMax-M3.1-Flash -tp 4 --specialized-model low_latency

# Compare against the general model
vllm serve MiniMaxAI/MiniMax-M3.1-Flash -tp 4 --specialized-model off
```

When the name is ambiguous (two platforms or directories share it), use the
path shown in the startup log, e.g. `--specialized-model amd/specialized/mono`.

### Presets

Naming an implementation applies its preset: every flag in it that you left
at its default takes the preset's value, and the log lists what was filled.
A flag you set to a different value wins; if the implementation then declines,
startup fails naming the flag. `auto` and `off` apply no preset.

```text
Specialized routing: nvidia/specialized/low_latency preset filled --kv-cache-dtype fp8, --block-size 128
```

## Reading the startup log

The engine prints the candidates and why any were dropped; then every GPU
checks the candidates on its own hardware and rank 0 prints the decision.

```text
Specialized routing: Glm5NextForCausalLM candidates: nvidia/specialized/low_latency
Specialized routing: Glm5NextForCausalLM: nvidia/specialized/low_latency (speculator mtp: LowLatencyMTP)
```

When a candidate declines, the decision is a warning, since the deployment then
runs the slower general model. Each reason names the setting and the flag
that changes it:

```text
Specialized routing: Glm5NextForCausalLM: general
Specialized routing:   nvidia/specialized/low_latency: kv_cache_dtype is 'bfloat16', needs 'fp8' (set --kv-cache-dtype 'fp8')
```

| Reason | Meaning |
| --- | --- |
| `off by default` | `auto` skips it; name it to run it |
| `features ['lora'] not handled` | A feature you enabled (LoRA, sleep mode, KV transfer, weight updates, ...) that the implementation doesn't support |
| `<setting> is X, needs Y (set <flag> Y)` | Change the flag, or name the implementation to apply its preset |
| `declined on rank N; see its log` | Another GPU declined (e.g. a different GPU model or a missing library); that rank's log has the reason |

When no implementation accepts the deployment, including the general model,
startup fails with every candidate's reasons; change one of the flags they
name. A named implementation that declines fails startup the same way.

## Model options

`--model-options` sets a model's own settings as JSON, for the family's
general model and its running specialized implementation:

```bash
vllm serve zai-org/GLM-5.3-Flash -tp 4 \
  --model-options '{"policy": {"boundary": ""}}'
```

A key that nothing in the model's family declares fails at startup and lists
the accepted keys; a key that only a non-running implementation declares is
logged as ignored. The model's recipe or its directory's `README.md` /
`AGENTS.md` lists its options.

## Migrating from per-model switches

These switches are removed. The per-model keys fail at startup with a message
naming the replacement; `--monokernel` is no longer a flag.

| Before | Now |
| --- | --- |
| `--additional-config '{"decode_backend": "latency_specialized"}'` | `--specialized-model low_latency` (or `mono`, per the model's recipe) |
| `--additional-config '{"decode_backend": "stock"}'` | `--specialized-model off` |
| `--monokernel` | `--specialized-model mono` (ROCm) or the name in the model's recipe |
| `VLLM_ROCM_MINIMAX_M3_MONO=1`, `minimax_m3_monokernel` | `--specialized-model mono`; `--model-options '{"kernels": ["drafter"]}'` for the drafter kernels only |
| `--additional-config '{"policy": ...}'` (GLM-5.3) | `--model-options '{"policy": ...}'` |

A deployment that used to run a fast path partially (for some layers or
steps) now runs either the whole implementation or the general model; the log
says which and why.
