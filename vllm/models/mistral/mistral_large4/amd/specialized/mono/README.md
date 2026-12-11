# Mistral Large 4 mono decode (MI350X / MI355X)

The opt-in `mono` specialized directory for Mistral Large 4 at TP4 on gfx950. A pure decode step of 1, 2 or 4 requests (one token each) runs
every MoE decoder layer (1-71) as one persistent FlyDSL MonoKernel launch (256
CTAs, all resident), in "step mode": the specialized decode runs the whole
forward. Each launch covers the input
RMSNorm, the q / latent-KV projections with SSMax and LeRoPE, the DSA indexer
(projections, key cache write, scoring and exact top-2048), sparse MLA, o_proj,
the router (softmax top-4), the shared and routed MXFP4 experts and both TP
all-reduces (in-kernel, over peer memory). The embedding, the dense layer 0 and
the final norm run vLLM's modules.

The kernel is ROCm/ATOM's mono decode kernel adapted to the ML4 layer: no
q-LoRA, SSMax on the query and the index query, LayerNorm'd index inputs,
softmax routing, NoPE layers, KV-sharing layers (39, 43, ..., 71 attend to
layer 35's latent cache) and index-sharing layers (4k+1, 4k+2 for k >= 4 reuse
the top-k of layer 4k).

## Enabling

```bash
VLLM_FP8_MOE_REQUANT=mxfp4 VLLM_FP8_MOE_REQUANT_ACT=a4w4 \
vllm serve <Mistral-Large-4> -tp 4 --dtype bfloat16 \
  --specialized-model mono
```

`--specialized-model auto` (the default) runs the general model: the directory
is off by default. There are no options.

## Supported deployments

TP4 on gfx950 with all 256 CUs; Model Runner V2; a latent KV cache in FP8
(E4M3 with KV scale 1.0, the ROCm default) or bf16, with a block size that is a
multiple of 16 (the DSA indexer's FP8 key cache shares its block ids); routed
experts in AITER's a4w4 MXFP4 storage (`AITER_MXFP4_MXFP4`,
e.g. the block-FP8 checkpoint re-quantized at load as above). The kernels read
the routed experts and both caches in place. The attention, indexer and router
weights are repacked into the kernels' tiled formats (4.17 GiB per rank) and
the shared expert is re-quantized to MXFP4 with the same quantizer; this
happens after load, before vLLM's memory profiling, so the KV cache is sized
with it.

Routing checks the deployment in `supports()` (`__init__.py`); a named
directory that declines fails startup listing every reason (default-deny):
gfx950 with 256 CUs and FlyDSL; TP4 without pipeline, data, expert, decode- or
prefill-context parallelism or DBO / ubatching; no stock torch.compile; a KV
cache in bf16 or FP8 (E4M3) with a block size that is a multiple of 16; no
speculation or DSpark with at most 11 speculative tokens; block-FP8 experts
re-quantized to a4w4; and none of the engine features it doesn't list (EPLB,
LoRA, KV connectors or offloading, routed-expert capture, dynamic speculation,
sleep mode, weight reload, weight offload, ...). After that:

- **Loaded model, in `warmup()`** (`runtime/guards.py`): the layer mix (one
  dense layer, then MoE layers whose kinds the kernels build), each kernel
  layer's weight dtypes and shapes, the MoE backend, AITER's FlyDSL helpers.
- **KV scales, after load** (`runtime/runner.py`): an FP8 latent cache whose
  KV scale is not 1.0 (the kernels read and write it unscaled).
- **Caches, at the first planned step**: each layer's latent and indexer cache
  dtype, shape and contiguity, and the shared block ids.

Every TP rank agrees on each verdict before anything collective runs.

## Steps

`plan()` runs once per forward. It picks the kernels for a pure decode step
whose row count is one of the built widths, 1, 2 or 4 (`DecodeConfig.widths`:
vLLM's FULL-graph capture sizes, so graph replays pad decode batches to them;
padded rows attend to no keys and write nothing). Every other step runs vLLM's
layers: prefill, mixed, wider (5+ requests), eager steps of other sizes and
microbatched steps. The decisions read host metadata every rank holds alike.
One kernel is built per width and layer kind (12 launchers) at the first
planned step. An 8-row launch exists and is correct, but measured slower than
vLLM's layers at 8 requests, so it is not served.

With DSpark (`--speculative-config '{"method": "dspark", ...}'`), a target
verify step is `q = num_speculative_tokens + 1` consecutive rows per request
(the kernels' `index_request_width`; each row's causal extent comes from its
position). The kernels take a pure decode step of one request's block, `q`
rows (`DecodeConfig.q`, `widths = (q,)`); two requests (8 rows at `q = 4`)
measured slower than vLLM's layers and run them, as do larger steps. The
residual stream at the target's `aux_hidden_state_layers` is cloned between
launches for the DSpark draft.

## Fail-stop

Every in-kernel wait gives up after 10 s, and giving up sets a sticky fault word
on every rank (in each rank's symmetric peer buffer), whose own waits then end
at once. After every forward, mono or stock, eager or replayed, before logits, a
device-side assert (`torch._assert_async`) checks the word. A set word traps the
GPU queue: none of the step's later work runs, the worker aborts and the engine
stops. No token of a failed step reaches a client. The check costs about 1 us
per launch (the word and the clock are read every 32 polls of a wait).

## Layout

Everything lives in this folder. `model.py` subclasses the general model
(`model_cls` swaps in the backbone whose `forward` runs `plan` / `run` /
`after_step`; `warmup` builds the decode after load). Under `pixtral.py`, the
text model is built through the registry, so routing replaces it there too.

```text
runtime/
    __init__.py  DecodeConfig, decode_config()
    spec.py      the launch geometry
    guards.py    loaded-model and cache refusals
    decode.py    SpecializedDecode: plan() -> Step, run(), after_step(), close()
    runner.py    per-rank launch state: weights, launchers, scratch, peers, fault word
    weights.py   vLLM modules -> kernel arguments; layer kinds
    variants.py  the kernel package loaded once per layer kind (RoPE / NoPE / NoPE+KV-share)
kernels/         kernel source (adapted from ROCm/ATOM atom/models/glm52/mono, Apache-2.0)
    kernel.py    the layer kernel; layout.py, geometry*.py, op.py (host wrapper)
    common/      device ops, mailbox sync, peer memory, weight packing
                 (adapted from ROCm/ATOM atom/mono, MIT)
```

Tests: `tests/models/mistral/mistral_large4/amd/specialized/mono/` (CPU: supports,
layer kinds, step routing; e2e on gfx950).
