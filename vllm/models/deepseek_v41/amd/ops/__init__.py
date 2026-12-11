# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx942 (MI300X, MI325X) decode helpers for DeepSeek-V4.1. swa_decode_meta
and fused_markov also run on gfx950 (MI355X).

`topk` holds the sparse indexer's top-512 hooks, built from
`topk512_gfx942.cu`, and `cand_logits` the indexer logits of the DSpark
candidate positions. `sparse_indexer` is the indexer layer that runs them on
decode steps. `topk_pack` and `swa_decode_meta` build the decode
attention metadata, `fused_markov` is DSpark's Markov sampling in one
launch, and `draft_lm_head` keeps the DSpark draft's 5-row logits GEMM off
wvSplitK. All of them run only when `enabled()` is true, except
`fused_markov`, which runs when `monokernel_cdna3_or_4()` is true, and
`swa_decode_meta`, which runs on gfx950 and, when `monokernel_cdna3_or_4()`
is true, on gfx942.
"""

import functools

from vllm.platforms import current_platform

# Whether this process's model is the mono directory's; the helpers run in
# forward passes and attention metadata builds, which the model doesn't own.
_monokernel = False


def use_mono_helpers(on: bool = True) -> None:
    """Turn the helpers on for this process; the mono directory's model calls
    this before building its layers."""
    global _monokernel
    _monokernel = on
    enabled.cache_clear()
    monokernel_cdna3_or_4.cache_clear()


@functools.cache
def enabled() -> bool:
    """True under the mono directory on a gfx942 GPU. Every helper keeps the result
    of vLLM's op it replaces, so each one returns False for a call it cannot
    take and vLLM then runs its own op. gfx950 keeps vLLM's ops here, except
    for swa_decode_meta and fused_markov."""
    if not _monokernel or not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


@functools.cache
def monokernel_cdna3_or_4() -> bool:
    """True under the mono directory on a CDNA3 (gfx942) or CDNA4 (gfx950) GPU.
    swa_decode_meta and fused_markov are plain Triton and run on both."""
    if not _monokernel or not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import get_cdna_version

    return get_cdna_version() in (3, 4)
