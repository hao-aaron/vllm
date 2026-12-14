# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the Mistral Large 4 mono decode: the kernel variant per layer,
the per-step routing and the cache refusals (`supports()` is in the routing
table)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.mistral.common.layer_spec import get_layer_specs
from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.spec import (
    DECODE_CONFIG,
)

N_LAYERS = 72


def ml4_text_config():
    """The released checkpoint's layer pattern (params.json, as the config parser
    expands it)."""
    nope = [i % 4 == 3 for i in range(N_LAYERS)]
    sources = [35 if i >= 39 and i % 4 == 3 else i for i in range(N_LAYERS)]
    sharing = [
        "shared" if i >= 17 and i % 4 in (1, 2) else "full" for i in range(N_LAYERS)
    ]
    return SimpleNamespace(
        num_hidden_layers=N_LAYERS,
        nope_layer_flags=nope,
        kv_source_layers=sources,
        index_sharing=sharing,
        index_topk=2048,
        indexer_nope_layer_flags=list(nope),
        n_routed_experts=128,
        first_k_dense_replace=1,
        moe_layer_freq=1,
    )


def _fake_layers(text_config):
    return [
        SimpleNamespace(self_attn=SimpleNamespace(spec=s))
        for s in get_layer_specs(text_config)
    ]


def test_layer_kinds_of_the_checkpoint():
    pytest.importorskip("flydsl")  # weights.py imports the kernel helpers
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.weights import (  # noqa: E501
        LayerKind,
        moe_kinds,
    )

    kinds = moe_kinds(_fake_layers(ml4_text_config()))
    assert len(kinds) == N_LAYERS - 1
    counts = {k: kinds.count(k) for k in set(kinds)}
    assert counts == {
        LayerKind.ROPE: 25, LayerKind.ROPE_SHARED: 28,
        LayerKind.NOPE: 9, LayerKind.NOPE_KVS: 9,
    }  # fmt: skip
    assert kinds[39 - 1] == LayerKind.NOPE_KVS and kinds[35 - 1] == LayerKind.NOPE
    assert kinds[17 - 1] == kinds[18 - 1] == LayerKind.ROPE_SHARED
    assert kinds[16 - 1] == LayerKind.ROPE


def test_layer_mix_refused():
    pytest.importorskip("flydsl")
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.kernels.common.runtime.consensus import (  # noqa: E501
        MonoUnsupported,
    )
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.weights import (  # noqa: E501
        moe_kinds,
    )

    dense = ml4_text_config()
    dense.first_k_dense_replace = 3
    with pytest.raises(MonoUnsupported, match="layer mix"):
        moe_kinds(_fake_layers(dense))
    shared_first = ml4_text_config()
    shared_first.index_sharing = ["full", "shared"] + ["full"] * (N_LAYERS - 2)
    with pytest.raises(MonoUnsupported, match="shared top-k"):
        moe_kinds(_fake_layers(shared_first))


def _context(rows=1, prefills=0, max_q=1, ubatch=None):
    md = SimpleNamespace(
        num_prefills=prefills,
        max_query_len=max_q,
        block_table=torch.zeros(4, 2048, dtype=torch.int32),
    )
    return SimpleNamespace(
        ubatch_slices=ubatch,
        attn_metadata={"L1": md},
        slot_mapping={"L1": torch.zeros(rows, dtype=torch.int64)},
    )


def test_step_routing():
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.decode import (  # noqa: E501
        step_refusal,
    )

    pos = torch.zeros(1, dtype=torch.int64)
    widths = DECODE_CONFIG.widths
    assert step_refusal(_context(), "L1", pos, widths) is None
    for rows in widths:
        row_pos = torch.zeros(rows, dtype=torch.int64)
        assert step_refusal(_context(rows=rows), "L1", row_pos, widths) is None
    assert step_refusal(
        _context(rows=3), "L1", torch.zeros(3, dtype=torch.int64), widths
    )
    assert step_refusal(
        _context(rows=16), "L1", torch.zeros(16, dtype=torch.int64), widths
    )
    assert step_refusal(_context(prefills=1), "L1", pos, widths)
    assert step_refusal(_context(max_q=4), "L1", pos, widths)
    assert step_refusal(_context(ubatch=object()), "L1", pos, widths)
    assert step_refusal(_context(), "L1", pos.int(), widths)
    no_md = _context()
    no_md.attn_metadata = None
    assert step_refusal(no_md, "L1", pos, widths)


def _bound_layers(*caches, k_scale=1.0, kv_cache_dtype="fp8"):
    """MonoRunner.moe entries as `_kv_cache_dtype` / `_kv_scale_refusal` read them."""
    return SimpleNamespace(
        moe=[
            SimpleNamespace(
                attn=SimpleNamespace(
                    attn=SimpleNamespace(
                        kv_cache=kv,
                        kv_cache_dtype=kv_cache_dtype,
                        _k_scale_float=k_scale,
                    )
                )
            )
            for kv in caches
        ]
    )


@pytest.mark.parametrize(
    "kv_cache_dtype, k_scale, refused",
    [("fp8", 1.0, False), ("fp8", 0.5, True), ("fp8_e4m3", 2.0, True),
     # a bf16 cache ignores the (unused) KV scale
     ("auto", 0.5, False)],
)  # fmt: skip
def test_kv_scale_refusal(kv_cache_dtype, k_scale, refused):
    """The kernel reads and writes fp8 unscaled; refused when the runner is
    built (after weight loading), not on the first decode step."""
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.runner import (  # noqa: E501
        _kv_scale_refusal,
    )

    bound = _bound_layers(
        torch.zeros(1), k_scale=k_scale, kv_cache_dtype=kv_cache_dtype
    )
    reason = _kv_scale_refusal(bound.moe)
    assert (reason is not None) == refused
    if refused:
        assert reason is not None
        assert "KV scales" in reason


@pytest.mark.parametrize(
    "dtypes, expected",
    [
        ((torch.bfloat16, torch.bfloat16), "bf16"),
        # vLLM allocates an fp8 cache as uint8 and views it as fp8 per call
        ((torch.uint8, torch.uint8), "fp8"),
        ((torch.float8_e4m3fn,), "fp8"),
        ((torch.bfloat16, torch.uint8), "unsupported latent KV cache dtypes"),
        ((torch.float16,), "unsupported latent KV cache dtypes"),
    ],
)
def test_runner_kv_cache_dtype(dtypes, expected):
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.runner import (  # noqa: E501
        MonoRunner,
    )

    caches = [torch.zeros(2, 16, 576, dtype=dtype) for dtype in dtypes]
    bound = _bound_layers(*caches)
    if expected in ("bf16", "fp8"):
        assert MonoRunner._kv_cache_dtype(bound) == expected
    else:
        with pytest.raises(ValueError, match=expected):
            MonoRunner._kv_cache_dtype(bound)


def test_cache_refusals_latent_dtype():
    from vllm.models.mistral.mistral_large4.amd.specialized.mono.runtime.guards import (  # noqa: E501
        INDEX_ROW,
        LATENT,
        cache_refusals,
    )

    def model(dtype):
        layer = SimpleNamespace(
            self_attn=SimpleNamespace(
                spec=SimpleNamespace(layer_idx=1),
                attn=SimpleNamespace(kv_cache=torch.zeros(4, 16, LATENT, dtype=dtype)),
                indexer=SimpleNamespace(
                    k_cache=SimpleNamespace(
                        kv_cache=torch.zeros(4, 16, INDEX_ROW, dtype=torch.uint8)
                    )
                ),
            )
        )
        return SimpleNamespace(layers=[None, layer])

    for dtype in (torch.bfloat16, torch.uint8, torch.float8_e4m3fn):
        assert cache_refusals(model(dtype), 2048) == [], dtype
    assert cache_refusals(model(torch.float16), 2048)
