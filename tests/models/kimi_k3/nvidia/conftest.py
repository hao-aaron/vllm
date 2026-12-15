# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The low-latency decode and drafter tests need SM100 multi-GPU nodes and
real-rank setups that CI does not provide. They are collected only when passed to
pytest explicitly, e.g. `pytest tests/models/kimi_k3/nvidia/specialized`; a run
over `tests/models/kimi_k3` skips them."""

from pathlib import Path

import pytest

_HERE = Path(__file__).parent
_EXPLICIT = {
    _HERE / name
    for name in (
        "specialized",
        "test_draft_attention.py",
        "test_draft_dcp_causal.py",
        "test_drafter.py",
        "test_drafter_comm.py",
        "test_ep_comm.py",
        "test_ep_layer.py",
    )
}


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    if collection_path not in _EXPLICIT:
        return None
    root = config.invocation_params.dir
    for arg in config.args:
        target = (root / arg.split("::")[0]).resolve()
        if target == collection_path or collection_path in target.parents:
            return None
    return True
