# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shapes of the FFN launch; the deployment is checked by `supports()`."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .. import FIRST_SPARSE_LAYER, TP


@dataclass(frozen=True, slots=True)
class DecodeConfig:
    tp_size: int = TP
    blocks: int = 256
    max_rows: int = 16
    # every physical row count up to max_rows: eager steps and FULL capture sizes
    widths: tuple[int, ...] = tuple(range(1, 17))
    first_layer: int = FIRST_SPARSE_LAYER
    last_layer: int = 59


DECODE_CONFIG = DecodeConfig()


def decode_config(num_hidden_layers: int) -> DecodeConfig:
    """The launch's shapes for a checkpoint: sparse layers through the last."""
    return replace(DECODE_CONFIG, last_layer=num_hidden_layers - 1)
