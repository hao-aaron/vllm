# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Qwen4-35B MTP draft whose planned steps run as launches (full mode)."""

import torch

from vllm.logger import init_logger
from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP

from .runtime import MonoDraft

logger = init_logger(__name__)


class MonoQwen4ExpMTP(Qwen4ExpMTP):
    # Built at the first eager call after load; False once refused.
    mono: MonoDraft | bool | None = None

    def __call__(self, *args, **kwargs):
        """A planned draft step runs the launches; every other step the general
        drafter."""
        if self.mono is None and not torch.cuda.is_current_stream_capturing():
            self.mono = False
            try:
                self.mono = MonoDraft(self.model, self.vllm_config)
            except ValueError as e:
                logger.warning("%s; the drafter runs unfused", e)
        if isinstance(self.mono, MonoDraft):
            names = ("input_ids", "positions", "hidden_states", "intermediate_tensors")
            a = dict(zip(names, args)) | kwargs
            if a.get("intermediate_tensors") is None and a.get("inputs_embeds") is None:
                step = self.mono.plan(
                    a["positions"], a.get("input_ids"), a.get("hidden_states")
                )
                if step is not None:
                    return self.mono.forward(step, a["hidden_states"])
        return super().__call__(*args, **kwargs)
