# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The ROCm general model's specialized directories; import-light, read by
routing."""

# Most preferred first: the first that fits wins.
SPECIALIZED = ["specialized.mono", "specialized.ffn_launch"]
