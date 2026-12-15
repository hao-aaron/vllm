# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CUDA general model's specialized directories; import-light, read by
routing."""

# Most preferred first: the first that fits wins.
SPECIALIZED = ["specialized.low_latency"]
