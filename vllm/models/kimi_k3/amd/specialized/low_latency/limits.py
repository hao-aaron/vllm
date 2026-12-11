# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The deployment limits `supports()` checks; import-light."""

TP = 8
DCP = TP  # the MLA layers' KV shards: one a TP rank
DCP_SIZES = (1, DCP)  # M1's builds: the whole KV a rank, or DCP over the TP group
# a served step's rows: at 32 and 64 rows the kernels lose to vLLM's decode
MAX_ROWS = 16
# an unpartitioned MI355X's CUs: every CTA of a launch must be resident
COMPUTE_UNITS = 256
