# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry entry for `ernie5_5_moe`.

Re-exports the canonical `Ernie5_5Config` from the model package. Trunk
duplicated the class here and in `model_executor/models/ernie5_5/config.py`;
serving resolves model configs through THIS copy (via
`transformers_utils/config.py`'s registry), so any drift between the two
silently serves stale config behavior — the stage-1 layer_types bridge was
applied to the wrong copy and ernie leg U kept failing identically.
"""

from vllm.model_executor.models.ernie5_5.config import Ernie5_5Config

__all__ = ["Ernie5_5Config"]
