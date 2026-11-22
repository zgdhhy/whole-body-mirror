"""Compatibility alias: this module moved to ``policy_arena.core.math_utils`` (the shared, policy-free core)."""

import sys

from policy_arena.core import math_utils as _module

sys.modules[__name__] = _module
