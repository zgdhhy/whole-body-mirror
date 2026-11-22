"""Compatibility alias: this module moved to ``policy_arena.core.reference`` (the shared, policy-free core)."""

import sys

from policy_arena.core import reference as _module

sys.modules[__name__] = _module
