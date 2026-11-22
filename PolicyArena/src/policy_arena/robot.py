"""Compatibility alias: this module moved to ``policy_arena.core.robot`` (the shared, policy-free core)."""

import sys

from policy_arena.core import robot as _module

sys.modules[__name__] = _module
