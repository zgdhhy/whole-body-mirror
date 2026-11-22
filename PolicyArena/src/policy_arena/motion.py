"""Compatibility alias: this module moved to ``policy_arena.core.motion`` (the shared, policy-free core)."""

import sys

from policy_arena.core import motion as _module

sys.modules[__name__] = _module
