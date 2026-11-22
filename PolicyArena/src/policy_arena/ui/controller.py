"""Validated commands of the policy dashboard: the shared stage commands (core/ui/control.py) plus the reference
ghost, fall handling and policy / motion imports."""
from __future__ import annotations

from typing import ClassVar

from policy_arena.arena import Arena
from policy_arena.core.motion import CLIP_SUFFIXES
from policy_arena.core.ui.control import SPEEDS, StageController

SUFFIXES = {'policy': ('.onnx', '.pt', '.yaml', '.yml'), 'motions': CLIP_SUFFIXES}


class ArenaController(StageController):
    SUFFIXES: ClassVar[dict[str, tuple[str, ...]]] = SUFFIXES
    TITLE = 'Policy Arena'
    SETTINGS: ClassVar[dict[str, object]] = {**StageController.SETTINGS, 'ghost': bool, 'reset_on_fall': bool}

    def __init__(self, arena: Arena, lang: str = 'zh', file_dialog: str = 'auto'):
        super().__init__(arena, lang, file_dialog, SPEEDS)
        self.arena = arena
        self.ghost = True

    def playback(self) -> dict:
        return {**super().playback(), 'ghost': self.ghost, 'reset_on_fall': self.arena.cfg.reset_on_fall}

    def agent(self, agent_id: str):
        return self.actor(agent_id)

    def command(self, name, payload: dict) -> dict | None:
        if name == 'ghost':
            self.ghost = not self.ghost
            return {'ok': True}
        return None

    def apply_setting(self, key: str, value) -> None:
        if key == 'ghost':
            self.ghost = value
        elif key == 'reset_on_fall':
            self.arena.cfg.reset_on_fall = value
            for agent in self.arena.agents:
                agent.reset_on_fall = value
        else:
            super().apply_setting(key, value)

    def import_resource(self, kind: str, reference: str, payload: dict) -> dict:
        if kind == 'policy':
            agent = self.arena.add_policy(reference, robot=payload.get('robot') or None)
            return {'ok': True, 'agent': agent.id, 'message': agent.name, 'warning': agent.error}
        source = self.arena.add_motions(reference)
        return {'ok': True, 'message': f'{source.label} ({len(source)} clips)'}
