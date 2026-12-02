"""Policy diagnostics web page: the shared web runtime (core/ui/webapp.py) with the arena's telemetry and commands."""
from __future__ import annotations

from pathlib import Path

from policy_arena.arena import Arena
from policy_arena.core.ui.webapp import WebApp
from policy_arena.telemetry import snapshot
from policy_arena.ui.controller import ArenaController

PAGE = Path(__file__).parent
STATIC = {name: PAGE / name for name in ('client.js', 'web.css')}


class WebUI(WebApp):
    log_tag = 'arena'
    banner = 'diagnostic dashboard'

    def __init__(self, arena: Arena, host: str = '127.0.0.1', port: int = 8080, lang: str = 'zh',
                 file_dialog: str = 'auto'):
        self.arena = arena
        self.controller = ArenaController(arena, lang, file_dialog)
        super().__init__(arena, host, port, PAGE / 'dashboard.html', STATIC, 'policy-arena-report.json', 'Policy Arena Scene')

    @property
    def ghost(self) -> bool:
        return self.controller.ghost

    def snapshot(self) -> dict:
        return snapshot(self.arena, self.controller.playback(), self._runtime)
