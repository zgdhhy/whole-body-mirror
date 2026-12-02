"""Validated playback commands for any stage, shared by the web pages (HTTP handlers call ``dispatch``).

``StageController`` owns the clock, the follow / camera state and server-side file selection. Pages subclass it
to add their own commands (``command``), settings (``SETTINGS``) and imports (``import_resource``).
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import ClassVar

from policy_arena.core.clock import Clock
from policy_arena.core.stage import Stage
from policy_arena.core.ui.filepicker import native_backend, native_pick

SPEEDS = (.1, .25, .5, 1., 2., 4., 8.)
MAX_FILE_ENTRIES = 200


def local_path(text: str) -> Path:
    """An absolute path on this machine; ValueError for one that cannot be resolved (unknown ~user, symlink loop)."""
    try:
        return Path(text).expanduser().resolve()
    except RuntimeError as error:
        raise ValueError(f'Cannot resolve {text}: {error}') from error


class StageController:
    SUFFIXES: ClassVar[dict[str, tuple[str, ...]]] = {}  # import kind -> file suffixes the file browser shows
    TITLE = 'Policy Arena'  # native file dialog title prefix
    NOUN = 'Agent'  # how errors call an actor
    SETTINGS: ClassVar[dict[str, object]] = {  # setting -> allowed values (a tuple) or a type
        'speed': SPEEDS, 'layout': ('side', 'overlay'), 'on_end': ('loop', 'next', 'stop'), 'follow': bool,
    }

    def __init__(self, stage: Stage, lang: str = 'zh', file_dialog: str = 'auto', speeds: tuple[float, ...] = SPEEDS):
        self.stage = stage
        self.lang = lang
        self.clock = Clock(stage, tuple(speeds))  # stepped by the web loop
        self.follow = True
        self.camera_request = False  # consumed by the web loop, which owns the browser cameras
        self.camera_reset = False  # also drop the follow offset first (the robot was put back at the origin)
        self.busy = False
        self._commands = threading.Lock()  # held through a whole command (imports can take long)
        self._dialog_lock = threading.Lock()
        self._dirs = threading.Lock()  # last_dir only: browsing never waits for a command
        self.file_dialog = file_dialog
        self.native = native_backend() if file_dialog in ('auto', 'native') else None
        # Each import kind usually lives in its own tree, so each keeps its own starting directory.
        self.last_dir = {kind: Path.cwd() for kind in self.SUFFIXES}

    # Playback state lives in the shared clock.
    paused = property(lambda self: self.clock.paused, lambda self, value: setattr(self.clock, 'paused', value))
    speed = property(lambda self: self.clock.speed, lambda self, value: setattr(self.clock, 'speed', value))
    pending = property(lambda self: self.clock.pending, lambda self, value: setattr(self.clock, 'pending', value))

    def playback(self) -> dict:
        return {'paused': self.paused, 'speed': self.speed, 'follow': self.follow,
                'layout': self.stage.cfg.layout, 'on_end': self.stage.cfg.on_end}

    def dispatch(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise TypeError('Expected a JSON object.')
        with self._commands, self.stage.lock:
            return self._dispatch(payload)

    def _dispatch(self, payload: dict) -> dict:
        name = payload.get('command')
        stage = self.stage
        result = self.command(name, payload)  # page commands first: a page may also redefine a shared one
        if result is not None:
            return result
        if name == 'play':
            self.clock.toggle()
        elif name == 'pause':
            self.clock.paused = True
        elif name == 'restart':
            stage.restart()
        elif name == 'step':
            self.clock.request_step()
        elif name in ('prev', 'next'):
            stage.next_clip(-1 if name == 'prev' else 1)
        elif name in ('slower', 'faster'):
            self.clock.change_speed(-1 if name == 'slower' else 1)
        elif name == 'camera':
            self.camera_request = True
        elif name == 'follow':
            self.follow = not self.follow
        elif name == 'layout':
            stage.toggle_layout()
        elif name == 'onend':
            stage.cycle_on_end()
        elif name == 'settings':
            self._settings(payload)
        elif name == 'select':
            source = payload.get('source', stage.src_idx)
            if type(source) is not int or not 0 <= source < len(stage.sources):
                raise ValueError('Choose an available motion source.')
            clip = payload.get('clip', stage.sources[source].names[0])
            if clip not in stage.sources[source].names:
                raise ValueError('The selected clip is unavailable in this source.')
            stage.select(source, stage.sources[source].index(clip))
        elif name == 'visibility':
            if type(payload.get('visible')) is not bool:
                raise ValueError('visible must be a boolean.')
            self.actor(payload.get('agent') or payload.get('robot')).visible = payload['visible']
        elif name == 'remove':
            stage.remove(stage.actors.index(self.actor(payload.get('agent') or payload.get('robot'))))
        elif name == 'import':
            kind, reference = payload.get('kind'), payload.get('reference')
            if kind not in self.SUFFIXES or not isinstance(reference, str) or not reference.strip():
                raise ValueError('Choose a path to import.')
            self.busy = True
            try:
                self._remember(kind, reference.strip())
                return self.import_resource(kind, reference.strip(), payload)
            finally:
                self.busy = False
        else:
            raise ValueError(f'Unknown command: {name}')
        return {'ok': True}

    # ------------------------------------------------------------------ page hooks

    def command(self, name, payload: dict) -> dict | None:
        """A page-specific command (stage lock held); None to fall back to the shared commands."""
        return None

    def import_resource(self, kind: str, reference: str, payload: dict) -> dict:
        raise ValueError(f'Cannot import {kind}.')

    def apply_setting(self, key: str, value) -> None:
        """Apply one validated setting (after the whole change was validated)."""
        if key in ('speed', 'follow'):
            setattr(self, key, value)
        elif key in ('layout', 'on_end'):
            setattr(self.stage.cfg, key, value)

    # ------------------------------------------------------------------ helpers

    def actor(self, actor_id: str):
        for actor in self.stage.actors:
            if actor.id == actor_id:
                return actor
        raise ValueError(f'{self.NOUN} no longer exists. Refresh the selection.')

    def _settings(self, payload: dict) -> None:
        # Validate the entire change before applying any part of it.
        if set(payload) - {'command', *self.SETTINGS}:
            raise ValueError('Unknown playback setting.')
        for key, allowed in self.SETTINGS.items():
            if key not in payload:
                continue
            value = payload[key]
            if allowed is bool:
                if type(value) is not bool:
                    raise ValueError(f'{key} must be a boolean.')
            elif key == 'speed':
                if type(value) not in (int, float) or value not in allowed:
                    raise ValueError('Unsupported playback speed.')
            elif value not in allowed:
                raise ValueError(f'Invalid {key}.')
        for key in self.SETTINGS:
            if key in payload:
                self.apply_setting(key, payload[key])

    def _remember(self, kind: str, reference: str) -> None:
        path = local_path(reference)
        if path.exists():
            with self._dirs:
                self.last_dir[kind] = path.parent

    def native_picker(self, local: bool) -> bool:
        """Whether the page should use the native dialog: it opens on this machine's screen, so with ``auto`` only
        for a browser on this machine (``local``)."""
        return self.native is not None and (local or self.file_dialog == 'native')

    def files(self, path: str | None, kind: str, query: str = '', folder: bool = False) -> dict:
        """List a directory on this machine (no stage access: does not wait for a running command)."""
        if kind not in self.SUFFIXES:
            raise ValueError('Unknown file type.')
        query = query if isinstance(query, str) else ''
        if path:
            directory = local_path(path)
        else:
            with self._dirs:
                directory = self.last_dir[kind]
        if not directory.is_dir():
            raise ValueError('This directory does not exist. Choose its parent or enter another path.')
        entries = sorted(directory.iterdir(), key=lambda item: (not item.is_dir(), item.name.casefold()))
        entries = [item for item in entries if not item.name.startswith('.') and query.casefold() in item.name.casefold()
                   and (item.is_dir() or (not folder and item.suffix.lower() in self.SUFFIXES[kind]))]
        with self._dirs:  # only a directory that could be listed is opened next time
            self.last_dir[kind] = directory
        return {'path': str(directory), 'parent': str(directory.parent), 'total': len(entries),
                'entries': [{'name': item.name, 'path': str(item), 'directory': item.is_dir()} for item in entries[:MAX_FILE_ENTRIES]]}

    def pick(self, kind: str, folder: bool) -> str | None:
        if kind not in self.SUFFIXES or not self.native:
            raise ValueError('Native file picker is unavailable. Use the server file browser.')
        if not self._dialog_lock.acquire(blocking=False):
            raise ValueError('A file picker is already open.')
        try:
            with self._dirs:
                start = self.last_dir[kind]
            path = native_pick(self.native, f'{self.TITLE} · {kind}', start, folder,
                               ['*' + suffix for suffix in self.SUFFIXES[kind]])
            if path:
                with self._dirs:
                    self.last_dir[kind] = path if path.is_dir() else path.parent
            return str(path) if path else None
        finally:
            self._dialog_lock.release()
