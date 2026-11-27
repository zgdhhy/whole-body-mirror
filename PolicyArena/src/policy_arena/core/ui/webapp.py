"""Web runtime shared by the dashboards: an internal viser scene of a stage, the same-origin dashboard server and the
loop that paces the stage, poses the scene and refreshes the state snapshot.

Subclasses set ``controller`` (a ``StageController``) before calling ``__init__`` of this class and implement
``snapshot()``; ``ghost`` says whether reference ghosts are drawn.
"""
from __future__ import annotations

import signal
import threading
import time
from pathlib import Path

import viser

from policy_arena.core.stage import Stage
from policy_arena.core.ui.dashboard import DashboardServer
from policy_arena.core.ui.scene import SceneView

FRAME_RATE = 30.0
STATE_PERIOD = .25  # seconds between state snapshots (the live socket sends at 4 Hz)


class WebApp:
    log_tag = 'web'
    banner = 'dashboard'
    frame_on_change = False  # move the browser cameras to frame the actors whenever the set of actors changes

    def __init__(self, stage: Stage, host: str, port: int, page: Path, static: dict[str, Path], report_name: str,
                 label: str):
        self.stage = stage
        self.stopped = False
        self._closed = False
        self._state_lock = threading.Lock()
        self._refresh_lock = threading.Lock()
        self._runtime = {'realtime_factor': None, 'render_hz': None, 'update_hz': round(1 / STATE_PERIOD), 'busy': False}
        self._snapshot = {}
        # Viser is an internal scene service. The public dashboard proxies both
        # HTTP and binary WebSocket traffic, so remote users forward just one port.
        self.server = viser.ViserServer(host='127.0.0.1', port=0, label=label, verbose=False)
        self.server.gui.configure_theme(show_logo=False, show_share_button=False)
        try:
            self.view = SceneView(self.server, stage)
            self.refresh_state()
            self.http = DashboardServer(self, host, port, page, static, report_name, self.routes())
            self.port = self.http.port
        except Exception:
            self.server.stop()
            raise

    # ------------------------------------------------------------------ hooks

    @property
    def ghost(self) -> bool:
        return False

    def decorate(self, rebuilt: bool) -> None:
        """Extra scene elements of a page, after the scene was posed (stage lock held; ``rebuilt``: it was rebuilt)."""

    def routes(self) -> list:
        """Extra aiohttp routes of the page (served next to the shared API)."""
        return []

    def snapshot(self) -> dict:
        """The page's state (stage lock held); ``runtime`` and ``config`` are added here."""
        raise NotImplementedError

    def config(self) -> dict:
        return {'lang': self.controller.lang, 'native_picker': self.controller.native is not None}

    # ------------------------------------------------------------------ state

    def state(self) -> dict:
        with self._state_lock:
            state = self._snapshot
        return {**state, 'runtime': {**state.get('runtime', {}), 'busy': self.controller.busy}}

    def refresh_state(self):
        with self._refresh_lock:
            with self.stage.lock:
                value = self.snapshot()
            value['config'] = self.config()
            with self._state_lock:
                self._snapshot = value

    def command(self, name: str):
        return self.controller.dispatch({'command': name})

    # ------------------------------------------------------------------ lifecycle

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.stopped = True
        if hasattr(self, 'http'):
            self.http.stop()
        self.server.stop()

    def run(self):
        # The CLI's foreground process owns the simulation and both web services.
        # Closing its terminal must end the complete session.
        previous_handlers = {}

        def request_stop(_signum, _frame):
            self.stopped = True

        if threading.current_thread() is threading.main_thread():
            signals = [signal.SIGINT, signal.SIGTERM]
            if hasattr(signal, 'SIGHUP'):
                signals.append(signal.SIGHUP)
            for signum in signals:
                previous_handlers[signum] = signal.signal(signum, request_stop)
        print(f'[{self.log_tag}] {self.banner} on http://localhost:{self.port}', flush=True)
        last = time.perf_counter()
        state_at, runtime_at = 0., last
        simulated, render_frames = 0., 0
        try:
            while not self.stopped:
                now = time.perf_counter()
                elapsed, last = now - last, now
                control = self.controller
                with self.stage.lock:
                    simulated += control.clock.advance(elapsed)
                    if control.camera_reset:  # the robot is back at the origin: the scene as at the start
                        self.view.reset_follow()
                        control.camera_reset, control.camera_request = False, True
                    rebuilt = self.view.refresh(self.ghost, control.follow, min(elapsed, .1))
                    self.decorate(rebuilt)
                    if rebuilt and self.frame_on_change:
                        control.camera_request = True  # the actors changed: frame them
                    view = self.view.best_view() if control.camera_request else None
                    control.camera_request = False
                if view is not None:
                    self.view.apply_view(*view)
                render_frames += 1
                if now - runtime_at >= 1:
                    duration = now - runtime_at
                    self._runtime.update(realtime_factor=simulated / duration, render_hz=render_frames / duration)
                    simulated, render_frames, runtime_at = 0., 0, now
                if now - state_at >= STATE_PERIOD:
                    self.refresh_state()
                    state_at = now
                rest = 1 / FRAME_RATE - (time.perf_counter() - now)
                if rest > 0:
                    time.sleep(rest)
        except KeyboardInterrupt:
            pass
        finally:
            try:
                self.close()
            finally:
                for signum, handler in previous_handlers.items():
                    signal.signal(signum, handler)
