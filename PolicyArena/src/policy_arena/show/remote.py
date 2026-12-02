"""The live show's page across the split (F3-b): served by the sim end, the robot drawn is the sim end's, everything
else comes from the compute end. No transport here (the ROS nodes: x2motion/ros2/src/x2u_show).

* ``ComputePage`` (compute end): the page without a browser. Its controller (``ShowController``) carries out the
  page's commands (``request``); ``snapshot`` (the page's state, 10 Hz), ``view`` (the reference and the root mark,
  every control step) and ``camera`` (the bridge's image with the overlay) go to the sim end.
* ``RemotePage`` (sim end): the show's page (show.html) on a ``RemoteView``: the sim world's robot with the compute
  end's reference as the ghost. Play / pause pause the sim end, follow / camera / ghost are the page's own, every
  other command goes to the compute end (``forward``). Without the compute end's snapshot for ``LOST_S`` the page
  says so (``split.compute``: ``disconnected``); the robot meanwhile stands at the origin (the sim end's loss).
"""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from aiohttp import web

from policy_arena.core.ui.control import StageController
from policy_arena.core.ui.dashboard import finite
from policy_arena.core.ui.webapp import WebApp
from policy_arena.show.calibration import CalibrationService
from policy_arena.show.link import default_x2u_python
from policy_arena.show.marks import RootMarks, root_mark
from policy_arena.show.recordings import save_recording
from policy_arena.show.session import SMOOTHING
from policy_arena.show.web import (
    MAX_EXTRA_BUFFER,
    PAGE,
    PERCEPTIONS,
    SCHEMA_VERSION,
    STATIC,
    VIDEO_SUFFIXES,
    ShowController,
    frame_show_view,
    ghost_on,
    release_memory,
    show_snapshot,
    stream_camera,
)

LOST_S = 1.0  # no snapshot of the compute end for this long: it is away
FILES = '_files'  # the request of the file browser


class ComputePage:
    """The compute end's half of the page."""

    def __init__(self, stage, bridge, lang: str = 'zh'):
        self.show, self.bridge = stage, bridge
        self.controller = ShowController(stage, bridge, lang, 'web')  # no desktop dialog on the compute end
        self.split = dict  # the transport's state for the snapshot (ComputeNode)

    def snapshot(self) -> dict:
        with self.show.lock:
            snap = show_snapshot(self.show, self.controller, self.bridge, {})
        snap['split'] = self.split()
        return snap

    def view(self) -> dict:
        """The reference pose, its display shift and the root mark (``ghost``: whether the page draws them)."""
        st = self.show
        with st.lock:
            a, s = st.agent, st.session
            ref = a.ref if a is not None else None
            shift = getattr(a, 'ghost_shift', None)
            mark = root_mark(st)
            return {'time': st.time, 'ghost': ghost_on(st, SimpleNamespace(ghost=True)),
                    'ghost_qpos': None if ref is None else np.array(ref.qpos[a.ref_index], dtype=np.float64),
                    'ghost_shift': None if shift is None else np.array(shift[:2], dtype=np.float64),
                    'mark': mark, 'resets': s.resets if s is not None else -1}

    def camera(self) -> tuple[int, bytes] | None:
        return self.bridge.camera()

    def request(self, text: str) -> dict:
        """One request of the page (JSON) -> ``{result, snapshot}``; ValueError / TypeError: refused (the message is
        shown on the page)."""
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise TypeError('Expected a JSON object.')
        if payload.get('command') == FILES:
            result = self.controller.files(payload.get('path'), payload.get('kind'), payload.get('query', ''),
                                           bool(payload.get('folder')))
        else:
            result = self.controller.dispatch(payload)
        return {'result': result, 'snapshot': self.snapshot()}


class ViewActor:
    """The sim end's robot as the display draws it (core/stage.py's actor interface)."""

    def __init__(self, robot):
        self.id, self.name, self.robot = 'robot', robot.name, robot
        self.data = robot.new_data()  # a copy of the sim world's pose, taken under its lock
        self.ref, self.ref_index, self.ghost, self.ghost_shift = None, 0, True, None
        self.visible, self.error, self.color = True, None, (0.55, 0.6, 0.68)


class RemoteView:
    """The page's stage on the sim end: ``pull`` copies the sim world's robot and the compute end's view in."""

    def __init__(self, sim):
        self.sim = sim
        self.lock = threading.RLock()
        self.version = 0
        self.actors: list[ViewActor] = []
        self.cfg = SimpleNamespace(layout='overlay', on_end='loop')
        self.time = 0.0  # the show's clock (the compute end's)
        self._view: tuple[dict, float] | None = None  # the compute end's last view and when it came
        self._world = None
        self._tick = None

    def offset(self, i: int) -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)

    def step(self) -> None:  # the sim end's loop steps the robot
        pass

    def receive(self, view: dict) -> None:
        # not under the stage lock: the page holds it while it builds the scene of another robot (a second or so),
        # and the transport's thread passing the view on also passes the commands to the robot
        self._view = (view, time.monotonic())

    def latest(self) -> dict | None:
        """The compute end's view unless it is older than ``LOST_S``."""
        got = self._view
        return got[0] if got is not None and time.monotonic() - got[1] < LOST_S else None

    def pull(self) -> float:
        """Stage lock held. The simulated time since the last pull."""
        sim = self.sim
        with sim.cond:
            w = sim.world
            if w is not self._world:  # the compute end connected
                self._world, self._tick = w, None
                if (w.robot if w is not None else None) is not (self.actors[0].robot if self.actors else None):
                    self.actors = [ViewActor(w.robot)] if w is not None else []  # another robot: the scene again
                    self.version += 1
            if w is None:
                return 0.0
            a = self.actors[0]
            a.data.qpos[:] = w.data.qpos
            tick, dt = sim.tick, w.act.decimation * w.robot.model.opt.timestep
        passed = 0.0 if self._tick is None or sim.paused else max(0, tick - self._tick) * dt
        self._tick = tick
        v = self.latest()
        q = v and v['ghost_qpos']
        if q is not None and len(q) == a.robot.model.nq:  # a policy switch may be under way
            a.ref = SimpleNamespace(qpos=q[None], T=1)
            a.ghost_shift = v['ghost_shift']
        else:
            a.ref, a.ghost_shift = None, None
        if v is not None:
            self.time = v['time']
        return passed


class SimClock:
    """The page's clock on the sim end: the sim end's loop steps the robot; play / pause pause the sim end."""

    speed, pending = 1.0, 0

    def __init__(self, view: RemoteView):
        self.view = view

    paused = property(lambda self: self.view.sim.paused, lambda self, value: self.view.sim.pause(bool(value)))

    def toggle(self) -> None:
        self.paused = not self.paused

    def request_step(self) -> None:
        raise ValueError('Not available in the live show.')

    change_speed = request_step

    def advance(self, wall: float) -> float:
        return self.view.pull()


class RemoteController(StageController):
    SUFFIXES: ClassVar[dict[str, tuple[str, ...]]] = {'video': VIDEO_SUFFIXES}
    TITLE = 'Live Show'
    SETTINGS = ShowController.SETTINGS
    LOCAL = ('play', 'pause', 'ghost', 'follow', 'camera')
    LOCAL_SETTINGS = ('follow', 'ghost')

    def __init__(self, view: RemoteView, forward, lang: str = 'zh'):
        super().__init__(view, lang, 'web', (1.0,))
        self.clock = SimClock(view)
        self.forward = forward  # forward(payload dict) -> {result, snapshot}; ValueError: refused
        self.on_snapshot = None  # the compute end's snapshot after a forwarded command
        self.ghost = True

    def dispatch(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise TypeError('Expected a JSON object.')
        name = payload.get('command')
        if name in self.LOCAL:
            return super().dispatch(payload)
        if name == 'settings':
            local = {k: payload[k] for k in self.LOCAL_SETTINGS if k in payload}
            rest = {k: v for k, v in payload.items() if k not in local}
            result = self._forward(rest) if len(rest) > 1 else {'ok': True}
            if local:
                super().dispatch({'command': 'settings', **local})
            return result
        result = self._forward(payload)
        if name in ('recenter', 'round_start'):
            self.camera_reset = True  # the robot is back at the origin: the view reset onto it
        elif name == 'policy':
            self.camera_request = True
        if name == 'round_start' and result and result.get('changed'):
            self.paused = False
        return result

    def _forward(self, payload: dict):
        answer = self.forward(payload)
        if self.on_snapshot is not None and answer.get('snapshot'):
            self.on_snapshot(answer['snapshot'])
        return answer.get('result')

    def command(self, name, payload: dict) -> dict | None:
        if name == 'ghost':
            self.ghost = not self.ghost
            return {'ok': True}
        return None

    def apply_setting(self, key: str, value) -> None:
        if key == 'ghost':
            self.ghost = value
        else:
            super().apply_setting(key, value)

    def files(self, path: str | None, kind: str, query: str = '', folder: bool = False) -> dict:
        """The compute end's files: it plays the video."""
        return self._forward({'command': FILES, 'path': path, 'kind': kind, 'query': query, 'folder': folder})


def waiting_snapshot() -> dict:
    """The page's state before the compute end was heard."""
    return {'schema_version': SCHEMA_VERSION, 'timestamp': time.time(), 'time': 0.0, 'playback': {},
            'agent': None, 'session': None, 'bridge': {}, 'cameras': [], 'perceptions': list(PERCEPTIONS),
            'policies': [], 'policy': None, 'history': {}, 'max_extra_buffer': MAX_EXTRA_BUFFER,
            'smoothing_levels': list(SMOOTHING), 'episodes': [], 'messages': [], 'events': [],
            'units': {'distance': 'm', 'angle': 'rad', 'timing': 'ms'}}


class RemotePage(WebApp):
    log_tag = 'show'
    banner = 'live show (sim end)'
    frame_on_change = True

    def __init__(self, sim, forward, host: str = '127.0.0.1', port: int = 8080, lang: str = 'zh', stats=None):
        self.sim = sim
        self.remote = RemoteView(sim)
        self.stats = stats or (dict)  # the transport's numbers for the snapshot (SimNode)
        self.controller = RemoteController(self.remote, forward, lang)
        self.controller.on_snapshot = self.receive_snapshot
        self._compute: dict | None = None
        self._compute_at: float | None = None
        self._camera: tuple[int, bytes] | None = None
        self.calibration = CalibrationService(host, default_x2u_python())
        super().__init__(self.remote, host, port, PAGE / 'show.html', STATIC, 'live-show-report.json',
                         'Live Show Scene')
        frame_show_view(self.view)
        self.root_marks = RootMarks(self.server)

    # ------------------------------------------------------------------ from the compute end (any thread)

    def receive_snapshot(self, snap: dict) -> None:
        with self._state_lock:
            self._compute, self._compute_at = snap, time.monotonic()

    def receive_view(self, view: dict) -> None:
        self.remote.receive(view)

    def receive_camera(self, image_id: int, data: bytes) -> None:
        self._camera = (image_id, data)

    def compute_status(self) -> str:
        """``connected`` | ``connecting`` (the compute end is there, the robot not driven yet) | ``disconnected``."""
        with self._state_lock:
            heard = self._compute_at
        if heard is None or time.monotonic() - heard >= LOST_S:
            return 'disconnected'
        return 'connected' if self.sim.session else 'connecting'

    # ------------------------------------------------------------------ the page

    @property
    def ghost(self) -> bool:
        v = self.remote.latest()
        return self.controller.ghost and v is not None and bool(v['ghost'])

    def decorate(self, rebuilt: bool) -> None:
        v = self.remote.latest()
        mark = v['mark'] if v is not None else None
        resets = v['resets'] if v is not None and v['resets'] >= 0 else None
        self.root_marks.draw(mark, resets, self.remote.time, rebuilt)
        if rebuilt:
            release_memory()

    def routes(self) -> list:
        return [web.get('/api/camera', self.camera_socket), web.post('/api/recordings', save_recording),
                web.post('/api/calibration', self.open_calibration)]

    async def open_calibration(self, _request):
        with self._state_lock:
            options = ((self._compute or {}).get('bridge') or {}).get('options') or {}
        return web.json_response(await self.calibration.ensure(self.port, options, remote=True))

    async def camera_socket(self, request):
        return await stream_camera(request, lambda: self._camera, lambda: self.stopped)

    def snapshot(self) -> dict:
        status = self.compute_status()
        with self._state_lock:
            snap = dict(self._compute or waiting_snapshot())
        c = self.controller
        snap['playback'] = {**snap.get('playback', {}), 'paused': self.sim.paused, 'follow': c.follow, 'ghost': c.ghost}
        snap['runtime'] = dict(self._runtime)
        snap['split'] = {**snap.get('split', {}), 'compute': status, **self.stats()}
        return finite(snap)

    def close(self):
        try:
            super().close()
        finally:
            self.calibration.close()
