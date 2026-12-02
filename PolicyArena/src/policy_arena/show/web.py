"""Live show web page: the shared web runtime (core/ui/webapp.py) and design (core/ui/static) around a show stage.

``GET /api/live`` streams ``snapshot()`` (schema 1); ``GET /api/camera`` is a binary WebSocket with the newest camera
image of the bridge (``bridge.CAMERA_HEAD`` + meta JSON + JPEG; the newest wins, a slow client skips images);
``POST /api/recordings`` saves a browser camera recording as an MP4;
``POST /api/calibration`` opens or starts the station calibration service;
``POST /api/command`` takes play / pause / restart (back to the stand), ``recenter`` (back to the stand at the centre
of the scene), ``rezero`` (re-zero the person's heading), ``round_start`` / ``round_stop`` (a round of the show: the
start and stop buttons; not with ``--trigger auto``),
``ghost`` / ``follow`` / ``camera``, ``cameras`` (list the webcams), ``bridge`` {source?, perception?,
root_translation?} (restart the bridge with these options), ``policy`` {path} (switch to one of the listed policies:
the snapshot's ``policies``; loaded while the show keeps running, then swapped in on its stand), settings {follow,
ghost, extra_buffer, smoothing, lookahead (frames; 0: the policy's whole window), latency_mode (legacy | preview)} and
the import of a video file (kind ``video``), and ``config`` (the control panel, ``livecfg``): {action: schema}
(the items and texts), {action: set, key, value} (a live item at once, a bridge item staged), {action: apply} (restart
the bridge with the staged items), {action: discard}, {action: save} (write config/live.yaml), {action: revert}
(back to the saved values) and {action: defaults} (the built-in ones). The snapshot has the values in
effect, the staged ones and the saved ones (snapshot key ``settings``: ``config`` is the page's own).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
from pathlib import Path
from typing import ClassVar

import numpy as np
from aiohttp import WSMsgType, web

from policy_arena import telemetry
from policy_arena.core.ui.control import StageController
from policy_arena.core.ui.dashboard import finite
from policy_arena.core.robot import release_memory  # noqa: F401  (re-exported: play, remote)
from policy_arena.core.ui.webapp import WebApp
from policy_arena.show import livecfg
from policy_arena.show.calibration import CalibrationService
from policy_arena.show.link import ROS_TOPIC, BridgeProcess, check_source
from policy_arena.show.marks import RootMarks
from policy_arena.show.recordings import save_recording
from policy_arena.show.session import LATENCY_MODES, SMOOTHING
from policy_arena.show.stage import ShowStage, find_policies

SCHEMA_VERSION = 1
PAGE = Path(__file__).parent / 'static'
STATIC = {name: PAGE / name for name in ('show.js', 'show.css')}
ASSETS = Path(__file__).resolve().parents[3] / 'assets'
VIDEO_SUFFIXES = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.m4v')
PERCEPTIONS = ('mediapipe', 'pear')
# The settings command's ranges are the control panel's (livecfg): a value it takes is one the panel can save. The
# lookahead is clamped to the policy's window anyway (ShowSession.K_policy), and 46 is the largest (SuperMimic's).
MAX_EXTRA_BUFFER = int(livecfg.BY_KEY['extra_buffer'].max)
MAX_LOOKAHEAD = int(livecfg.BY_KEY['lookahead'].max)
HISTORY_POINTS = 160
# "Reset view" for the show's one robot: close, nearly level and low (the shared framing is 3.2 m from 18 deg above,
# and its 0.8 m margin alone keeps a single robot ~2 m away), looking at the pelvis.
# The reset view: in front of the robot, looking at its middle (the stand is ~1.3 m tall) from about 1.3 m up.
SHOW_VIEW = {'view_distance': 1.8, 'view_margin': 0.3, 'view_look_height': 0.65, 'view_elevation_deg': 22.0}


def frame_show_view(view) -> None:
    for key, value in SHOW_VIEW.items():
        setattr(view, key, value)
UNAVAILABLE = {'step', 'prev', 'next', 'slower', 'faster', 'layout', 'onend', 'select', 'remove', 'visibility'}


def list_cameras(root: Path = Path('/sys/class/video4linux')) -> list[dict]:
    """The camera's ROS2 topic (x2u.camera.node), then the video capture devices (V4L2): one entry per camera (its
    first node; metadata nodes are skipped)."""
    out = [{'source': 'ros:' + ROS_TOPIC, 'name': 'ROS2', 'device': ROS_TOPIC}]
    for node in sorted(root.glob('video*'), key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 1 << 30):
        index = node.name[5:]
        if not index.isdigit():
            continue
        try:
            if (node / 'index').read_text().strip() not in ('', '0'):
                continue
            name = (node / 'name').read_text().strip()
        except OSError:
            name = node.name
        out.append({'source': f'webcam:{index}', 'name': name or node.name, 'device': f'/dev/{node.name}'})
    return out


def thin(values: list, count: int = HISTORY_POINTS) -> list:
    if len(values) <= count:
        return list(values)
    idx = np.unique(np.linspace(0, len(values) - 1, count).astype(int))
    return [values[i] for i in idx]


class ShowController(StageController):
    SUFFIXES: ClassVar[dict[str, tuple[str, ...]]] = {'video': VIDEO_SUFFIXES}
    TITLE = 'Live Show'
    SETTINGS: ClassVar[dict[str, object]] = {'follow': bool, 'ghost': bool, 'extra_buffer': tuple(range(MAX_EXTRA_BUFFER + 1)),
                                             'smoothing': SMOOTHING, 'lookahead': tuple(range(MAX_LOOKAHEAD + 1)),
                                             'latency_mode': LATENCY_MODES}

    def __init__(self, stage: ShowStage, bridge: BridgeProcess, lang: str = 'zh', file_dialog: str = 'auto'):
        super().__init__(stage, lang, file_dialog, (1.0,))
        self.show = stage
        self.bridge = bridge
        self.ghost = True
        self.cameras = list_cameras()
        self.policies = self.find_policies()
        self.staged: dict = {}  # bridge items changed on the page, for the next restart (``pending`` is the clock's step count)
        self._saved: tuple[float, dict] | None = None  # (file mtime, values)

    def find_policies(self, roots: tuple[Path, ...] = (ASSETS,)) -> list[dict]:
        """The policies the page offers: those whose robot plays the stream (the running robot's tracked joints),
        and the running one."""
        a = self.show.agent
        if a is None:
            return []
        r = a.robot
        found = find_policies(list(roots), [n for n in r.joint_names if n not in r.untracked_joints])
        if self.current_policy(found) is None and self.show.policy_path is not None:
            found.insert(0, {'path': str(self.show.policy_path), 'name': a.name, 'robot': r.name})
        return found

    def current_policy(self, policies: list[dict] | None = None) -> str | None:
        """The listed path of the running policy (a model file picks its directory)."""
        p = self.show.policy_path
        if p is None:
            return None
        paths = {item['path'] for item in (self.policies if policies is None else policies)}
        return next((str(c) for c in (p, p.parent) if str(c) in paths), None)

    def dispatch(self, payload: dict) -> dict:
        if isinstance(payload, dict) and payload.get('command') == 'policy':
            return self.switch_policy(payload.get('path'))
        return super().dispatch(payload)

    # ------------------------------------------------------------------ control panel (livecfg)

    def config_values(self) -> dict:
        """The values in effect: the bridge's options and the session's settings."""
        return livecfg.current(self.bridge.options, self.show.cfg.show, self.show.policy_path)

    def saved_values(self) -> dict:
        path = livecfg.CONFIG_PATH
        mtime = path.stat().st_mtime if path.is_file() else 0.0
        if self._saved is None or self._saved[0] != mtime:
            self._saved = (mtime, livecfg.load(path))
        return self._saved[1]

    def config_state(self) -> dict:
        values = self.config_values()
        return {'values': {k: v for k, v in values.items() if k != 'policy'}, 'pending': dict(self.staged),
                'saved': {k: v for k, v in self.saved_values().items() if k != 'policy'},
                'restarting': bool(getattr(self.bridge, 'busy', False)), 'path': str(livecfg.CONFIG_PATH)}

    def _config_set(self, key, value) -> None:
        item = livecfg.BY_KEY.get(key) if isinstance(key, str) else None
        if item is None or not item.panel:
            raise ValueError(f'Unknown setting: {key}')
        value = item.check(value)
        if item.apply == 'bridge':
            if value == self.config_values()[key]:
                self.staged.pop(key, None)
            else:
                self.staged[key] = value
            return
        changes = livecfg.show_kwargs({key: value})
        if self.show.session is not None:
            self.show.session.configure(**changes)
        else:
            for field, v in changes.items():
                setattr(self.show.cfg.show, field, v)

    def _config_apply(self) -> None:
        if not self.staged:
            return
        if self.bridge.busy:
            raise ValueError('The retargeting process is restarting; try again when it runs.')
        changes = livecfg.bridge_kwargs(self.staged)
        trigger = self.staged.get('trigger')
        if trigger is not None:
            if self.show.session is not None:
                self.show.session.set_trigger(trigger)
            else:
                self.show.cfg.show.trigger = trigger
            if trigger == 'zone' and not self.bridge.options.zone_file:
                changes['zone_file'] = 'default'  # the standing zone that starts the rounds
        self.staged.clear()
        self.bridge.restart(self.bridge.with_options(**changes))
        self.show.log('settings applied: the retargeting process restarts', 'info')

    def _config_target(self, target: dict) -> None:
        """Bring every panel item to ``target``: live ones at once, bridge ones staged."""
        values = self.config_values()
        self.staged.clear()
        for item in livecfg.ITEMS:
            if item.panel and target.get(item.key, item.default) != values[item.key]:
                self._config_set(item.key, target.get(item.key, item.default))

    def config(self, payload: dict) -> dict:
        action = payload.get('action')
        if action == 'schema':
            return {'ok': True, 'schema': livecfg.schema(), 'state': self.config_state()}
        if action == 'set':
            self._config_set(payload.get('key'), payload.get('value'))
        elif action == 'apply':
            self._config_apply()
        elif action == 'discard':
            self.staged.clear()
        elif action == 'save':
            values = {**self.config_values(), **self.staged}
            path = livecfg.save(values)
            self._saved = None
            self.show.log(f'settings saved: {path}', 'info')
        elif action == 'revert':
            self._config_target(self.saved_values())
        elif action == 'defaults':
            self._config_target(livecfg.defaults())
        else:
            raise ValueError('Unknown config action.')
        return {'ok': True, 'state': self.config_state()}

    def switch_policy(self, path) -> dict:
        if not isinstance(path, str) or path not in {item['path'] for item in self.policies}:
            raise ValueError('Choose one of the listed policies.')
        if path == self.current_policy():
            return {'ok': True, 'message': self.show.agent.name if self.show.agent else ''}
        with self._commands:
            if self.busy:
                raise ValueError('Still loading the previous request.')
            self.busy = True
            try:
                agent = self.show.load_policy(path)  # outside the stage lock: the show keeps running meanwhile
                self.show.switch_policy(path, agent)
            except Exception as e:
                self.show.log(f'switching to {Path(path).name} failed: {type(e).__name__}: {e}', 'error')
                raise ValueError(f'{Path(path).name}: {e}') from e
            finally:
                self.busy = False
        self.camera_request = True
        return {'ok': True, 'message': agent.name}

    def playback(self) -> dict:
        session = self.show.session
        return {'paused': self.paused, 'follow': self.follow, 'ghost': self.ghost,
                'extra_buffer': session.cfg.extra_buffer if session else 0, 'smoothing': session.cfg.smoothing if session else 0,
                'lookahead': session.K if session else 0,
                'latency_mode': session.cfg.latency_mode if session else self.show.cfg.show.latency_mode}

    def command(self, name, payload: dict) -> dict | None:
        if name in UNAVAILABLE:
            raise ValueError('Not available in the live show.')
        if name == 'ghost':
            self.ghost = not self.ghost
        elif name == 'play':
            self.clock.toggle()
        elif name == 'recenter':  # the robot back to its start, then the view reset onto it
            self.show.recenter()
            self.camera_reset = True
        elif name == 'rezero':
            self.bridge.command('rezero_heading')
            return {'ok': True, 'message': 'rezero'}
        elif name in ('round_start', 'round_stop'):
            session = self.show.session
            if session is None or session.cfg.trigger == 'auto':
                raise ValueError('Rounds are off (--trigger auto).')
            done = self.show.round_start() if name == 'round_start' else self.show.round_stop()
            if done and name == 'round_start':
                self.camera_reset = True  # the robot is back at the origin, as after recenter
                self.paused = False
            return {'ok': True, 'message': session.round, 'changed': done}
        elif name == 'config':
            return self.config(payload)
        elif name == 'cameras':
            self.cameras = list_cameras()
            return {'ok': True, 'cameras': self.cameras}
        elif name == 'bridge':
            changes = {}
            if 'source' in payload:
                changes['source'] = check_source(payload['source'] if isinstance(payload['source'], str) else '')
            if 'perception' in payload:
                if payload['perception'] not in PERCEPTIONS:
                    raise ValueError('The perception backend must be mediapipe or pear.')
                changes['perception'] = payload['perception']
            if 'root_translation' in payload:
                if type(payload['root_translation']) is not bool:
                    raise ValueError('root_translation must be a boolean.')
                changes['root_translation'] = payload['root_translation']
            self.bridge.restart(self.bridge.with_options(**changes))
            return {'ok': True, 'message': self.bridge.options.source}
        elif name == 'settings':
            if 'extra_buffer' in payload and type(payload['extra_buffer']) is not int:
                raise ValueError('extra_buffer must be a whole number of frames.')
            if 'smoothing' in payload and type(payload['smoothing']) not in (int, float):
                raise ValueError('smoothing must be a number of frames.')
            if 'lookahead' in payload and type(payload['lookahead']) is not int:
                raise ValueError('lookahead must be a whole number of frames.')
            return None
        else:
            return None
        return {'ok': True}

    def apply_setting(self, key: str, value) -> None:
        if key == 'ghost':
            self.ghost = value
        elif key == 'lookahead':
            if self.show.session is not None:
                self.show.session.set_lookahead(None if value == 0 else int(value))
        elif key == 'latency_mode':
            if self.show.session is not None:
                self.show.session.set_latency_mode(value)
        elif key in ('extra_buffer', 'smoothing'):
            if self.show.session is not None:
                setattr(self.show.session.cfg, key, int(value) if key == 'extra_buffer' else float(value))
        else:
            super().apply_setting(key, value)

    def import_resource(self, kind: str, reference: str, payload: dict) -> dict:
        source = check_source('video:' + reference)
        self.bridge.restart(self.bridge.with_options(source=source))
        return {'ok': True, 'message': Path(source[6:]).name}


def ghost_on(stage: ShowStage, controller: ShowController) -> bool:
    """Whether the page draws the reference: switched on and the robot following (or just fallen)."""
    s = stage.session
    return controller.ghost and s is not None and s.mode in ('entering', 'live', 'fallen')


def show_snapshot(st: ShowStage, controller: ShowController, bridge: BridgeProcess, runtime: dict) -> dict:
    """The page's state (schema 1; stage lock held)."""
    s = st.session
    a = st.agent
    history = {}
    if s is not None:
        h = s.history
        history = {key: thin(list(values)) for key, values in h.items()}
    return finite({
        'schema_version': SCHEMA_VERSION, 'timestamp': time.time(), 'time': st.time,
        'playback': controller.playback(), 'runtime': dict(runtime),
        'agent': telemetry.agent_snapshot(a) if a is not None else None,
        'session': s.snapshot() if s is not None else None,
        'bridge': bridge.snapshot(), 'cameras': controller.cameras, 'perceptions': list(PERCEPTIONS),
        'policies': controller.policies, 'policy': controller.current_policy(), 'settings': controller.config_state(),
        'history': history, 'max_extra_buffer': MAX_EXTRA_BUFFER, 'smoothing_levels': list(SMOOTHING),
        'episodes': list(reversed(st.episodes[-30:])), 'messages': list(st.messages[-20:]), 'events': list(st.events),
        'units': {'distance': 'm', 'angle': 'rad', 'timing': 'ms'},
    })


async def stream_camera(request, camera, stopped):
    """``/api/camera``: the newest image of ``camera()`` (``(id, bytes)`` or None) whenever it changes."""
    socket = web.WebSocketResponse(heartbeat=15, max_msg_size=4096)
    await socket.prepare(request)
    last = None
    try:
        while not socket.closed and not stopped():
            image = camera()
            if image is not None and image[0] != last:
                last = image[0]
                await socket.send_bytes(image[1])
            try:
                message = await socket.receive(timeout=1 / 60)
                if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                    break
            except asyncio.TimeoutError:
                pass
    finally:
        await socket.close()
    return socket


class ShowWeb(WebApp):
    log_tag = 'show'
    banner = 'live show'
    frame_on_change = True

    def __init__(self, stage: ShowStage, bridge: BridgeProcess, host: str = '127.0.0.1', port: int = 8080, lang: str = 'zh',
                 file_dialog: str = 'auto'):
        self.show = stage
        self.bridge = bridge
        self.calibration = CalibrationService(host, bridge.python)
        self.controller = ShowController(stage, bridge, lang, file_dialog)
        super().__init__(stage, host, port, PAGE / 'show.html', STATIC, 'live-show-report.json', 'Live Show Scene')
        frame_show_view(self.view)
        self.root_marks = RootMarks(self.server)

    def decorate(self, rebuilt: bool) -> None:
        self.root_marks.update(self.show, rebuilt)
        if rebuilt:
            release_memory()

    @property
    def ghost(self) -> bool:
        return ghost_on(self.show, self.controller)

    def routes(self) -> list:
        return [web.get('/api/camera', self.camera_socket), web.post('/api/recordings', save_recording),
                web.post('/api/calibration', self.open_calibration)]

    async def open_calibration(self, _request):
        return web.json_response(await self.calibration.ensure(self.port, asdict(self.bridge.options)))

    async def camera_socket(self, request):
        return await stream_camera(request, self.bridge.camera, lambda: self.stopped)

    def snapshot(self) -> dict:
        return show_snapshot(self.show, self.controller, self.bridge, self._runtime)

    def close(self):
        try:
            self.bridge.stop()
        finally:
            try:
                super().close()
            finally:
                self.calibration.close()
