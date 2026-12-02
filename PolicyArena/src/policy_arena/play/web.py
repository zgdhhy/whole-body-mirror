"""The play page: the shared web runtime (core/ui/webapp.py) around a play stage.

``GET /api/live`` streams ``snapshot()`` (4 Hz); ``GET /api/camera`` the bridge's camera images (as the show);
``GET /api/play/view`` (WebSocket, 25 Hz) the robot's outline on the wall for the page's wall view;
``POST /api/recordings`` saves a browser camera recording as an MP4 (as the show); ``POST /api/play/recordings`` the same, named
by the recording's start time (a game's automatic recording; ``clip``: the page's id of it, a retry saves it once);
Images: ``/api/play/hole/{level}/{name}.png`` (a hole's wall), ``/api/play/result/{n}.png`` (a wall's score: the
robot's silhouette, hits red), ``/api/play/capture/{i}/camera.jpg`` and ``/api/play/capture/{i}/pose.png?dilate=cm``
(a captured frame, its hole).
``POST /api/command``: play, recenter, camera, cameras, bridge {source?, perception?}, settings {follow, ghost},
frame {y, side?, ms?} (where the robot's middle goes in the scene, 0.05-0.9 of its height from the top; side:
seen from behind it (back) or from in front (front); ms: the camera goes there over this long, round the robot), game_start {kind: match, hole? | level, count, speed} | {kind: ranked, player}, game_stop,
ranked_set {holes, speed} (the ranked set; a changed set starts a new board), capture_start, capture_stop, capture_discard,
capture_save {items: [{index, level, dilate_cm}]}, hole_delete {id}, hole_level {id, level}, holes_refresh,
mocap_start (a warm-up, or resume a paused one) / mocap_pause / mocap_stop (the page's 热身: the robot follows the
person for a while, seen from in front).
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar

import numpy as np
from aiohttp import WSMsgType, web

from policy_arena.core.ui.control import StageController
from policy_arena.core.ui.dashboard import finite
from policy_arena.core.ui.webapp import WebApp
from policy_arena.play import silhouette as sil
from policy_arena.play.game import FORWARD_YAW, figure_from_qpos
from policy_arena.play.holes import LEVELS, png_bytes
from policy_arena.play.scene import WallView
from policy_arena.play.stage import PlayStage
from policy_arena.show.link import BridgeProcess, check_source
from policy_arena.show.recordings import save_recording
from policy_arena.show.web import PERCEPTIONS, list_cameras, release_memory, stream_camera

SCHEMA_VERSION = 5  # 2: rounds (session.round) and the standing zone; 3: the mocap mode; 4: ranked rounds and
# reports, camera moves; 5: warm-up rounds, the view's side; the page checks it
CAMERA_MOVE_MAX_MS = 3000
PAGE = Path(__file__).parent / 'static'
STATIC = {name: PAGE / name for name in ('play.js', 'play.css')}
MAX_DILATE_CM = 20.0
# The view from behind the robot: the camera this far behind it and this high; the robot's middle (this high) is put
# where the page asks (``frame``: a fraction of the scene's height from its top, the middle of what the floating
# panel leaves free), by pitching the camera only.
VIEW_BACK_M = 3.4
VIEW_HEIGHT_M = 1.9
ROBOT_MIDDLE_M = 0.7
ROBOT_HEIGHT_M = 1.4  # with some room above the head
ROBOT_FILL = 0.8  # at most this much of the free height (a low window: the camera backs off along its line)
DEFAULT_FOV = math.radians(75.0)  # viser's (three.js) default vertical field of view
# The view from in front of the robot (it faces the person; the warm-up, an open panel): a little above its middle,
# far enough back that the whole robot (arms out) takes about FRONT_FILL of the free height and of the width.
FRONT_EYE_M = 1.05
FRONT_WIDTH_M = 1.7  # arms spread
FRONT_FILL = 0.72
FRONT_MIN_BACK_M = 1.6


class PlayController(StageController):
    TITLE = 'Wall Game'
    SETTINGS: ClassVar[dict[str, object]] = {'follow': bool, 'ghost': bool}

    def __init__(self, stage: PlayStage, bridge: BridgeProcess):
        super().__init__(stage, 'zh', 'web', (1.0,))
        self.play = stage
        self.bridge = bridge
        self.ghost = False
        self.cameras = list_cameras()
        self.frame_y = 0.5  # where the robot's middle goes in the scene (fraction of its height from the top)
        self.frame_ms = 0  # the next camera move takes this long (0: at once)
        self.side = 'back'  # the view from behind the robot (back) or from in front of it (front)

    def playback(self) -> dict:
        return {'paused': self.paused, 'follow': self.follow, 'ghost': self.ghost}

    def apply_setting(self, key: str, value) -> None:
        if key == 'ghost':
            self.ghost = value
        else:
            super().apply_setting(key, value)

    def command(self, name, payload: dict) -> dict | None:
        st = self.play
        if name == 'play':
            self.clock.toggle()
        elif name == 'recenter':  # the robot back at the origin, the follow offset dropped, then the view onto it
            st.recenter()
            self.camera_reset = True
        elif name == 'cameras':
            self.cameras = list_cameras()
            return {'ok': True, 'cameras': self.cameras}
        elif name == 'bridge':
            changes = {}
            if 'source' in payload:
                changes['source'] = check_source(payload['source'] if isinstance(payload['source'], str) else '')
            if 'perception' in payload:
                if payload['perception'] not in PERCEPTIONS:
                    raise ValueError('姿态估计只能是 MediaPipe 或 PEAR。')
                changes['perception'] = payload['perception']
            self.bridge.restart(self.bridge.with_options(**changes))
            return {'ok': True, 'message': self.bridge.options.source}
        elif name == 'game_start':
            if st.capture.state == 'recording':
                raise ValueError('请先停止采集。')
            st.game.start(st.holes, hole=payload.get('hole') or None, level=payload.get('level'),
                          count=payload.get('count', 5), speed=payload.get('speed', 'normal'),
                          kind=payload.get('kind', 'match'), player=payload.get('player'))
            self.paused = False
            self.camera_request = True
        elif name == 'game_stop':
            st.game.stop()
        elif name == 'mocap_start':
            st.mocap_start()
            self.paused = False
        elif name == 'mocap_pause':
            st.mocap_pause()
        elif name == 'mocap_stop':
            st.mocap_stop()
        elif name == 'mocap_auto':  # the warm-up's auto start: the page's switch on and the warm-up page shown
            st.set_mocap_auto(bool(payload.get('on')))
        elif name == 'capture_start':
            if st.game.state == 'running':
                st.game.stop()
            st.capture.start()
            self.paused = False
            self.camera_request = True
        elif name == 'capture_stop':
            st.capture.stop()
        elif name == 'capture_discard':
            st.capture.discard()
        elif name == 'capture_save':
            return self.capture_save(payload.get('items'))
        elif name in ('hole_delete', 'hole_level') and st.game.uses(payload.get('id')):
            raise ValueError('这个空隙还在正在进行的这一局里，结束本局后再删除或改等级。')
        elif name == 'hole_delete':
            st.holes.delete(payload.get('id'))
        elif name == 'hole_level':
            return {'ok': True, 'id': st.holes.set_level(payload.get('id'), payload.get('level'))}
        elif name == 'holes_refresh':
            st.holes.refresh()
        elif name == 'frame':
            y = payload.get('y')
            if type(y) not in (int, float) or not 0.05 <= y <= 0.9:
                raise ValueError('画面位置要在 0.05 到 0.9 之间。')
            side = payload.get('side', 'back')
            if side not in ('back', 'front'):
                raise ValueError('视角只能是背面或正面。')
            self.side = side
            ms = payload.get('ms', 0)
            if type(ms) not in (int, float) or not 0 <= ms <= CAMERA_MOVE_MAX_MS:
                raise ValueError(f'运镜时长要在 0 到 {CAMERA_MOVE_MAX_MS} ms 之间。')
            self.frame_y = float(y)
            self.frame_ms = float(ms)
            self.camera_request = True
        elif name == 'ranked_set':
            if st.game.state == 'running' and (st.game.mode or {}).get('kind') == 'ranked':
                raise ValueError('排位进行中，结束后再改排位关卡。')
            return {'ok': True, 'ranked': st.holes.set_ranked(payload.get('holes'), payload.get('speed', 'normal'))}
        elif name in ('step', 'prev', 'next', 'slower', 'faster', 'layout', 'onend', 'select', 'remove', 'visibility',
                      'import'):
            raise ValueError('这个页面不支持该操作。')
        else:
            return None
        return {'ok': True}

    def capture_save(self, items) -> dict:
        st = self.play
        if not isinstance(items, list) or not items:
            raise ValueError('请先选中要保存的帧。')
        checked = []
        for item in items:
            if not isinstance(item, dict):
                raise TypeError('候选格式不对。')
            index = st.capture.check(item.get('index'))
            if item.get('level') not in LEVELS:
                raise ValueError('请给每一帧选择等级。')
            cm = item.get('dilate_cm')
            if type(cm) not in (int, float) or not 0 <= cm <= MAX_DILATE_CM:
                raise ValueError(f'膨胀量要在 0 到 {MAX_DILATE_CM:g} cm 之间。')
            checked.append((index, item['level'], float(cm)))
        robot = st.agent.robot
        stamp = time.strftime('%Y%m%d-%H%M%S', time.localtime(st.capture.started_wall or time.time()))
        saved = []
        for index, level, cm in checked:
            qpos = st.capture.qpos[index]
            figure = figure_from_qpos(st.silhouette, robot, qpos)
            saved.append(st.holes.save(level, sil.canonical_qpos(robot, qpos), figure, cm, robot.name,
                                       name=f'pose-{stamp}-{index:04d}'))
        st.log(f'saved {len(saved)} hole(s): {", ".join(saved)}', 'info')
        return {'ok': True, 'saved': saved}


def play_snapshot(st: PlayStage, controller: PlayController, bridge: BridgeProcess, runtime: dict) -> dict:
    s = st.session
    return finite({
        'schema_version': SCHEMA_VERSION, 'timestamp': time.time(), 'time': st.time,
        'playback': controller.playback(), 'runtime': dict(runtime),
        'agent': {'name': st.agent.name, 'error': st.agent.error} if st.agent else None,
        'session': {'mode': s.mode, 'lost': s.lost and s.mode in ('entering', 'live'), 'falls': s.falls,
                    'delay_ms': s.delay_ms, 'round': s.round} if s else None,
        'bridge': bridge.snapshot(), 'cameras': controller.cameras, 'perceptions': list(PERCEPTIONS),
        'game': st.game.snapshot(), 'game_serial': st.game.games, 'capture': st.capture.snapshot(),
        'mocap': st.mocap_snapshot(), 'knocked': st.knocked, 'held': held_kind(st),
        'holes': st.holes.items, 'levels': list(LEVELS), 'holes_dir': str(st.holes.root),
        'ranked': ranked_snapshot(st),
        'wall': {'rows': sil.ROWS, 'cols': sil.COLS, 'res': sil.RES}, 'max_dilate_cm': MAX_DILATE_CM,
        'events': list(st.events[-12:]),
    })


# The page's camera recordings, one folder per page under recordings/ (``kind``: the page that recorded it).
RECORDING_FOLDERS = {'mocap': '热身', 'game': '游玩', 'capture': '采集'}
CLIP = re.compile(r'^[A-Za-z0-9_-]{1,64}$')  # the page's id of a recording (its retries send the same)
CLIPS_KEPT = 200
_clips: OrderedDict[str, dict] = OrderedDict()  # clip id -> the saved recording's response (the newest last)
_clips_saving: set[str] = set()


async def save_game_recording(request: web.Request) -> web.Response:
    """A camera recording of one of the page's three pages (``kind``: mocap | game | capture): converted to MP4 as the
    show's (recordings/), then moved into that page's folder (recordings/热身, 游玩, 采集) and named by its start time,
    local (``2026-11-26_10-42-13.mp4``; ``-2``, ``-3`` ... when taken). ``clip`` (optional): the page's id of the
    recording; a retry of one saved already (the response lost) answers with that file instead of saving it again."""
    folder = RECORDING_FOLDERS.get(request.query.get('kind', 'game'))
    if folder is None:
        return web.json_response({'ok': False, 'error': 'kind: mocap | game | capture'}, status=400)
    clip = request.query.get('clip')
    if clip is not None and not CLIP.match(clip):
        return web.json_response({'ok': False, 'error': 'clip: 1-64 of A-Z a-z 0-9 _ -'}, status=400)
    if clip is not None:
        known = _clips.get(clip)
        if known is not None and Path(known['path']).is_file():
            _clips.move_to_end(clip)
            return web.json_response(known)
        if clip in _clips_saving:
            return web.json_response({'ok': False, 'error': '这段录像正在保存，稍后再试。'}, status=409)
        _clips_saving.add(clip)
    try:
        saved = json.loads((await save_recording(request)).text)
        source = Path(saved['path'])
        started = datetime.strptime(request.query['started'], '%Y-%m-%dT%H:%M:%S.%fZ').replace(tzinfo=timezone.utc).astimezone()
        stem = started.strftime('%Y-%m-%d_%H-%M-%S')
        directory = source.parent / folder
        directory.mkdir(parents=True, exist_ok=True)
        target, n = directory / (stem + '.mp4'), 2
        while target.exists():
            target, n = directory / f'{stem}-{n}.mp4', n + 1
        source.replace(target)
        result = {'ok': True, 'name': target.name, 'folder': folder, 'path': str(target)}
        if clip is not None:
            _clips[clip] = result
            _clips.move_to_end(clip)
            while len(_clips) > CLIPS_KEPT:
                _clips.popitem(last=False)
        return web.json_response(result)
    finally:
        _clips_saving.discard(clip)


def held_kind(st: PlayStage) -> str | None:
    """The retargeting cut after a wall, and why (the page's hint): clean | graze | shatter, None when following."""
    if not st.held:
        return None
    w = st.game.wall or {}
    return 'shatter' if w.get('shattered') else 'graze' if w.get('pushed') else 'clean'


def ranked_snapshot(st: PlayStage) -> dict:
    """The ranked set and its board (two small files, read with every snapshot)."""
    ranked = st.holes.ranked()
    return {**ranked, 'board': st.holes.board(ranked['sig'], 10, ranked['legacy'])}


def orbit(start: np.ndarray, end: np.ndarray, pivot: np.ndarray, k: float) -> np.ndarray:
    """A point ``k`` of the way from ``start`` to ``end`` round a vertical axis through ``pivot`` (xy): bearing (the
    shorter way; half a circle turns counter-clockwise), distance and height interpolated."""
    a, b = start[:2] - pivot, end[:2] - pivot
    ra, rb = float(np.hypot(*a)), float(np.hypot(*b))
    if ra < 1e-6 or rb < 1e-6:
        return start + (end - start) * k
    ta, tb = math.atan2(a[1], a[0]), math.atan2(b[1], b[0])
    turn = (tb - ta + math.pi) % (2 * math.pi) - math.pi
    if abs(abs(turn) - math.pi) < 1e-3:
        turn = math.pi
    t, r = ta + turn * k, ra + (rb - ra) * k
    return np.array([pivot[0] + r * math.cos(t), pivot[1] + r * math.sin(t), start[2] + (end[2] - start[2]) * k])


def ease(t: float) -> float:
    """Ease in and out (sine): a gentle start and stop, no sharp speed-up in the middle (the camera's half turn)."""
    return 0.5 - 0.5 * math.cos(math.pi * t)


def png_response(data: bytes) -> web.Response:
    return web.Response(body=data, content_type='image/png', headers={'Cache-Control': 'no-cache'})


class PlayWeb(WebApp):
    log_tag = 'play'
    banner = 'wall game'
    frame_on_change = True

    def __init__(self, stage: PlayStage, bridge: BridgeProcess, host: str = '127.0.0.1', port: int = 8080):
        self.play = stage
        self.bridge = bridge
        self.controller = PlayController(stage, bridge)
        super().__init__(stage, host, port, PAGE / 'play.html', STATIC, 'play-report.json', 'Wall Game Scene')
        self.wall = WallView(self.server)
        self.view.best_view = self.best_view  # from behind the robot, towards the coming walls
        # camera moves: a view asked with ``frame`` {ms} is reached over that long (decorate steps it)
        self._apply_now = self.view.apply_view
        self.view.apply_view = self._apply_view
        self._move: dict | None = None
        self.server.on_client_connect(self._frame_client)

    def _apply_view(self, position, look_at, clients=None) -> None:
        ms, self.controller.frame_ms = self.controller.frame_ms, 0
        if ms <= 0 or clients is not None:
            self._move = None
            self._apply_now(position, look_at, clients)
            return
        starts = {}
        for key, client in self.server.get_clients().items():
            try:
                starts[key] = (np.array(client.camera.position, float), np.array(client.camera.look_at, float))
            except (AssertionError, AttributeError, RuntimeError):
                continue
        self._move = {'t0': time.perf_counter(), 's': ms / 1000, 'to': (np.asarray(position, float), np.asarray(look_at, float)),
                      'from': starts, 'pivot': np.array(getattr(self, '_pivot', np.zeros(2)), float)}

    def _step_move(self) -> None:
        move = self._move
        if move is None:
            return
        t = min(1.0, (time.perf_counter() - move['t0']) / move['s'])
        k = ease(t)
        position, look_at = move['to']
        for key, client in self.server.get_clients().items():
            start = move['from'].get(key)
            if start is None:
                continue
            # round the robot: the bearing, the distance and the height about its root each eased (from behind to the
            # front the camera swings half a circle instead of passing through it); the target point eased straight
            pos = orbit(start[0], position, move['pivot'], k)
            self._apply_now(pos, start[1] + (look_at - start[1]) * k, [client])
        if t >= 1:
            self._move = None

    def _frame_client(self, client) -> None:
        """A browser scene that connects (a page opened or reloaded) starts behind the robot too."""
        with self.play.lock:
            view = self.best_view()
        if view is not None:
            self.view.apply_view(*view, clients=[client])

    def best_view(self):
        """The robot from behind (looking where the walls come from) or from in front (where the person is), both
        along the camera's frame (its forward, +x: a person facing the camera faces it), never turned with the robot:
        the camera only pitched so that the robot's middle sits at ``frame_y`` (the middle of what the page's floating
        dock leaves free), backed off along its line when that space is short."""
        a = self.play.agent
        if a is None:
            return None
        yaw = FORWARD_YAW
        xy = a.robot.root_pos(a.data)[:2] - self.view.settled_offset()  # where it appears once following settles
        f = np.array([math.cos(yaw), math.sin(yaw)])
        fov, frame_y = self.fov(), self.controller.frame_y
        half_v = math.tan(fov / 2)
        free = 2 * frame_y  # the free part of the scene's height
        if self.controller.side == 'front':
            back = max(FRONT_MIN_BACK_M, ROBOT_HEIGHT_M / (2 * half_v * FRONT_FILL * free),
                       FRONT_WIDTH_M / (2 * half_v * self.aspect() * FRONT_FILL))
            height, toward = FRONT_EYE_M, -f  # in front, looking back at it
        else:
            back = max(VIEW_BACK_M, ROBOT_HEIGHT_M / (2 * half_v * ROBOT_FILL * free))
            height, toward = ROBOT_MIDDLE_M + (VIEW_HEIGHT_M - ROBOT_MIDDLE_M) * back / VIEW_BACK_M, f
        position = np.array([*(xy - back * toward), height])
        # pitch: the robot's middle below the horizon, less its wanted offset from the view's centre line
        robot = math.atan2(ROBOT_MIDDLE_M - height, back)
        pitch = robot - math.atan((1.0 - 2.0 * frame_y) * half_v)
        self._pivot = xy
        return position, position + 5.0 * np.array([*(math.cos(pitch) * toward), math.sin(pitch)])

    def fov(self) -> float:
        for client in self.server.get_clients().values():
            try:
                return float(client.camera.fov)
            except (AssertionError, AttributeError, RuntimeError):
                continue
        return DEFAULT_FOV

    def aspect(self) -> float:
        for client in self.server.get_clients().values():
            try:
                aspect = float(client.camera.aspect)
            except (AssertionError, AttributeError, RuntimeError, TypeError, ValueError):
                continue
            if aspect > 0:
                return aspect
        return 16 / 9

    def decorate(self, rebuilt: bool) -> None:
        self.wall.update(self.play, rebuilt)
        self._step_move()
        if rebuilt:
            release_memory()

    @property
    def ghost(self) -> bool:
        s = self.play.session
        return self.controller.ghost and s is not None and s.mode in ('entering', 'live', 'fallen') and not self.play.knocked

    def config(self) -> dict:
        return {'lang': 'zh', 'native_picker': False}

    def routes(self) -> list:
        return [web.get('/api/camera', self.camera_socket), web.post('/api/recordings', save_recording),
                web.post('/api/play/recordings', save_game_recording),
                web.get('/api/play/view', self.view_socket),
                web.get('/api/play/hole/{level}/{name}.png', self.hole_png),
                web.get('/api/play/result/{n}.png', self.result_png),
                web.get('/api/play/capture/{i}/camera.jpg', self.capture_jpg),
                web.get('/api/play/capture/{i}/pose.png', self.capture_png)]

    async def camera_socket(self, request):
        return await stream_camera(request, self.bridge.camera, lambda: self.stopped)

    async def view_socket(self, request):
        socket = web.WebSocketResponse(heartbeat=15, max_msg_size=4096)
        await socket.prepare(request)
        last = None
        try:
            while not socket.closed and not self.stopped:
                view = self.play.game.view
                if view.get('version') != last:
                    last = view.get('version')
                    await socket.send_json(finite(view))
                try:
                    message = await socket.receive(timeout=1 / 30)
                    if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                        break
                except asyncio.TimeoutError:
                    pass
        finally:
            await socket.close()
        return socket

    async def hole_png(self, request):
        hole_id = f"{request.match_info['level']}/{request.match_info['name']}"
        return png_response(await asyncio.to_thread(self.play.holes.image, hole_id))

    async def result_png(self, request):
        data = self.play.game.result_images.get(int(request.match_info['n']))
        if data is None:
            raise web.HTTPNotFound()
        return png_response(data)

    def _captured(self, request) -> tuple[int, np.ndarray]:
        with self.play.lock:
            index = self.play.capture.check(int(request.match_info['i']))
            return index, self.play.capture.qpos[index]

    async def capture_jpg(self, request):
        with self.play.lock:  # a capture started or discarded meanwhile empties the lists
            index = self.play.capture.check(int(request.match_info['i']))
            data = self.play.capture.camera_at(index)
        if data is None:
            raise web.HTTPNotFound()
        return web.Response(body=data, content_type='image/jpeg', headers={'Cache-Control': 'max-age=600'})

    async def capture_png(self, request):
        _, qpos = self._captured(request)
        cm = float(request.query.get('dilate', '5'))
        if not 0 <= cm <= MAX_DILATE_CM:
            raise ValueError(f'膨胀量要在 0 到 {MAX_DILATE_CM:g} cm 之间。')

        def render() -> bytes:
            with self.play.lock:  # the silhouette's scratch data
                figure = figure_from_qpos(self.play.silhouette, self.play.agent.robot, qpos)
            return png_bytes(sil.hole_image(sil.dilate(figure, cm), figure))

        return png_response(await asyncio.to_thread(render))

    def snapshot(self) -> dict:
        return play_snapshot(self.play, self.controller, self.bridge, self._runtime)

    def close(self):
        try:
            self.bridge.stop()
        finally:
            super().close()
