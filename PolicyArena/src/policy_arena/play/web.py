"""The play page: the shared web runtime (core/ui/webapp.py) around a play stage.

``GET /api/live`` streams ``snapshot()`` (4 Hz); ``GET /api/camera`` the bridge's camera images (as the show);
``GET /api/play/view`` (WebSocket, 25 Hz) the robot's outline on the wall for the page's wall view;
``POST /api/recordings`` saves a browser camera recording as an MP4 (as the show).
Images: ``/api/play/hole/{level}/{name}.png`` (a hole's wall), ``/api/play/result/{n}.png`` (a wall's score: the
robot's silhouette, hits red), ``/api/play/capture/{i}/camera.jpg`` and ``/api/play/capture/{i}/pose.png?dilate=cm``
(a captured frame, its hole).
``POST /api/command``: play, recenter, camera, cameras, bridge {source?, perception?}, settings {follow, ghost},
game_start {hole? | level, count, speed}, game_stop, capture_start, capture_stop, capture_discard,
capture_save {items: [{index, level, dilate_cm}]}, hole_delete {id}, hole_level {id, level}, holes_refresh.
"""
from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path
from typing import ClassVar

import numpy as np
from aiohttp import WSMsgType, web

from policy_arena.core.math_utils import yaw_of
from policy_arena.core.ui.control import StageController
from policy_arena.core.ui.dashboard import finite
from policy_arena.core.ui.webapp import WebApp
from policy_arena.play import silhouette as sil
from policy_arena.play.game import figure_from_qpos
from policy_arena.play.holes import LEVELS, png_bytes
from policy_arena.play.scene import WallView
from policy_arena.play.stage import PlayStage
from policy_arena.show.link import BridgeProcess, check_source
from policy_arena.show.recordings import save_recording
from policy_arena.show.web import PERCEPTIONS, list_cameras, release_memory, stream_camera

SCHEMA_VERSION = 2  # 2: rounds (session.round) and the standing zone; the page checks it
PAGE = Path(__file__).parent / 'static'
STATIC = {name: PAGE / name for name in ('play.js', 'play.css')}
MAX_DILATE_CM = 20.0


class PlayController(StageController):
    TITLE = 'Wall Game'
    SETTINGS: ClassVar[dict[str, object]] = {'follow': bool, 'ghost': bool}

    def __init__(self, stage: PlayStage, bridge: BridgeProcess):
        super().__init__(stage, 'zh', 'web', (1.0,))
        self.play = stage
        self.bridge = bridge
        self.ghost = False
        self.cameras = list_cameras()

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
        elif name == 'recenter':
            st.recenter()
            self.camera_request = True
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
                          count=payload.get('count', 5), speed=payload.get('speed', 'normal'))
            self.paused = False
            self.camera_request = True
        elif name == 'game_stop':
            st.game.stop()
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
        elif name == 'hole_delete':
            st.holes.delete(payload.get('id'))
        elif name == 'hole_level':
            return {'ok': True, 'id': st.holes.set_level(payload.get('id'), payload.get('level'))}
        elif name == 'holes_refresh':
            st.holes.refresh()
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
        'holes': st.holes.items, 'levels': list(LEVELS), 'holes_dir': str(st.holes.root),
        'wall': {'rows': sil.ROWS, 'cols': sil.COLS, 'res': sil.RES}, 'max_dilate_cm': MAX_DILATE_CM,
        'events': list(st.events[-12:]),
    })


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
        self.server.on_client_connect(self._frame_client)

    def _frame_client(self, client) -> None:
        """A browser scene that connects (a page opened or reloaded) starts behind the robot too."""
        with self.play.lock:
            view = self.best_view()
        if view is not None:
            self.view.apply_view(*view, clients=[client])

    def best_view(self):
        a = self.play.agent
        if a is None:
            return None
        w = self.play.game.wall
        yaw = w['yaw'] if w is not None else yaw_of(a.robot.root_quat(a.data))
        xy = a.robot.root_pos(a.data)[:2] - self.view.follow_offset[:2]
        f = np.array([math.cos(yaw), math.sin(yaw)])
        position = np.array([*(xy - 3.4 * f), 1.9])
        look_at = np.array([*(xy + 2.0 * f), 0.8])
        return position, look_at

    def decorate(self, rebuilt: bool) -> None:
        self.wall.update(self.play, rebuilt)
        if rebuilt:
            release_memory()

    @property
    def ghost(self) -> bool:
        s = self.play.session
        return self.controller.ghost and s is not None and s.mode in ('entering', 'live', 'fallen')

    def config(self) -> dict:
        return {'lang': 'zh', 'native_picker': False}

    def routes(self) -> list:
        return [web.get('/api/camera', self.camera_socket), web.post('/api/recordings', save_recording),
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
        index, _ = self._captured(request)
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
