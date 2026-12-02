"""Same-origin dashboard HTTP server for any web page built on the shared kit: the page, static files,
JSON API, live state WebSocket and the Viser scene proxy (HTTP and binary WebSocket) on one port.

The served application (``ui``) provides::

    state() -> dict              the latest snapshot (also the /api/report body)
    refresh_state()              rebuild the snapshot after a command
    stopped                      True once the session ends (live sockets close)
    controller.dispatch(dict)    validated commands; ValueError / TypeError become 400 responses
    controller.files(path, kind, query, folder) / controller.pick(kind, folder)   server-side file selection
    controller.native_picker(local) (optional)   whether a browser (local: on this machine) may use the native dialog
    server                       the internal viser server (its port is proxied under /scene/)

Requests are only answered for Host names that cannot be rebound by a web page (DNS rebinding): IP literals,
localhost, this machine's host name (also .local) and the name the server was bound to.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import socket
import threading
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from aiohttp import ClientSession, ClientTimeout, WSMsgType, web

SHARED_STATIC = Path(__file__).parent / 'static'  # kit.js, base.css, fonts
SCENE_STYLE = '''<base href="/scene/"><style>
[data-floating-window], [data-dock-region], .mantine-Paper-root,
.mantine-ActionIcon-root { display:none !important; }
body,html,#root { margin:0; width:100%; height:100%; overflow:hidden; }
</style>'''


def finite(value):
    """Convert numpy values and non-finite measurements to strict JSON values."""
    if isinstance(value, dict):
        return {str(key): finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 6) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _is_ip(name: str) -> bool:
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def host_names(bound: str | None) -> set[str]:
    """Host names (besides IP literals) the dashboard answers to: localhost, this machine's name (also with
    .local) and ``bound``, the --host the user gave, when it is a name."""
    names = {'localhost'}
    hostname = socket.gethostname().lower().rstrip('.')
    if hostname:
        names |= {hostname, hostname.removesuffix('.local') + '.local'}
    bound = (bound or '').strip().lower().rstrip('.')
    if bound and not _is_ip(bound):
        names.add(bound)
    return names


def allowed_host(header: str | None, names: set[str]) -> bool:
    """Whether a request's Host header (port ignored) is an IP literal or one of ``names``."""
    if header is None:  # browsers always send one: no page can rebind a request without it
        return True
    try:
        name = urlsplit('//' + header.strip()).hostname
    except ValueError:
        return False
    if not name:
        return False
    name = name.rstrip('.')
    return _is_ip(name) or name in names


def is_loopback(address: str | None) -> bool:
    """Whether a peer address is this machine (127.0.0.0/8, ::1, IPv4-mapped loopback)."""
    try:
        ip = ipaddress.ip_address((address or '').split('%')[0])
    except ValueError:
        return False
    if ip.version == 6 and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_loopback


def host_guard(names: set[str]):
    @web.middleware
    async def guard(request, handler):
        if not allowed_host(request.headers.get('Host'), names):
            raise web.HTTPForbidden(text='Unknown host name: open the dashboard by IP address or localhost, '
                                         'or start it with --host <name> to allow that name.')
        return await handler(request)
    return guard


@web.middleware
async def errors(request, handler):
    try:
        if request.path.startswith('/api/'):
            origin = request.headers.get('Origin')
            if origin and urlsplit(origin).netloc != request.host:
                raise web.HTTPForbidden(text='Requests must originate from this dashboard.')
        return await handler(request)
    except (ValueError, KeyError, OSError, TypeError) as error:
        return web.json_response({'ok': False, 'error': str(error)}, status=400)


class DashboardServer:
    def __init__(self, ui, host: str, port: int, page: Path, static: dict[str, Path] | None = None,
                 report_name: str = 'report.json', routes: list | None = None):
        """``page``: the HTML served at /; ``static``: page files served at /static/<name> next to the shared
        ones (a page file of the same name wins); ``routes``: extra aiohttp routes of the page."""
        self.ui, self.host, self.port = ui, host, port
        self.host_names = host_names(host)
        self.extra_routes = list(routes or [])
        self.page = Path(page)
        self.files = {item.name: item for item in SHARED_STATIC.iterdir() if item.is_file()}
        self.files.update(static or {})
        self.report_name = report_name
        self.loop = None
        self.runner = None
        self.error = None
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self._run, name='arena-http', daemon=True)
        self.thread.start()
        if not self.ready.wait(15):
            raise RuntimeError('Dashboard HTTP server did not start within 15 seconds.')
        if self.error:
            raise RuntimeError(f'Dashboard HTTP server could not start: {self.error}') from self.error

    def _run(self):
        asyncio.run(self._serve())

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.shutdown = asyncio.Event()
        self.client = ClientSession(timeout=ClientTimeout(total=60))
        app = web.Application(middlewares=[host_guard(self.host_names), errors], client_max_size=64 * 1024)
        app.add_routes([
            web.get('/', self.index), web.get('/static/{name}', self.static),
            web.get('/api/state', self.state), web.get('/api/live', self.live),
            web.get('/api/files', self.files_list),
            web.get('/api/report', self.report), web.post('/api/command', self.command),
            web.post('/api/pick', self.pick), web.get('/scene', self.scene),
            web.get('/scene/{path:.*}', self.scene), web.get('/assets/{path:.*}', self.scene),
            *self.extra_routes,
        ])
        self.runner = web.AppRunner(app, shutdown_timeout=2)
        try:
            await self.runner.setup()
            site = web.TCPSite(self.runner, self.host, self.port)
            await site.start()
            self.port = self.runner.addresses[0][1]
            self.ready.set()
            await self.shutdown.wait()
        except Exception as error:
            self.error = error
            self.ready.set()
        finally:
            await self.client.close()
            await self.runner.cleanup()

    def stop(self):
        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.shutdown.set)
        if threading.current_thread() is not self.thread:
            self.thread.join(timeout=8)

    async def index(self, request):
        return web.FileResponse(self.page, headers={'Cache-Control': 'no-cache'})

    async def static(self, request):
        path = self.files.get(request.match_info['name'])
        if path is None:
            raise web.HTTPNotFound()
        return web.FileResponse(path, headers={'Cache-Control': 'no-cache'})

    def native_picker(self, request) -> bool:
        """Whether this request's browser may use the native dialog (it opens on this machine's screen)."""
        local = is_loopback(request.remote)
        decide = getattr(self.ui.controller, 'native_picker', None)
        return decide(local) if callable(decide) else local

    def _state(self, native: bool) -> dict:
        state = self.ui.state()
        config = state.get('config')
        if not native and isinstance(config, dict) and config.get('native_picker'):
            state = {**state, 'config': {**config, 'native_picker': False}}
        return state

    async def state(self, request):
        return web.json_response(self._state(self.native_picker(request)), headers={'Cache-Control': 'no-store'})

    async def report(self, request):
        return web.json_response(self.ui.state(), dumps=lambda value: json.dumps(finite(value), ensure_ascii=False, allow_nan=False),
                                 headers={'Content-Disposition': f'attachment; filename="{self.report_name}"',
                                          'Cache-Control': 'no-store'})

    async def live(self, request):
        socket = web.WebSocketResponse(heartbeat=15, max_msg_size=4096)
        await socket.prepare(request)
        native = self.native_picker(request)
        try:
            while not socket.closed and not self.ui.stopped:
                await socket.send_json(self._state(native))
                try:
                    message = await socket.receive(timeout=.25)
                    if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR):
                        break
                except asyncio.TimeoutError:
                    pass
        finally:
            await socket.close()
        return socket

    async def command(self, request):
        if request.content_type != 'application/json':
            raise ValueError('Send commands as application/json.')
        payload = await request.json()
        result = await asyncio.to_thread(self.ui.controller.dispatch, payload)
        await asyncio.to_thread(self.ui.refresh_state)
        return web.json_response(result)

    async def files_list(self, request):
        return web.json_response(await asyncio.to_thread(self.ui.controller.files, request.query.get('path'),
                                                         request.query.get('kind', ''), request.query.get('q', ''),
                                                         request.query.get('folder') == 'true'))

    async def pick(self, request):
        payload = await request.json()
        if not isinstance(payload, dict):
            raise TypeError('Expected a JSON object.')
        if not self.native_picker(request):
            raise ValueError('The native file picker opens on the server\'s screen. Use the server file browser.')
        path = await asyncio.to_thread(self.ui.controller.pick, payload.get('kind'), bool(payload.get('folder')))
        return web.json_response({'path': path})

    async def scene(self, request):
        path = request.path.removeprefix('/scene') or '/'
        upstream = f'http://127.0.0.1:{self.ui.server.get_port()}{path}'
        if request.query_string:
            upstream += '?' + request.query_string
        if request.headers.get('Upgrade', '').lower() == 'websocket':
            protocols = [part.strip() for part in request.headers.get('Sec-WebSocket-Protocol', '').split(',') if part.strip()]
            async with self.client.ws_connect(upstream, protocols=protocols, max_msg_size=50 * 1024 * 1024) as remote:
                socket = web.WebSocketResponse(protocols=[remote.protocol] if remote.protocol else (),
                                               max_msg_size=50 * 1024 * 1024)
                await socket.prepare(request)

                async def forward(source, destination):
                    async for message in source:
                        if message.type == WSMsgType.BINARY:
                            await destination.send_bytes(message.data)
                        elif message.type == WSMsgType.TEXT:
                            await destination.send_str(message.data)
                        elif message.type == WSMsgType.ERROR:
                            break

                tasks = [asyncio.create_task(forward(socket, remote)), asyncio.create_task(forward(remote, socket))]
                try:
                    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await socket.close()
                return socket
        async with self.client.get(upstream) as response:
            data = await response.read()
            content_type = response.headers.get('Content-Type', 'application/octet-stream')
            if 'text/html' in content_type:
                data = data.replace(b'<head>', b'<head>' + SCENE_STYLE.encode(), 1)
            return web.Response(body=data, status=response.status, headers={'Content-Type': content_type})
