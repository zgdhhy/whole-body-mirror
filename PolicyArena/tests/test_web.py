"""The shared web plumbing (core/ui/dashboard.py, core/ui/control.py): host guard, file browsing, native picker."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from policy_arena.arena import Arena
from policy_arena.core.ui.dashboard import DashboardServer, allowed_host, errors, host_guard, host_names, is_loopback
from policy_arena.ui.controller import ArenaController


def test_host_guard_names():
    names = host_names("0.0.0.0")
    me = socket.gethostname().lower()
    for host in ("127.0.0.1:8080", "192.168.1.20:8080", "[::1]:8080", "localhost:8080", "LOCALHOST", f"{me}:8080",
                 f"{me}.local:8080", "localhost.:80"):
        assert allowed_host(host, names), host
    for host in ("evil.example:8080", "127.0.0.1.evil.example", "", "a:b:c", "[::1"):
        assert not allowed_host(host, names), host
    assert allowed_host(None, names)  # no Host header: not a browser page
    assert allowed_host("arena.lab:8080", host_names("arena.lab"))  # a name bound explicitly with --host
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("::ffff:127.0.0.1")
    assert not is_loopback("192.168.1.20") and not is_loopback(None) and not is_loopback("")


@pytest.fixture()
def controller(tmp_path) -> ArenaController:
    c = ArenaController(Arena(), file_dialog="web")
    c.last_dir = {kind: tmp_path for kind in c.SUFFIXES}
    return c


def _request(server: DashboardServer, method: str, path: str, **kw):
    """One request to the dashboard's API routes (with its middlewares) from loopback."""
    async def run():
        app = web.Application(middlewares=[host_guard(server.host_names), errors])
        app.add_routes([web.get('/api/state', server.state), web.get('/api/files', server.files_list),
                        web.post('/api/pick', server.pick)])
        async with TestClient(TestServer(app)) as client:
            response = await client.request(method, path, **kw)
            return response.status, await response.json(content_type=None) if response.status != 403 else None
    return asyncio.run(run())


def _server(controller, native: bool = False) -> DashboardServer:
    server = DashboardServer.__new__(DashboardServer)  # the handlers only, without starting the HTTP thread
    server.host_names = host_names("127.0.0.1")
    server.ui = SimpleNamespace(controller=controller, state=lambda: {"config": {"native_picker": native}})
    return server


def test_api_rejects_unknown_hosts_and_bad_input(controller, tmp_path):
    server = _server(controller)
    assert _request(server, "GET", "/api/state", headers={"Host": "evil.example:8080"})[0] == 403
    assert _request(server, "GET", "/api/state", headers={"Host": "192.168.1.20:8080"})[0] == 200
    status, body = _request(server, "POST", "/api/pick", json=[])
    assert status == 400 and body["error"] == "Expected a JSON object."
    status, body = _request(server, "GET", "/api/files?kind=motions&path=~nosuchuser/x")
    assert status == 400 and "Cannot resolve" in body["error"]
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    status, body = _request(server, "GET", f"/api/files?kind=motions&path={tmp_path / 'loop' / 'x'}")
    assert status == 400 and "Cannot resolve" in body["error"]


def test_native_picker_only_for_a_browser_on_this_machine(controller):
    server = _server(controller, native=True)
    controller.native = "zenity"
    local, remote = SimpleNamespace(remote="127.0.0.1"), SimpleNamespace(remote="192.168.1.20")
    assert server.native_picker(local) and not server.native_picker(remote)
    assert server._state(False)["config"]["native_picker"] is False
    assert _request(server, "GET", "/api/state")[1]["config"]["native_picker"] is True  # the test client is local
    controller.file_dialog = "native"  # asked for explicitly: for every browser
    assert server.native_picker(remote)
    controller.native = None
    assert not server.native_picker(local)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read every directory")
def test_unreadable_directory_is_not_remembered(controller, tmp_path):
    (tmp_path / "a.npz").write_bytes(b"")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        with pytest.raises(PermissionError):
            controller.files(str(locked), "motions")
        listing = controller.files(None, "motions")  # opens the last directory that could be listed
        assert listing["path"] == str(tmp_path) and [e["name"] for e in listing["entries"]] == ["locked", "a.npz"]
    finally:
        locked.chmod(0o755)


def test_browsing_does_not_wait_for_a_running_command(controller, tmp_path):
    result = {}
    with controller._commands:  # a long import holds the command lock
        t = threading.Thread(target=lambda: result.update(controller.files(str(tmp_path), "motions")), daemon=True)
        t.start()
        t.join(5)
    assert result.get("path") == str(tmp_path)
