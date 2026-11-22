"""The dashboard's public HTTP and WebSocket entry points."""
import asyncio
import json
import threading
import time

import pytest
from aiohttp import ClientSession, WSMsgType

from policy_arena.arena import Arena, ArenaCfg
from policy_arena.ui.controller import ArenaController
from policy_arena.ui.web import WebUI


def test_commands_are_atomic_and_agent_ids_survive_removal(workspace):
    arena = Arena()
    first = arena.add_policy(workspace / 'plugin_policy')
    second = arena.add_policy(workspace / 'plugin_policy')
    control = ArenaController(arena, file_dialog='web')
    with pytest.raises(ValueError):
        control.dispatch({'command': 'settings', 'speed': 4, 'layout': 'invalid'})
    assert control.speed == 1 and arena.cfg.layout == 'side'
    control.dispatch({'command': 'remove', 'agent': first.id})
    control.dispatch({'command': 'visibility', 'agent': second.id, 'visible': False})
    assert not second.visible and arena.agents[0].id == second.id
    with pytest.raises(ValueError, match='no longer exists'):
        control.dispatch({'command': 'remove', 'agent': first.id})
    with pytest.raises(ValueError, match='boolean'):
        control.dispatch({'command': 'visibility', 'agent': second.id, 'visible': 'false'})
    control.dispatch({'command': 'settings', 'reset_on_fall': True})
    assert second.reset_on_fall and arena.cfg.reset_on_fall


def test_public_dashboard_and_binary_scene_proxy(workspace):
    ui = WebUI(Arena(ArenaCfg(on_end='stop')), host='127.0.0.1', port=0, file_dialog='web')
    thread = threading.Thread(target=ui.run, daemon=True)
    thread.start()

    async def check():
        base = f'http://127.0.0.1:{ui.port}'
        async with ClientSession() as client:
            async with client.get(base) as response:
                assert response.status == 200
                page = await response.text()
                assert 'reward-chart' in page and '/scene/' in page and 'joints-body' in page
            for asset in ('client.js', 'web.css', 'Barlow-Regular.ttf'):
                async with client.get(base + '/static/' + asset) as response:
                    assert response.status == 200
            async with client.get(base + '/scene/') as response:
                assert response.status == 200
                assert '<base href="/scene/">' in await response.text()
            async with client.ws_connect(base + '/api/live') as stream:
                assert (await stream.receive_json(timeout=3))['schema_version'] == 2
                for kind, reference in [('policy', str(workspace / 'plugin_policy')),
                                        ('policy', str(workspace / 'plugin_policy')),
                                        ('motions', str(workspace / 'stand.npz'))]:
                    async with client.post(base + '/api/command', json={'command': 'import', 'kind': kind, 'reference': reference}) as response:
                        assert response.status == 200, await response.text()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    value = await stream.receive_json(timeout=3)
                    if len(value['agents']) == 2 and value['agents'][0]['steps'] > 2:
                        break
                assert len(value['agents']) == 2 and value['agents'][0]['history']['reward']
                assert value['agents'][0]['inference']['p95'] is not None
                assert value['agents'][1]['inference']['p95'] is not None
            async with client.post(base + '/api/command', json={'command': 'pause'}) as response:
                assert response.status == 200
            await asyncio.sleep(.3)
            async with client.get(base + '/api/state') as response:
                before = await response.json()
            async with client.post(base + '/api/command', json={'command': 'step'}) as response:
                assert response.status == 200
            await asyncio.sleep(.35)
            async with client.get(base + '/api/state') as response:
                after = await response.json()
                assert after['agents'][0]['steps'] == before['agents'][0]['steps'] + 1
                assert after['playback']['paused']
            async with client.post(base + '/api/command', json={'command': 'settings', 'layout': 'overlay', 'speed': 2}) as response:
                assert response.status == 200
            async with client.post(base + '/api/command', json={'command': 'settings', 'speed': 4, 'on_end': 'bad'}) as response:
                assert response.status == 400
            async with client.post(base + '/api/command', json={'command': 'restart'}, headers={'Origin': 'https://unrelated.example'}) as response:
                assert response.status == 403
            async with client.get(base + '/api/report') as response:
                report = await response.json()
                assert report['playback']['speed'] == 2 and report['playback']['layout'] == 'overlay'
                json.dumps(report, allow_nan=False)
            async with client.ws_connect(base + '/scene', protocols=['viser-v' + __import__('viser').__version__]) as scene:
                assert (await scene.receive(timeout=5)).type == WSMsgType.BINARY
            async with client.get(base + '/api/files', params={'path': str(workspace), 'kind': 'motions'}) as response:
                files = await response.json()
                assert any(entry['name'] == 'stand.npz' for entry in files['entries'])
            async with client.get(base + '/api/library') as response:
                assert response.status == 404
            async with client.post(base + '/api/command', json={'command': 'import', 'kind': 'replay',
                                                               'reference': str(workspace / 'robot' / 'robot.xml')}) as response:
                assert response.status == 400
    try:
        asyncio.run(check())
    finally:
        ui.stopped = True
        thread.join(timeout=8)
        ui.close()
        assert not thread.is_alive()
        assert not ui.http.thread.is_alive()


def test_mixed_export_folder_requires_an_explicit_model(workspace):
    from policy_arena.policy import load_policy_spec

    directory = workspace / 'robot' / 'policies' / 'walk'
    directory.mkdir(parents=True)
    (directory / 'walk.onnx').write_bytes(b'')
    (directory / 'walk_ts.pt').write_bytes(b'')
    with pytest.raises(FileNotFoundError):
        load_policy_spec(directory)
    assert load_policy_spec(directory / 'walk.onnx').model == directory / 'walk.onnx'
    assert load_policy_spec(directory / 'walk_ts.pt').model == directory / 'walk_ts.pt'
    (directory / 'policy.yaml').write_text('model: walk.onnx\n')
    assert load_policy_spec(directory).model == directory / 'walk.onnx'
