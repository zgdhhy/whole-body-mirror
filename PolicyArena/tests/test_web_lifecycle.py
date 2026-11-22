"""A foreground test terminal owns the policy, HTTP server and Viser process."""
import json
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

import pytest

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='POSIX terminal hangup semantics')
ENDINGS = ['terminal', signal.SIGINT, signal.SIGTERM]
if hasattr(signal, 'SIGHUP'):
    ENDINGS.append(signal.SIGHUP)


def wait_for_dashboard(master):
    output = ''
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        readable, _, _ = select.select([master], [], [], .1)
        if not readable:
            continue
        chunk = os.read(master, 65536)
        if not chunk:
            break
        output += chunk.decode(errors='replace')
        match = re.search(r'diagnostic dashboard on http://localhost:(\d+)', output)
        if match:
            public_port = int(match.group(1))
            scene_ports = {int(port) for port in re.findall(r'http://127\.0\.0\.1:(\d+)', output)}
            return public_port, scene_ports
    pytest.fail(f'Foreground dashboard did not become ready:\n{output}')


@pytest.mark.parametrize('ending', ENDINGS)
def test_foreground_cli_stops_services_with_its_terminal(workspace, ending):
    import pty

    args = [sys.executable, '-m', 'policy_arena.cli', 'view', '--ui', 'web',
            '--host', '127.0.0.1', '--port', '0', '--file-dialog', 'web',
            '--policy', str(workspace / 'plugin_policy'), '--motions', str(workspace / 'stand.npz')]
    master, slave = pty.openpty()
    # Acquire the controlling terminal in a fresh interpreter, avoiding a
    # Python fork callback in pytest after ONNX has started worker threads.
    attach_terminal = '''
import fcntl
import os
import sys
import termios
os.setsid()
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.execv(sys.executable, sys.argv[1:])
'''
    try:
        process = subprocess.Popen([sys.executable, '-c', attach_terminal, *args],
                                   stdin=slave, stdout=slave, stderr=slave)
    finally:
        os.close(slave)
    try:
        public_port, scene_ports = wait_for_dashboard(master)
        with urlopen(f'http://127.0.0.1:{public_port}/api/state', timeout=5) as response:
            state = json.load(response)
        assert state['agents'][0]['name'] == 'hold'
        assert state['agents'][0]['kind'] == 'plugin'
        assert scene_ports  # Both the public and internal listener must disappear.
        if ending == 'terminal':
            os.close(master)
            master = None
        else:
            process.send_signal(ending)
        status = process.wait(timeout=12)
        if ending != 'terminal':
            assert status == 0
        for port in {public_port, *scene_ports}:
            with socket.socket() as connection:
                connection.settimeout(.5)
                assert connection.connect_ex(('127.0.0.1', port)) != 0
    finally:
        if master is not None:
            os.close(master)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
