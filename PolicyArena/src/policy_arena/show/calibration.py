"""Start the x2u-calib web service on demand from the Live Show page."""
from __future__ import annotations

import asyncio
import errno
import os
import subprocess
import tempfile
from pathlib import Path

from aiohttp import ClientConnectorError, ClientError, ClientSession, ClientTimeout

CALIB_PORT = 8091
START_TIMEOUT = 15.0


class CalibrationService:
    def __init__(self, host: str, python: Path, port: int = CALIB_PORT):
        self.host = host
        self.local_host = '127.0.0.1' if host in ('', '0.0.0.0') else host
        self.python, self.port = python, port
        self._lock = asyncio.Lock()
        self._process: subprocess.Popen | None = None
        self._log = None

    async def _ready(self, client: ClientSession) -> bool:
        address = f'http://{self.local_host}:{self.port}/api/state'
        try:
            async with client.get(address, allow_redirects=False) as response:
                state = await response.json() if response.status == 200 else None
                if isinstance(state, dict) and {'camera', 'snap', 'ground', 'zone_file'} <= state.keys():
                    return True
        except ClientConnectorError as error:
            if error.os_error.errno == errno.ECONNREFUSED:
                return False
            raise OSError(f'Could not connect to {address}: {error}') from error
        except (ClientError, ValueError, TimeoutError):
            pass
        raise OSError(f'Port {self.port} is open but x2u-calib did not respond.')

    async def ensure(self, show_port: int, options: dict, *, remote: bool = False) -> dict:
        async with self._lock, ClientSession(timeout=ClientTimeout(total=1)) as client:
            if await self._ready(client):
                return {'ok': True, 'port': self.port, 'started': False}

            if self._process is None or self._process.poll() is not None:
                self._start(show_port, options, remote)

            end = asyncio.get_running_loop().time() + START_TIMEOUT
            while asyncio.get_running_loop().time() < end:
                if self._process.poll() is not None:
                    size = self._log.seek(0, os.SEEK_END)
                    self._log.seek(max(0, size - 4096))
                    lines = self._log.read().decode('utf-8', errors='replace').strip().splitlines()
                    detail = lines[-1] if lines else f'x2u-calib exited with code {self._process.returncode}.'
                    raise OSError(detail)
                if await self._ready(client):
                    return {'ok': True, 'port': self.port, 'started': True}
                await asyncio.sleep(0.15)
            raise OSError(f'x2u-calib did not become ready within {START_TIMEOUT:g} seconds.')

    def _start(self, show_port: int, options: dict, remote: bool) -> None:
        if not self.python.is_file():
            raise OSError(f'x2motion Python not found at {self.python}. Check --x2u-python or X2U_PYTHON.')

        source = options.get('source') or 'ros'
        # The split ROS2 launch supplies x2u_msgs via the sourced workspace's PYTHONPATH.
        python_args = [] if remote else ['-I']
        cmd = [str(self.python), *python_args, '-u', '-m', 'x2u.calib.app', 'serve',
               '--host', self.host, '--port', str(self.port), '--show', f'http://{self.local_host}:{show_port}']
        if remote:
            cmd += ['--source', source if source.startswith('ros') else 'ros', '--deliver', 'ros']
        else:
            cmd += ['--source', 'none' if source.startswith('replay:') else source,
                    '--capture', options.get('camera_capture', '1280x1024')]
            if (zone := options.get('zone_file')) and zone != 'default':
                cmd += ['--zone-file', zone]
            if (calib := options.get('camera_calib')) and calib not in ('auto', 'off'):
                cmd += ['--calib', calib]

        if self._log is not None:
            self._log.close()
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 - Kept open for child process diagnostics.
        try:
            self._process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=self._log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
        except OSError:
            self._log.close()
            self._log = None
            raise

    def close(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        if self._log is not None:
            self._log.close()
            self._log = None
