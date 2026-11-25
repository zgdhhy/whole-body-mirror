"""Save the live camera preview as an MP4 on the machine serving the page."""
from __future__ import annotations

import asyncio
import hashlib
import shutil
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from aiohttp import web

ARENA_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = ARENA_ROOT.parent if (ARENA_ROOT.parent / 'x2ultra').is_dir() else ARENA_ROOT
RECORDINGS_DIR = (PROJECT_ROOT if (ARENA_ROOT / 'pyproject.toml').is_file() else Path.cwd()) / 'recordings'
INPUT_FORMATS = {'video/webm': 'matroska', 'video/mp4': 'mov'}


async def save_recording(request: web.Request) -> web.Response:
    input_format = INPUT_FORMATS.get(request.content_type)
    if input_format is None:
        raise ValueError('The recording must be sent as WebM or MP4.')
    try:
        started = datetime.strptime(request.query['started'], '%Y-%m-%dT%H:%M:%S.%fZ')
    except (KeyError, ValueError) as error:
        raise ValueError('Provide the recording start time in UTC.') from error
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg is None:
        raise ValueError('FFmpeg is required on the server to save MP4 recordings.')

    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.camera-', dir=RECORDINGS_DIR) as temp:
        source = Path(temp) / 'input'
        output = Path(temp) / 'recording.mp4'
        digest = hashlib.sha256()
        with source.open('wb') as file:
            async for chunk in request.content.iter_chunked(256 * 1024):
                file.write(chunk)
                digest.update(chunk)
        if source.stat().st_size == 0:
            raise ValueError('The recording is empty.')

        # The digest makes retries resolve to the same file and separates simultaneous recordings.
        stamp = started.strftime('%Y-%m-%dT%H-%M-%S-%f')[:-3]
        destination = RECORDINGS_DIR / f'camera-{stamp}Z-{digest.hexdigest()[:12]}.mp4'
        if not destination.is_file():
            process = await asyncio.create_subprocess_exec(
                ffmpeg, '-nostdin', '-loglevel', 'error', '-xerror', '-abort_on', 'empty_output_stream',
                '-protocol_whitelist', 'file',
                '-f', input_format, '-i', str(source), '-map', '0:v:0', '-an',
                '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-preset', 'veryfast',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output),
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _, stderr = await process.communicate()
            except asyncio.CancelledError:
                with suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
                raise
            if process.returncode != 0 or not output.is_file() or not output.stat().st_size:
                detail = stderr.decode(errors='replace').strip().splitlines()
                message = detail[-1] if detail else 'The input contains no video frames.'
                raise ValueError(f'Could not save the MP4. {message}')
            output.replace(destination)
    return web.json_response({'ok': True, 'name': destination.name, 'path': str(destination)})
