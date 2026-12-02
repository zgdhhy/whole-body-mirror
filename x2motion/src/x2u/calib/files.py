"""Atomic file writes for the calibration files: a unique temp file next to the target, fsync, ``os.replace``.

The runtime reloads some of them on mtime (x2u.zone.tracker), so a reader sees the old file or the new one, never half
of one, and a power cut does not leave an empty file behind.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def stage(path, data: bytes | str) -> Path:
    """``data`` in a new temp file next to ``path`` (same file system), flushed to disk; ``commit`` puts it in place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".new")
    try:
        with os.fdopen(fd, "wb") as f:
            try:  # mkstemp's 0600: the old file's mode, else 0644
                mode = path.stat().st_mode & 0o777
            except OSError:
                mode = 0o644
            os.fchmod(f.fileno(), mode)
            f.write(data.encode("utf-8") if isinstance(data, str) else data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return Path(tmp)


def commit(tmp, path) -> Path:
    """Replace ``path`` with the staged ``tmp`` (atomic), then sync the directory entry."""
    path = Path(path)
    os.replace(tmp, path)
    try:
        fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return path
    try:
        os.fsync(fd)
    except OSError:  # a file system without directory fsync
        pass
    finally:
        os.close(fd)
    return path


def write_atomic(path, data: bytes | str) -> Path:
    return commit(stage(path, data), path)
