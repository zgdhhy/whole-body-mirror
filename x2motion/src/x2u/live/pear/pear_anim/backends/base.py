"""Backend interface for the PEAR pipeline.

The interface is job-level (whole video in, artifact directory out) rather than
frame-level, and that is forced by a hard environment constraint rather than
chosen for elegance:

    rclpy on this machine is built for Python 3.10 (ROS 2 Humble).
    The torch runtime is Python 3.9 (pytorch3d pins the torch version, which
    pins the interpreter).

So the torch backend can never live in the node's process -- it has to be a
subprocess -- and a per-frame interface across that boundary would mean
serialising every crop and every 145x3 joint array over a pipe. The ONNX
backend has no such split (onnxruntime installs cleanly on 3.10) and will run
in-process; when it lands it can additionally expose a frame-level streaming
API for realtime use, without changing this one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class JobRequest:
    video: Path
    output_dir: Path
    detector_interval: int = 5
    fit: str = "stretch"
    max_frames: int = 0


@dataclass(frozen=True)
class JobResult:
    success: bool
    message: str
    preview_path: str = ""
    joints_path: str = ""
    frames: int = 0
    elapsed_s: float = 0.0


class Backend(Protocol):
    name: str

    def available(self) -> tuple[bool, str]:
        """Return (usable, reason). Must not raise, and must be cheap:
        the node calls this at startup to pick a backend."""
        ...

    def run(self, req: JobRequest) -> JobResult:
        ...
