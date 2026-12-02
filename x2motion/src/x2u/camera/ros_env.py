"""Make rclpy importable without sourcing ROS2 in the shell that runs x2u.

rclpy's C extensions find ROS's libraries through LD_LIBRARY_PATH, which the dynamic loader reads only at process
start, so a process without the ROS environment re-executes itself once with it (``ensure_ros``; call it before any
thread starts). The arena runs the bridge with ``python -I``, which ignores PYTHONPATH: ``import_rclpy`` adds the
ROS entries of PYTHONPATH to sys.path itself. Only the ROS entries are kept, so a stray PYTHONPATH of the shell
does not leak into x2u's environment.
"""

from __future__ import annotations

import os
import subprocess
import sys

SETUP = os.environ.get("X2U_ROS_SETUP", "/opt/ros/humble/setup.bash")
MARK = "X2U_ROS_ENV"


def _ros_paths() -> list[str]:
    prefix = os.path.dirname(os.path.realpath(SETUP))
    return [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p.startswith(prefix)]


def import_rclpy():
    """rclpy, with the ROS entries of PYTHONPATH on sys.path; RuntimeError when ROS2 is not set up."""
    for p in _ros_paths():
        if p not in sys.path:
            sys.path.append(p)
    try:
        import rclpy
    except ImportError as exc:
        raise RuntimeError(f"ROS2 not importable ({exc}): run under `source {SETUP}`, or call "
                           "x2u.camera.ros_env.ensure_ros() first, with the Python 3.10 .venv-live") from exc
    return rclpy


def sourced_env(setup: str = SETUP) -> dict[str, str]:
    """This process's environment after ``source setup``, PYTHONPATH reduced to the ROS entries."""
    out = subprocess.run(["bash", "-c", f'source "{setup}" >/dev/null 2>&1 && env -0'], capture_output=True,
                         check=True).stdout
    env = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)
    prefix = os.path.dirname(os.path.realpath(setup))
    env["PYTHONPATH"] = os.pathsep.join(p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p.startswith(prefix))
    return env


def ensure_ros() -> None:
    """Return when rclpy imports; else re-execute this process (same argv, same open file descriptors) with the
    ROS environment. Raises RuntimeError when that did not help or there is no ROS2."""
    try:
        import_rclpy()
        return
    except RuntimeError:
        if os.environ.get(MARK) or not os.path.isfile(SETUP):
            raise
    env = sourced_env()
    env[MARK] = SETUP
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], env)
