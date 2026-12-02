"""The arena's end of the x2motion bridge (``show/bridge.py``): spawns it in x2motion's environment, reads reference
frames, camera images and statistics from it, sends it commands and watches its health.

The bridge is a child process in its own session (a terminal Ctrl-C reaches the arena, which stops it) connected
through a socket pair; when the arena dies its end closes and the bridge exits. Threads: a reader (socket -> inbox),
a log reader (the bridge's stderr), and a short-lived one per restart. ``drain_frames`` and ``camera`` are called
by the stage and the web server.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from policy_arena.show import bridge as wire

BRIDGE = Path(wire.__file__).resolve()
HELLO_TIMEOUT = 120.0  # loading PEAR's weights onto the GPU takes a while
STALL_AFTER = 3.0  # seconds without any message (STATS is a 1 Hz heartbeat)
ROS_TOPIC = "/x2u/camera/image_raw/compressed"  # x2u.live.sources.ROS_TOPIC (x2u.camera.node)


def default_x2u_python() -> Path:
    """$X2U_PYTHON, else x2motion's live environment next to this checkout (``<parent>/x2motion/.venv-live``)."""
    if os.environ.get("X2U_PYTHON"):
        return Path(os.environ["X2U_PYTHON"]).expanduser()
    repo = Path(__file__).resolve().parents[3]
    return repo.parent / "x2motion" / ".venv-live" / "bin" / "python"


def check_source(source: str) -> str:
    """Validated ``webcam:N`` | ``webcam:/dev/...`` | ``ros[:TOPIC]`` (the camera's ROS2 topic, x2u.camera.node) |
    ``video:PATH`` | ``replay:NPZ`` (paths expanded and checked)."""
    source = (source or "").strip()
    if source == "webcam":
        return "webcam:0"
    if source.startswith("webcam:"):
        dev = source[7:]
        if not (dev.isdigit() or (dev.startswith("/dev/") and Path(dev).exists())):
            raise ValueError("A camera source is webcam:N (device number) or webcam:/dev/... (an existing device).")
        return source
    if source == "ros":
        return "ros:" + ROS_TOPIC
    if source.startswith("ros:"):
        topic = source[4:]
        if not topic.startswith("/") or any(c.isspace() for c in topic):
            raise ValueError("A ROS source is ros:/topic (an absolute topic name).")
        return source
    for kind in ("video:", "replay:"):
        if source.startswith(kind):
            path = Path(source[len(kind):]).expanduser()
            if not path.is_file():
                raise ValueError(f"{kind[:-1]} file not found: {path}")
            return kind + str(path.resolve())
    raise ValueError("The source must be webcam:N, ros[:TOPIC], video:PATH or replay:NPZ.")


@dataclass
class BridgeOptions:
    source: str = "webcam:0"
    camera_capture: str = "1280x1024"  # the camera's full view (MJPG), scaled to 640 wide; "default": cropped
    perception: str = "mediapipe"
    root_translation: bool = False
    heading: str = "start"
    camera_pitch_deg: float = 0.0
    camera_hfov_deg: float = 70.0
    camera_calib: str = "auto"  # F2: off | auto (camera.yaml if present; live sources only) | PATH
    allow_cpu: bool = False
    camera_width: int = 640
    camera_fps: float = 20.0
    loop: bool = True
    level: str = "off"  # M1: gravity levelling (off | com | auto: com without a camera calibration)
    contact: str = "off"  # M2: foot contact from the image (off | image; PEAR only)
    zone: str = "off"  # M6: frames invalid while the person is out of the play zone (off | feet; PEAR only)
    level_still: bool = True  # M1: calibrate the levelling only while the person stands still
    floor: str = "ankle"  # M1: pelvis height from the lowest ankle (ankle) or a floor calibrated at the start (calib)
    camera_roll_deg: float = 0.0  # camera turned about its optical axis, + = right side down (no calibration only)
    level_track_s: float = 0.0  # M1: keep levelling on still frames after the calibration (time constant; 0: hold)
    level_max_deg: float | None = None  # M1: bound of the levelling correction (None: 8 calibrated, 30 not)
    zone_file: str = ""  # the standing zone that starts rounds (actor_zone.yaml; "default": x2motion's; "": none)
    zone_tuning: str = "default"  # its actor_tuning.yaml ("default": x2motion's; "": 1113's defaults)
    keypoint_smoothing: str = "auto"  # the mocap's speed-adaptive low-pass (auto: PEAR only | on | off)
    extra: tuple[str, ...] = ()  # more arguments (tests: --drop / --stall)

    def args(self) -> list[str]:
        out = ["--source", self.source, "--camera-capture", self.camera_capture, "--perception", self.perception,
               "--heading", self.heading, "--smoothing", self.keypoint_smoothing,
               "--camera-pitch-deg", str(self.camera_pitch_deg), "--camera-roll-deg", str(self.camera_roll_deg),
               "--camera-hfov-deg", str(self.camera_hfov_deg),
               "--camera-calib", self.camera_calib,
               "--camera-width", str(self.camera_width), "--camera-fps", str(self.camera_fps),
               "--level", self.level, "--contact", self.contact, "--zone", self.zone,
               "--zone-file", self.zone_file, "--zone-tuning", self.zone_tuning,
               "--level-still", "on" if self.level_still else "off", "--floor", self.floor,
               "--level-track-s", str(self.level_track_s)]
        if self.level_max_deg is not None:
            out += ["--level-max-deg", str(self.level_max_deg)]
        out += ["--root-translation"] * self.root_translation + ["--allow-cpu"] * self.allow_cpu + ["--loop"] * self.loop
        return out + list(self.extra)


class BridgeProcess:
    """States: stopped, starting (until HELLO), running, stalled (no message for ``STALL_AFTER`` s), exited, error.
    A live camera's gap keeps the bridge running (its heartbeat goes on) with ``stats["camera"] == "waiting"``."""

    def __init__(self, python: str | Path | None, options: BridgeOptions, on_log=None):
        self.python = Path(python).expanduser() if python else default_x2u_python()
        self.options = options
        self.on_log = on_log or (lambda message, kind: None)
        self.lock = threading.Lock()
        self.generation = 0
        self._state = "stopped"
        self.hello: dict | None = None
        self.stats: dict = {}
        self.error: str | None = None
        self.returncode: int | None = None
        self.log: deque[str] = deque(maxlen=200)
        self.eos: dict | None = None
        self.zone: dict | None = None  # the standing zone's newest snapshot (ZONE)
        self.round = "idle"  # the show's round as the bridge was told (sent again to each new bridge)
        self._frames: deque = deque(maxlen=1000)
        self._camera: tuple[int, bytes] | None = None
        self._camera_version = 0
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._camera_sock: socket.socket | None = None
        self._threads: list[threading.Thread] = []
        self._last_rx = 0.0
        self._started_at = 0.0
        self._restart: threading.Thread | None = None
        atexit.register(self.stop)

    # ------------------------------------------------------------------ state

    @property
    def state(self) -> str:
        with self.lock:
            state = self._state
            if state == "running" and time.monotonic() - self._last_rx > STALL_AFTER:
                return "stalled"
            if state == "starting" and time.monotonic() - self._started_at > HELLO_TIMEOUT:
                return "stalled"
            return state

    @property
    def busy(self) -> bool:
        return self._restart is not None and self._restart.is_alive()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc else None

    def snapshot(self) -> dict:
        return {"state": self.state, "generation": self.generation, "pid": self.pid, "python": str(self.python),
                "options": {k: v for k, v in asdict(self.options).items() if k != "extra"}, "error": self.error,
                "returncode": self.returncode, "hello": self.hello, "stats": dict(self.stats), "eos": self.eos,
                "zone": self.zone, "busy": self.busy, "log_tail": list(self.log)[-30:]}

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        with self.lock:
            if self._proc is not None:
                return
            self.generation += 1
            self.hello, self.stats, self.error, self.returncode, self.eos = None, {}, None, None, None
            self.zone = None
            self._frames.clear()
            self._camera = None
            self._started_at = self._last_rx = time.monotonic()
            if not self.python.exists():
                self._state = "error"
                self.error = (f"x2motion's Python not found: {self.python} (create x2motion's .venv-live, or give "
                              "--x2u-python / $X2U_PYTHON)")
                self.on_log(f"bridge: {self.error}", "error")
                return
            python = self.python
            if self.options.source.startswith("replay:"):
                python = Path(sys.executable)  # the replay source needs numpy only
            ours = camera_ours = None
            try:
                ours, theirs = socket.socketpair()
                with theirs:
                    camera_ours, camera_theirs = socket.socketpair()
                    with camera_theirs:
                        fd, camera_fd = theirs.fileno(), camera_theirs.fileno()
                        self._proc = subprocess.Popen(
                            [str(python), "-I", str(BRIDGE), "--fd", str(fd), "--camera-fd", str(camera_fd),
                             *self.options.args()], pass_fds=(fd, camera_fd), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, start_new_session=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
            except OSError as e:
                for sock in (ours, camera_ours):
                    if sock is not None:
                        sock.close()
                self._state, self.error = "error", f"cannot start the bridge: {e}"
                self.on_log(f"bridge: {self.error}", "error")
                return
            self._sock = ours
            self._camera_sock = camera_ours
            self._state = "starting"
            generation = self.generation
            self._threads = [threading.Thread(target=self._read, args=(ours, generation), name="bridge-reader", daemon=True),
                             threading.Thread(target=self._read_camera, args=(camera_ours, generation),
                                              name="bridge-preview-reader", daemon=True),
                             threading.Thread(target=self._read_log, args=(self._proc,), name="bridge-log", daemon=True)]
            for t in self._threads:
                t.start()
        self.on_log(f"bridge started (pid {self._proc.pid}): {self.options.source}, {self.options.perception}", "info")

    def stop(self, timeout: float = 2.0) -> None:
        with self.lock:
            proc, sock, camera_sock, threads = self._proc, self._sock, self._camera_sock, self._threads
            self._proc, self._sock, self._camera_sock, self._threads = None, None, None, []
            if proc is None:
                return
            self._state = "stopped"
        try:
            if sock is not None:
                try:
                    sock.sendall(wire.pack_json(wire.COMMAND, {"command": "quit"}))
                except OSError:
                    pass
            try:
                proc.wait(timeout)
            except subprocess.TimeoutExpired:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                    except (ProcessLookupError, PermissionError):
                        break
                    try:
                        proc.wait(timeout)
                        break
                    except subprocess.TimeoutExpired:
                        continue
        finally:
            for channel in (sock, camera_sock):
                if channel is not None:
                    try:
                        channel.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    channel.close()
            for t in threads:
                if t is not threading.current_thread():
                    t.join(timeout=1)
            self.returncode = proc.returncode

    def restart(self, options: BridgeOptions | None = None) -> None:
        """Stop the bridge and start it again (with new options) without blocking the caller."""
        if self.busy:
            raise ValueError("The bridge is restarting.")
        if options is not None:
            self.options = options

        def run():
            self.stop()
            self.start()

        self._restart = threading.Thread(target=run, name="bridge-restart", daemon=True)
        self._restart.start()

    def with_options(self, **changes) -> BridgeOptions:
        return replace(self.options, **changes)

    # ------------------------------------------------------------------ data

    def drain_frames(self) -> list[tuple[int, wire.WireFrame, float]]:
        """(generation, frame, receive time) of every frame since the last call."""
        with self.lock:
            out = list(self._frames)
            self._frames.clear()
        return out

    def camera(self) -> tuple[int, bytes] | None:
        """(version, payload) of the newest camera message (CAMERA_HEAD + meta + JPEG)."""
        with self.lock:
            return self._camera

    def command(self, name: str, **payload) -> None:
        with self.lock:
            sock = self._sock
        if sock is None:
            raise ValueError("The bridge is not running.")
        try:
            sock.sendall(wire.pack_json(wire.COMMAND, {"command": name, **payload}))
        except OSError as e:
            raise ValueError(f"The bridge is not reachable: {e}") from e

    def set_round(self, state: str) -> None:
        """Tell the bridge whether a round runs ("running") or not ("idle"); kept for the next bridge too."""
        self.round = state
        try:
            self.command("round", state=state)
        except ValueError:
            pass  # sent on HELLO

    # ------------------------------------------------------------------ threads

    def _read(self, sock: socket.socket, generation: int) -> None:
        reader = wire.Reader()
        names: list[str] = []
        try:
            while True:
                data = sock.recv(1 << 20)
                if not data:
                    break
                now = time.monotonic()
                for kind, payload in reader.feed(data):
                    camera_was = camera = None
                    with self.lock:
                        if generation != self.generation:
                            return
                        self._last_rx = now
                        if kind == wire.FRAME and names:
                            self._frames.append((generation, wire.unpack_frame(payload, len(names)), now))
                        elif kind == wire.STATS:
                            camera_was = self.stats.get("camera", "ok")
                            self.stats = json.loads(payload)
                            camera = self.stats.get("camera", "ok")
                        elif kind == wire.HELLO:
                            self.hello = json.loads(payload)
                            names = list(self.hello["joint_names"])
                            self._state = "running"
                        elif kind == wire.ZONE:
                            self.zone = json.loads(payload)
                        elif kind == wire.EOS:
                            self.eos = json.loads(payload)
                        elif kind == wire.ERROR:
                            message = json.loads(payload)
                            self.error = message.get("message")
                    if camera != camera_was and "waiting" in (camera, camera_was):  # a live camera's gap (bridge.py)
                        self.on_log("bridge: waiting for the camera (no images)" if camera == "waiting" else
                                    "bridge: camera images again", "warning" if camera == "waiting" else "info")
                    if kind == wire.ERROR:
                        self.on_log(f"bridge: {self.error}", "error")
                    elif kind == wire.HELLO:
                        self.on_log(f"bridge ready: {len(names)} joints, {self.hello.get('perception')}", "info")
                        if self.round != "idle":
                            try:
                                sock.sendall(wire.pack_json(wire.COMMAND, {"command": "round", "state": self.round}))
                            except OSError:
                                pass
        except (OSError, ValueError) as e:
            with self.lock:
                if generation == self.generation and self.error is None and not isinstance(e, OSError):
                    self.error = f"bridge protocol: {e}"
        finally:
            self._ended(generation)

    def _read_camera(self, sock: socket.socket, generation: int) -> None:
        reader = wire.Reader()
        try:
            while data := sock.recv(1 << 20):
                for kind, payload in reader.feed(data):
                    if kind == wire.CAMERA:
                        with self.lock:
                            if generation != self.generation or sock is not self._camera_sock:
                                return
                            self._camera_version += 1
                            self._camera = (self._camera_version, payload)
        except (OSError, wire.ProtocolError):
            pass
        finally:
            sock.close()

    def _read_log(self, proc: subprocess.Popen) -> None:
        last = 0.0
        for raw in iter(proc.stderr.readline, b""):
            line = raw.decode(errors="replace").rstrip()
            if not line:
                continue
            self.log.append(line)
            if line.startswith("[x2u] camera:"):  # which ground this bridge read (after a restart: the new one)
                self.on_log(f"bridge: {line[:300]}", "info")
            now = time.monotonic()
            if ("Error" in line or "Traceback" in line) and now - last > 1.0:
                last = now
                self.on_log(f"bridge: {line[:300]}", "warning")
        proc.stderr.close()

    def _ended(self, generation: int) -> None:
        with self.lock:
            proc = self._proc
            if generation != self.generation or proc is None:
                return
        try:
            code = proc.wait(5)
        except subprocess.TimeoutExpired:
            return
        with self.lock:
            if generation != self.generation:
                return
            self.returncode = code
            self._state = "error" if (self.error or code not in (0, None)) else "exited"
            if self._state == "error" and not self.error:
                self.error = f"the bridge exited with code {code}"
        tail = " | ".join(list(self.log)[-3:])
        self.on_log(f"bridge ended ({code})" + (f": {tail}" if code else ""), "warning" if code else "info")
