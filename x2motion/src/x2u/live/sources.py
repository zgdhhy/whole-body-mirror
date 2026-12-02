"""Video sources: webcam / ROS2 camera topic (wall-clock stamps) or file (stamps from frame index, deterministic).

Live images are the camera's full view scaled down: the YHTek USB camera's sensor is 1280x1024 (MJPG) and its
smaller modes (the 640x480 YUYV that ``cv2.VideoCapture(N)`` opens by default, MJPG 640x512, ...) are centre crops
of it, i.e. half the field of view. The evaluation videos (``eval/videos/rec*_640.mp4``) are the full 1280x1024
frame scaled to 640x512, and so are live images now (``capture``/``width``; ``capture="default"`` is the old,
cropped behaviour). Live frames say which (``VideoFrame.framing``): a camera calibration's K depends on it.

``persist`` (webcam, ros): a camera gap (USB replug, the camera node restarting) does not end ``frames``: the source
keeps waiting / reopening, logs the gap every ``WAIT_LOG_S`` and yields ``None`` every ``IDLE_S`` without an image.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from .camera_calib import Framing

CAPTURE = (1280, 1024)  # the full sensor (MJPG)
CAPTURE_FPS = 30.0
OUT_WIDTH = 640  # images for perception: the full view scaled to this width (0: as captured)
ROS_TOPIC = "/x2u/camera/image_raw/compressed"  # x2u.camera.node
IDLE_S = 1.0  # persist: a None this often while there is no image (and the webcam's reopen interval)
WAIT_LOG_S = 5.0  # persist: a log line this often during a camera gap


@dataclass
class VideoFrame:
    image_bgr: np.ndarray
    stamp_s: float  # capture time; file sources: index / fps
    index: int
    jpeg: bytes | None = None  # the camera's own MJPG bytes of the full frame, when it gives them
    framing: Framing | None = None  # the image vs the camera's full frame (None: no word, e.g. a video file)


def parse_capture(spec: str | None) -> tuple[int, int] | None:
    """'1280x1024' -> (1280, 1024); 'default' / '' / None -> None (the driver's default mode, no format set)."""
    if not spec or spec == "default":
        return None
    w, _, h = spec.lower().partition("x")
    return int(w), int(h)


def parse_source(spec: str, realtime: bool = False, capture: str | None = "1280x1024", width: int = OUT_WIDTH,
                 autostart: bool = True, persist: bool = False):
    """'webcam', 'webcam:1', 'webcam:/dev/v4l/by-id/...', 'ros', 'ros:/topic' or 'video:/path/clip.mp4'.
    ``realtime`` replays a video at its own frame rate with wall-clock stamps, i.e. exactly like a camera.
    ``capture``/``width``: live sources open that mode and scale to that width ('default': driver mode, no scaling).
    ``autostart``: ros only, see RosImageSource (False: the camera is on another machine).
    ``persist``: live sources survive a camera gap (module docstring); a video still ends at its end."""
    size = parse_capture(capture)
    more = {"persist": True} if persist else {}
    if spec == "webcam" or spec.startswith("webcam:"):
        dev = spec.split(":", 1)[1] if ":" in spec else "0"
        return WebcamSource(int(dev) if dev.isdigit() else dev, capture=size, width=width if size else 0, **more)
    if spec == "ros" or spec.startswith("ros:"):
        return RosImageSource(spec.split(":", 1)[1] if ":" in spec else ROS_TOPIC, width=width, autostart=autostart,
                              **more)
    if spec.startswith("video:"):
        return VideoFileSource(Path(spec[6:]).expanduser(), realtime=realtime)
    raise ValueError(f"unknown source {spec!r} (webcam[:N|:DEVICE] | ros[:TOPIC] | video:<path>)")


def scale_to_width(image: np.ndarray, width: int) -> np.ndarray:
    """The whole image scaled to ``width`` (aspect kept, INTER_AREA as the eval videos); 0 or smaller: unchanged."""
    import cv2

    h, w = image.shape[:2]
    if not width or w <= width:
        return image
    return cv2.resize(image, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def decode(buf: np.ndarray) -> tuple[np.ndarray | None, bytes | None]:
    """A capture read with CONVERT_RGB off: MJPG bytes (one row of uint8) -> (BGR image, the bytes); an already
    decoded image (drivers that ignore the flag) -> (image, None)."""
    import cv2

    if buf.ndim == 3:
        return buf, None
    raw = buf.reshape(-1)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR), raw.tobytes()


def open_capture(device: int | str, capture: tuple[int, int] | None, fps: float = CAPTURE_FPS):
    """``cv2.VideoCapture`` of a V4L2 camera in MJPG ``capture`` mode, giving the undecoded MJPG bytes
    (``decode``); ``capture=None``: the driver's default mode, decoded by OpenCV (the old behaviour)."""
    import cv2

    if capture is None:
        cap = cv2.VideoCapture(device)
    else:
        dev = os.path.realpath(device) if isinstance(device, str) else device
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, capture[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, capture[1])
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {device}")
    if capture is not None:
        got = captured_size(cap)
        if got != tuple(capture):  # capture_framing makes it unknown: a calibration refuses it
            print(f"[x2u] camera {device}: asked for {capture[0]}x{capture[1]} MJPG, got {got[0]}x{got[1]}",
                  file=sys.stderr, flush=True)
    return cap


def captured_size(cap) -> tuple[int, int]:
    import cv2

    return int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


def capture_framing(asked: tuple[int, int] | None, got: tuple[int, int]) -> Framing:
    """The framing of captures of ``got`` pixels when ``asked`` was requested (None: the driver's default mode): the
    full sensor is the full frame; a smaller mode the camera gave as asked (or its default) is a centre crop of it;
    a size the driver put in place of the asked one is unknown."""
    got = tuple(int(v) for v in got)
    if got == CAPTURE:
        return Framing("full", got)
    if asked is not None and got != tuple(asked):
        return Framing("unknown", got, f"asked the camera for {asked[0]}x{asked[1]}, got {got[0]}x{got[1]}")
    return Framing("crop", got)


class GapLog:
    """A persistent source's camera gap: since when, logged at its start, every ``WAIT_LOG_S`` and at its end."""

    def __init__(self, what: str):
        self.what = what
        self.since: float | None = None
        self._logged = 0.0

    def tick(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.since is None:
            self.since = self._logged = now
            print(f"[x2u] {self.what}: no image, waiting for the camera", file=sys.stderr, flush=True)
        elif now - self._logged >= WAIT_LOG_S:
            self._logged = now
            print(f"[x2u] {self.what}: still no image after {now - self.since:.0f} s", file=sys.stderr, flush=True)

    def end(self) -> None:
        if self.since is not None:
            print(f"[x2u] {self.what}: images again after {time.monotonic() - self.since:.1f} s",
                  file=sys.stderr, flush=True)
        self.since = None


class WebcamSource:
    live = True

    def __init__(self, index: int | str = 0, capture: tuple[int, int] | None = CAPTURE, width: int = OUT_WIDTH,
                 persist: bool = False):
        self.index, self.capture, self.width, self.persist = index, capture, width, persist
        self.raw = capture is not None
        self.cap = None
        self.framing: Framing | None = None
        self.gap = GapLog(f"camera {index}")
        try:
            self._open()
        except RuntimeError:
            if not persist:
                raise
            self.gap.tick()

    def _open(self) -> None:
        self.cap = open_capture(self.index, self.capture)
        self.framing = capture_framing(self.capture, captured_size(self.cap))

    def frames(self) -> Iterator[VideoFrame | None]:
        """Ends when the camera stops giving images; ``persist``: reopens it instead (None every ``IDLE_S``)."""
        i = 0
        while True:
            if self.cap is None:  # persist: reopen
                yield None
                time.sleep(IDLE_S)
                try:
                    self._open()
                except RuntimeError:
                    self.gap.tick()
                    continue
            ok, image = self.cap.read()
            stamp = time.monotonic()
            if not ok:
                if not self.persist:
                    return
                self.cap.release()
                self.cap = None
                self.gap.tick(stamp)
                continue
            jpeg = None
            if self.raw:
                image, jpeg = decode(image)
                if image is None:  # a corrupt MJPG frame
                    continue
            self.gap.end()
            yield VideoFrame(scale_to_width(image, self.width), stamp, i, jpeg, self.framing)
            i += 1

    def close(self):
        if self.cap is not None:
            self.cap.release()


class RosImageSource:
    """sensor_msgs/CompressedImage frames from a ROS2 topic (``x2u.camera.node``), newest only: a slow consumer
    skips frames instead of lagging. Needs ROS2 (``x2u.camera.ros_env.ensure_ros`` before any thread starts).

    ``autostart``: when nobody publishes the topic, run the camera node as a child (ended with this source; with
    ``persist`` started again when it exits and nobody else publishes)."""

    live = True

    def __init__(self, topic: str = ROS_TOPIC, width: int = OUT_WIDTH, autostart: bool = True,
                 first_timeout_s: float = 15.0, timeout_s: float = 3.0, persist: bool = False):
        from x2u.camera.ros_env import import_rclpy

        rclpy = import_rclpy()
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage

        self.topic, self.width = topic, width
        self.first_timeout_s, self.timeout_s = first_timeout_s, timeout_s
        self.persist = persist
        self.gap = GapLog(topic)
        self.rclpy = rclpy
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node("x2u_camera_sub", context=self.context)
        self.cond = threading.Condition()
        self.latest: tuple[bytes, float] | None = None
        self.count = 0
        self.interrupted = False
        self.node.create_subscription(CompressedImage, topic, self._on_image, qos_profile_sensor_data)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.spinner = threading.Thread(target=self._spin, name="x2u-ros-camera", daemon=True)
        self.spinner.start()
        self.child: subprocess.Popen | None = None
        if autostart and not self._wait_publisher(2.0):
            self._start_node()

    def _start_node(self) -> None:
        self._node_at = time.monotonic()
        self.child = subprocess.Popen([sys.executable, "-m", "x2u.camera.node", "--topic", self.topic],
                                      stdout=sys.stderr, start_new_session=True)
        print(f"[x2u] nobody publishes {self.topic}: started the camera node (pid {self.child.pid})",
              file=sys.stderr, flush=True)

    def _spin(self):
        try:
            self.executor.spin()
        except Exception:  # the context was shut down
            pass

    def _wait_publisher(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.node.count_publishers(self.topic):
                return True
            time.sleep(0.1)
        return False

    def _on_image(self, msg):
        st = msg.header.stamp
        age = max(0.0, time.time() - (st.sec + st.nanosec * 1e-9)) if st.sec else 0.0
        with self.cond:
            self.latest = (bytes(msg.data), time.monotonic() - age)
            self.count += 1
            self.cond.notify_all()

    def frames(self) -> Iterator[VideoFrame | None]:
        """Ends when no image arrives for ``timeout_s`` (``first_timeout_s`` for the first one), or on ``interrupt``;
        ``persist``: keeps waiting instead (None every ``IDLE_S``, the gap logged after that timeout)."""
        import cv2

        i, seen, last = 0, self.count, time.monotonic()
        while True:
            with self.cond:
                wait = self.first_timeout_s if i == 0 else self.timeout_s
                got = self.cond.wait_for(lambda: self.count != seen or self.interrupted,
                                         timeout=IDLE_S if self.persist else wait)
                if self.interrupted:
                    return
                if got:
                    jpeg, stamp = self.latest
                    seen = self.count
            if not got:
                if not self.persist:
                    print(f"[x2u] no image on {self.topic} for {wait:.0f} s", file=sys.stderr, flush=True)
                    return
                if time.monotonic() - last >= wait:
                    self.gap.tick()
                    if (self.child is not None and self.child.poll() is not None
                            and time.monotonic() - self._node_at >= WAIT_LOG_S
                            and not self.node.count_publishers(self.topic)):
                        self._start_node()  # our camera node exited (e.g. the camera was unplugged)
                yield None
                continue
            last = time.monotonic()
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            self.gap.end()
            h, w = image.shape[:2]
            framing = (Framing("full", (w, h)) if (w, h) == CAPTURE else
                       Framing("unknown", (w, h), f"the camera node publishes {w}x{h}, not the full "
                               f"{CAPTURE[0]}x{CAPTURE[1]}"))
            yield VideoFrame(scale_to_width(image, self.width), stamp, i, jpeg, framing)
            i += 1

    def interrupt(self):
        """From another thread: ``frames`` ends now instead of waiting for an image (``close`` is still needed)."""
        with self.cond:
            self.interrupted = True
            self.cond.notify_all()

    def close(self):
        self.executor.shutdown(timeout_sec=1.0)
        self.spinner.join(timeout=2.0)  # a spin thread still in rcl at exit aborts the process
        self.node.destroy_node()
        if self.context.ok():
            self.rclpy.shutdown(context=self.context)
        if self.child is not None and self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.child.kill()


class VideoFileSource:
    def __init__(self, path: Path, realtime: bool = False):
        import cv2

        if not path.is_file():
            raise FileNotFoundError(path)
        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.path = path
        self.live = realtime

    def frames(self) -> Iterator[VideoFrame]:
        i = 0
        start = time.monotonic()
        while True:
            if self.live:  # pace to the video's frame rate; drop frames if we fall behind
                due = start + i / self.fps
                now = time.monotonic()
                if now < due:
                    time.sleep(due - now)
                elif now - due > 1.0 / self.fps:
                    skip = int((now - due) * self.fps)
                    for _ in range(skip):
                        self.cap.grab()
                    i += skip
            ok, image = self.cap.read()
            if not ok:
                return
            yield VideoFrame(image, time.monotonic() if self.live else i / self.fps, i)
            i += 1

    def close(self):
        self.cap.release()
