"""USB camera -> ROS2 ``sensor_msgs/CompressedImage``: the camera's own MJPG bytes, not decoded or re-encoded.

    <x2motion>/.venv-live/bin/python -m x2u.camera.node [--device DEV] [--size 1280x1024] [--fps 30] [--topic T]

Run it on the machine the camera is plugged into; every other process (the arena's bridge, ``x2u-calib``, other
machines over DDS with the same ROS_DOMAIN_ID) subscribes to ``--topic``. QoS: sensor data (best effort, newest
frame only); header.stamp is the capture time (wall clock).

Measured on the 3090 desktop (2026-11-23): 30 fps published and received, ~162 KB per frame (4.8 MB/s), 0.8 ms
from publish to the subscriber's callback. ``msg.data`` is filled from an ``array.array``: a ``bytes`` value costs
6 ms per frame (rclpy checks every element).

The message carries no image size, so a camera giving another mode than ``--size`` (each frame's JPEG header is
read) is logged at error level every ``SIZE_ERROR_EVERY_S`` while it lasts: the zone and camera calibrations are
for the asked view.
"""

from __future__ import annotations

import argparse
import array
import math
import signal
import sys
import time

from x2u.camera.ros_env import ensure_ros

DEVICE = "/dev/v4l/by-id/usb-Generic_USB_Camera_YHTek-video-index0"
SIZE_ERROR_EVERY_S = 10.0
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG's SOF header, None when there is none."""
    i, n = 2, len(data)
    if data[:2] != b"\xff\xd8":
        return None
    while i + 9 <= n:
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker in _SOF:
            return int.from_bytes(data[i + 7:i + 9], "big"), int.from_bytes(data[i + 5:i + 7], "big")
        if marker == 0xDA:  # scan data before any SOF
            return None
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    return None


class SizeCheck:
    """Each frame's size against the asked one: ``(level, message)`` to log, else None. A wrong size is reported
    every ``every_s`` while it lasts, its end once."""

    def __init__(self, asked: tuple[int, int] | None, every_s: float = SIZE_ERROR_EVERY_S):
        self.asked, self.every_s = asked, every_s
        self.got = asked
        self._logged = -math.inf

    def __call__(self, data: bytes, now: float) -> tuple[str, str] | None:
        if self.asked is None:
            return None
        self.got = jpeg_size(data[:65536]) or self.got
        if self.got != self.asked:
            if now - self._logged < self.every_s:
                return None
            self._logged = now
            return "error", (f"asked the camera for {self.asked[0]}x{self.asked[1]} MJPG, it gives "
                             f"{self.got[0]}x{self.got[1]}: the zone and camera calibrations do not fit these frames "
                             "(check --size and the camera's modes: v4l2-ctl --list-formats-ext)")
        if self._logged > -math.inf:
            self._logged = -math.inf
            return "info", f"the camera gives {self.got[0]}x{self.got[1]} as asked again"
        return None


def main(argv=None) -> int:
    from x2u.live.sources import CAPTURE_FPS, ROS_TOPIC, open_capture, parse_capture

    parser = argparse.ArgumentParser(description="USB camera -> ROS2 CompressedImage (raw MJPG)")
    parser.add_argument("--device", default=DEVICE, help="V4L2 device (path or index)")
    parser.add_argument("--size", default="1280x1024", help="MJPG mode; the full sensor is 1280x1024")
    parser.add_argument("--fps", type=float, default=CAPTURE_FPS)
    parser.add_argument("--topic", default=ROS_TOPIC)
    parser.add_argument("--frame-id", default="x2u_camera")
    args = parser.parse_args(argv)
    ensure_ros()
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage

    device = int(args.device) if args.device.isdigit() else args.device
    cap = open_capture(device, parse_capture(args.size), args.fps)
    rclpy.init()
    node = rclpy.create_node("x2u_camera")
    pub = node.create_publisher(CompressedImage, args.topic, qos_profile_sensor_data)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    print(f"[x2u.camera] {args.device} {args.size} MJPG -> {args.topic}", file=sys.stderr, flush=True)
    check = SizeCheck(parse_capture(args.size))
    n, since = 0, time.monotonic()
    try:
        while not stop:
            ok, buf = cap.read()
            wall = time.time_ns()
            if not ok:
                if stop:  # a signal interrupted the read
                    break
                print("[x2u.camera] the camera stopped giving images", file=sys.stderr, flush=True)
                return 1
            if buf.ndim != 2:
                print("[x2u.camera] the driver decoded the frame (no MJPG bytes): use an MJPG --size",
                      file=sys.stderr, flush=True)
                return 1
            msg = CompressedImage()
            msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(wall, 1_000_000_000)
            msg.header.frame_id = args.frame_id
            msg.format = "jpeg"
            data = buf.reshape(-1).tobytes()
            msg.data = array.array("B", data)
            pub.publish(msg)
            n += 1
            now = time.monotonic()
            report = check(data, now)
            if report:
                getattr(node.get_logger(), report[0])(report[1])
            if now - since >= 10.0:
                print(f"[x2u.camera] {n / (now - since):.1f} fps, {len(msg.data) // 1024} KB/frame, "
                      f"{node.count_subscribers(args.topic)} subscriber(s)", file=sys.stderr, flush=True)
                n, since = 0, now
    finally:
        cap.release()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
