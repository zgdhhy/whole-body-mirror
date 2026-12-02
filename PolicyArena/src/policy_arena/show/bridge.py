"""The x2motion bridge of ``arena show``: camera / video -> x2motion's real-time line -> reference frames and camera
images over separate local sockets.

It runs in x2motion's own environment (``.venv-live``: Python 3.10, x2u, MediaPipe, OpenCV, onnxruntime-gpu), which
the arena's must not take on, as a child process of the arena (``show/link.py``)::

    <x2motion>/.venv-live/bin/python -I bridge.py --fd N --camera-fd M --source webcam:0 --perception mediapipe

so this module imports only the standard library and numpy at the top: cv2 and x2u are imported by the x2u source
when it starts, and the arena imports this same file for the protocol. Never import policy_arena here.

The bridge mirrors ``x2u.live.run.run_live``: a capture loop runs perception + IK on every image
(``LivePipeline.process``) and a 50 Hz thread sends the newest pose (``LivePipeline.reference_frame``). Sources:

* ``webcam:N`` / ``ros[:TOPIC]`` / ``video:PATH`` (x2motion; a camera's full view scaled to 640 wide, ``--camera-capture``;
  ``ros`` subscribes to ``x2u.camera.node``, started here when nobody publishes it; a video plays at its own rate, like
  a camera, and loops with ``--loop``);
* ``replay:NPZ`` (numpy only): an x2motion clip (``docs/contracts/clip_npz.md``) played at 50 Hz, for tests and demos
  without a camera.

Wire protocol (both directions): a header ``<4sHHI`` (magic, version, type, payload length) and the payload.
CAMERA uses the preview socket when supplied. If it backs up, only the newest waiting image is kept.
bridge -> arena:

* HELLO   JSON: joint_names, source, perception, root_translation, heading, pid
* FRAME   FRAME_HEAD (stamp_ns, seq, valid, heading_epoch, sample_age_ms) + float32 [2J + 13 (+ 2)]: joint_pos J,
          joint_vel J, root_pos 3, root_quat 4 (wxyz), root_lin_vel_w 3, root_ang_vel_w 3, and with --contact image
          the feet planted in the image 2 (left, right; M2)
* CAMERA  CAMERA_HEAD (capture stamp_ns, meta length) + meta JSON + JPEG. meta: index, width, height, tracking,
          valid, perception, landmarks ([[x, y, visibility] * 33], normalised image coordinates, MediaPipe) or null,
          bbox ([x0, y0, x1, y1] normalised, PEAR) or null, process_ms;
          video_frame, video_frames and video_pid for a video with a known length
* STATS   JSON, every second (also the heartbeat): camera_fps, accepted_ratio, ik_ms, capture_to_pose_ms, frames, and
          from the live pipeline: still, level (M1 levelling state and angles), floor (floor calibration state);
          video_frame (one-based) and video_frames for a video with a known length; camera: "ok" | "waiting" (a live
          camera gives no images: the bridge keeps waiting for it, see below) and, waiting, camera_wait_s
* EOS     JSON: reason, looping (a video ended; a live camera never ends the bridge: a gap, e.g. the camera node
          restarting after a USB replug, is waited out with STATS camera "waiting" while the frames turn invalid)
* ERROR   JSON: message, fatal
* ZONE    JSON (with --zone-file): the standing zone (x2u.zone.tracker.ZoneTracker.snapshot: calibrated, error, state,
          actor_id, present, bbox, crop_x, quad, ... normalised to the image) when it changes, at least once a second

arena -> bridge: COMMAND JSON {"command": "rezero_heading" | "quit"} or {"command": "round", "state": "idle" |
"running"} (between rounds PEAR follows the person the zone locked). The bridge ends when told to quit, on SIGTERM
or when the arena's end of the socket closes (it never outlives the arena).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"X2SB"
VERSION = 1
HEADER = struct.Struct("<4sHHI")
FRAME_HEAD = struct.Struct("<QIBxHf")  # stamp_ns, seq, valid, (pad), heading_epoch, sample_age_ms
CAMERA_HEAD = struct.Struct("<QI")  # capture stamp_ns, meta length
MAX_PAYLOAD = 16 * 1024 * 1024

HELLO, FRAME, CAMERA, STATS, EOS, ERROR, ZONE = 1, 2, 3, 4, 5, 6, 7
COMMAND = 16

OUTPUT_HZ = 50.0
# A small grey JPEG (16 x 9): the replay source's camera image.
BLANK_JPEG = bytes.fromhex(
    "ffd8ffe000104a46494600010100000100010000ffdb0043000d090a0b0a080d0b0a0b0e0e0d0f13201513121213271c1e17202e2931302e"
    "292d2c333a4a3e333646372c2d405741464c4e525352323e5a615a50604a51524fffdb0043010e0e0e131113261515264f352d354f4f4f4f"
    "4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4fffc00011080009001003"
    "012200021101031101ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b510000201030302040305"
    "0504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a2526272829"
    "2a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a9293949596979899"
    "9aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9"
    "faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b5110002010204040304070504040001027700"
    "0102031104052131061241510761711322328108144291a1b1c109233352f0156272d10a162434e125f11718191a262728292a3536373839"
    "3a434445464748494a535455565758595a636465666768696a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6"
    "a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c030100"
    "02110311003f00e5e8a28aa11fffd9")


# ---------------------------------------------------------------------- protocol


class ProtocolError(ValueError):
    pass


def pack(kind: int, payload: bytes = b"") -> bytes:
    return HEADER.pack(MAGIC, VERSION, kind, len(payload)) + payload


def pack_json(kind: int, value: dict) -> bytes:
    return pack(kind, json.dumps(value, separators=(",", ":")).encode())


class Reader:
    """Reassembles messages from a byte stream (any chunking)."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes) -> list[tuple[int, bytes]]:
        self.buf += data
        out = []
        while len(self.buf) >= HEADER.size:
            magic, version, kind, length = HEADER.unpack_from(self.buf)
            if magic != MAGIC:
                raise ProtocolError(f"bad magic {bytes(magic)!r}")
            if version != VERSION:
                raise ProtocolError(f"protocol version {version}, expected {VERSION}")
            if length > MAX_PAYLOAD:
                raise ProtocolError(f"message of {length} bytes")
            end = HEADER.size + length
            if len(self.buf) < end:
                break
            out.append((kind, bytes(self.buf[HEADER.size:end])))
            del self.buf[:end]
        return out


@dataclass
class WireFrame:
    """One reference frame as it arrives (x2motion's ReferenceFrame plus the bridge's bookkeeping)."""

    stamp_ns: int
    seq: int
    valid: bool
    heading_epoch: int
    sample_age_ms: float
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_pos_w: np.ndarray
    root_quat_w: np.ndarray
    root_lin_vel_w: np.ndarray
    root_ang_vel_w: np.ndarray
    contact: np.ndarray | None = None  # (2,) left/right foot planted in the image (M2), when estimated


def pack_frame(stamp_ns: int, seq: int, valid: bool, heading_epoch: int, sample_age_ms: float, joint_pos, joint_vel,
               root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w, contact=None) -> bytes:
    parts = (joint_pos, joint_vel, root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w)
    parts += () if contact is None else (contact,)
    body = np.concatenate([np.asarray(v, np.float64).reshape(-1) for v in parts])
    return pack(FRAME, FRAME_HEAD.pack(int(stamp_ns), int(seq) & 0xFFFFFFFF, int(bool(valid)), int(heading_epoch) & 0xFFFF,
                                       float(sample_age_ms)) + body.astype("<f4").tobytes())


def unpack_frame(payload: bytes, n_joints: int) -> WireFrame:
    stamp, seq, valid, epoch, age = FRAME_HEAD.unpack_from(payload)
    body = np.frombuffer(payload, "<f4", offset=FRAME_HEAD.size).astype(np.float64)
    J = n_joints
    if body.size not in (2 * J + 13, 2 * J + 15):
        raise ProtocolError(f"frame of {body.size} values for {J} joints")
    contact = body[2 * J + 13:].copy() if body.size == 2 * J + 15 else None
    return WireFrame(stamp, seq, bool(valid), epoch, age, body[:J], body[J:2 * J], body[2 * J:2 * J + 3],
                     body[2 * J + 3:2 * J + 7], body[2 * J + 7:2 * J + 10], body[2 * J + 10:2 * J + 13], contact)


def pack_camera(stamp_ns: int, meta: dict, jpeg: bytes) -> bytes:
    m = json.dumps(meta, separators=(",", ":")).encode()
    return pack(CAMERA, CAMERA_HEAD.pack(int(stamp_ns), len(m)) + m + jpeg)


def unpack_camera(payload: bytes) -> tuple[int, dict, bytes]:
    stamp, n = CAMERA_HEAD.unpack_from(payload)
    start = CAMERA_HEAD.size
    return stamp, json.loads(payload[start:start + n]), payload[start + n:]


# ---------------------------------------------------------------------- the bridge process


def ranges(spec: str) -> list[tuple[int, int]]:
    """'10-20,40-45' -> [(10, 20), (40, 45)] (inclusive sequence ranges)."""
    out = []
    for part in filter(None, (p.strip() for p in (spec or "").split(","))):
        a, _, b = part.partition("-")
        out.append((int(a), int(b or a)))
    return out


def in_ranges(seq: int, spans: list[tuple[int, int]]) -> bool:
    return any(a <= seq <= b for a, b in spans)


class Link:
    """Reference and command traffic on the main socket, with an independent preview writer."""

    def __init__(self, sock: socket.socket, camera_sock: socket.socket | None = None):
        self.sock = sock
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.rezero = threading.Event()
        self.round = "idle"  # the show's round (COMMAND round)
        self.camera_sock = camera_sock
        self._camera_ready = threading.Condition()
        self._pending_camera: bytes | None = None
        self._camera_thread = None
        if camera_sock is not None:
            self._camera_thread = threading.Thread(target=self._write_camera, args=(camera_sock,),
                                                   name="bridge-preview", daemon=True)
            self._camera_thread.start()
        threading.Thread(target=self._read, name="bridge-commands", daemon=True).start()

    def send(self, data: bytes) -> None:
        if self.stop.is_set():
            return
        try:
            with self.lock:
                self.sock.sendall(data)
        except OSError:  # the arena is gone
            self.stop.set()

    def send_camera(self, data: bytes) -> None:
        if self.camera_sock is None:  # standalone bridge invocations without --camera-fd
            self.send(data)
            return
        with self._camera_ready:
            if not self.stop.is_set():
                self._pending_camera = data
                self._camera_ready.notify()

    def _write_camera(self, sock: socket.socket) -> None:
        try:
            while True:
                with self._camera_ready:
                    self._camera_ready.wait_for(lambda: self.stop.is_set() or self._pending_camera is not None)
                    if self.stop.is_set():
                        return
                    data, self._pending_camera = self._pending_camera, None
                sock.sendall(data)
        except OSError:
            pass  # the preview is optional; keep sending reference frames

    def close(self) -> None:
        self.stop.set()
        with self._camera_ready:
            self._camera_ready.notify_all()
        for sock in (self.sock, self.camera_sock):
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                sock.close()
        if self._camera_thread is not None:
            self._camera_thread.join()

    def _read(self) -> None:
        reader = Reader()
        try:
            while not self.stop.is_set():
                data = self.sock.recv(65536)
                if not data:
                    break
                for kind, payload in reader.feed(data):
                    if kind != COMMAND:
                        continue
                    command = json.loads(payload)
                    name = command.get("command")
                    if name == "rezero_heading":
                        self.rezero.set()
                    elif name == "round" and command.get("state") in ("idle", "running"):
                        self.round = command["state"]
                    elif name == "quit":
                        self.stop.set()
        except (OSError, ValueError):
            pass
        self.stop.set()


class Stats:
    def __init__(self):
        self.camera = 0
        self.accepted = 0
        self.frames = 0
        self.since = time.monotonic()

    def report(self, extra: dict) -> dict:
        now = time.monotonic()
        span = max(now - self.since, 1e-6)
        out = {"camera_fps": self.camera / span, "accepted_ratio": self.accepted / self.camera if self.camera else None,
               "frame_hz": self.frames / span, **extra}
        self.camera = self.accepted = self.frames = 0
        self.since = now
        return out


def run_replay(args, link: Link) -> None:
    """``replay:NPZ``: an x2motion clip at 50 Hz (numpy only)."""
    clip = np.load(Path(args.source[len("replay:"):]).expanduser(), allow_pickle=False)
    names = [str(n) for n in clip["joint_names"]]
    fps = float(np.asarray(clip["fps"]).reshape(-1)[0])
    arrays = {k: np.asarray(clip[k], np.float64) for k in
              ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w")}
    T = len(arrays["joint_pos"])
    link.send(pack_json(HELLO, {"joint_names": names, "source": args.source, "perception": "replay",
                                "root_translation": args.root_translation, "heading": args.heading, "pid": os.getpid()}))
    drop, stall = ranges(args.drop), ranges(args.stall)
    period, start = 1.0 / OUTPUT_HZ, time.monotonic()
    seq, epoch, stats, stats_at, camera_at = 0, 0, Stats(), start, 0.0
    while not link.stop.is_set():
        seq += 1
        if link.rezero.is_set():
            link.rezero.clear()
            epoch += 1
        t = (seq - 1) * period
        i = int(t * fps)
        if i >= T and not args.loop:
            link.send(pack_json(EOS, {"reason": "video_end", "looping": False}))
            break
        i %= T
        root = arrays["root_pos_w"][i].copy()
        if not args.root_translation:
            root[:2] = 0.0
        now = time.monotonic()
        if not in_ranges(seq, stall):
            if not in_ranges(seq, drop):
                link.send(pack_frame(time.time_ns(), seq, True, epoch, 0.0, arrays["joint_pos"][i], arrays["joint_vel"][i],
                                     root, arrays["root_quat_w"][i], arrays["root_lin_vel_w"][i], arrays["root_ang_vel_w"][i]))
                stats.frames += 1
            if args.camera_fps > 0 and now - camera_at >= 1.0 / args.camera_fps:
                camera_at = now
                stats.camera += 1
                stats.accepted += 1
                link.send_camera(pack_camera(time.time_ns(), {"index": seq, "width": 16, "height": 9, "tracking": True,
                                                              "valid": True, "perception": "replay", "landmarks": None,
                                                              "bbox": None, "process_ms": 0.0}, BLANK_JPEG))
            if now - stats_at >= 1.0:
                stats_at = now
                link.send(pack_json(STATS, stats.report({"ik_ms": None, "capture_to_pose_ms": None, "seq": seq})))
        else:
            stats_at = now  # a stall sends nothing, not even the heartbeat
        delay = start + seq * period - time.monotonic()
        if delay > 0:
            link.stop.wait(delay)


class Overlay:
    """Captures what the camera overlay draws from x2u's perception objects without changing their results."""

    def __init__(self, percep):
        self.percep = percep
        self.landmarks = None
        if getattr(percep, "name", "") == "mediapipe":
            inner = percep.landmarker
            overlay = self

            class Landmarker:
                def detect_for_video(self, image, ms):
                    result = inner.detect_for_video(image, ms)
                    lms = result.pose_landmarks[0] if result.pose_landmarks else None
                    overlay.landmarks = None if lms is None else [
                        [round(float(p.x), 4), round(float(p.y), 4), round(float(p.visibility or 0.0), 3)] for p in lms]
                    return result

                def __getattr__(self, name):
                    return getattr(inner, name)

            percep.landmarker = Landmarker()

    def bbox(self, width: int, height: int):
        box = getattr(getattr(self.percep, "pear", None), "bbox", None)
        if box is None:
            return None
        x0, y0, x1, y1 = (float(v) for v in box)
        return [x0 / width, y0 / height, x1 / width, y1 / height]


def reference_message(pipe, now: float, stamp_ns: int) -> bytes | None:
    """The FRAME of a 50 Hz tick: x2u's reference frame with its own heading epoch (the pose and its epoch are read
    together, so a pose in the new heading never goes out with the old epoch), None before the first pose."""
    f = pipe.reference_frame(now, stamp_ns)
    if f is None:
        return None
    latest = pipe.state.latest
    age = (now - latest.stamp_s) * 1000 if latest is not None else 0.0
    return pack_frame(f.stamp_ns, f.seq, f.valid, f.heading_epoch, age, f.joint_pos, f.joint_vel, f.root_pos_w,
                      f.root_quat_w, f.root_lin_vel_w, f.root_ang_vel_w, f.contact)


def run_x2u(args, link: Link) -> None:
    import cv2

    from x2u.core.robot import load_robot
    from x2u.live.pipeline import LivePipeline
    from x2u.live.run import make_perception
    from x2u.live.sources import parse_source

    robot = load_robot()
    # A video was not shot by the site's camera from where it stands now: auto calibrates live sources only.
    calib = args.camera_calib
    if calib == "auto" and args.source.startswith("video:"):
        calib = "off"
    percep = make_perception(args.perception, args.camera_pitch_deg, args.allow_cpu, args.camera_hfov_deg, calib,
                             roll_deg=args.camera_roll_deg)
    overlay = Overlay(percep)
    # M2 and M6 need the camera-frame joints (PEAR)
    contact = args.contact if hasattr(percep, "last_obs") else "off"
    zone = args.zone if hasattr(percep, "last_obs") else "off"
    pipe = LivePipeline(robot, percep, heading=args.heading, smoothing=args.smoothing,
                        root_translation=args.root_translation, level=args.level, contact=contact, zone=zone,
                        level_still=args.level_still == "on", floor=args.floor if contact == "image" else "ankle",
                        level_track_s=args.level_track_s, level_max_deg=args.level_max_deg)
    actors = None  # the standing zone: rounds start on it, PEAR follows its person between rounds
    if args.zone_file:
        if hasattr(percep, "attach_zone"):
            from x2u.zone.tracker import DEFAULT_TUNING, DEFAULT_ZONE, ZoneTracker

            actors = ZoneTracker(DEFAULT_ZONE if args.zone_file == "default" else args.zone_file,
                                 DEFAULT_TUNING if args.zone_tuning == "default" else args.zone_tuning or None)
            percep.attach_zone(actors)
        else:
            link.send(pack_json(ZONE, {"calibrated": False, "error": "the standing zone needs PEAR"}))
    is_video = args.source.startswith("video:")
    src = parse_source(args.source, realtime=True, capture=args.camera_capture, persist=not is_video)
    frame_count = src.cap.get(cv2.CAP_PROP_FRAME_COUNT) if is_video else 0
    video_frames = int(frame_count) if np.isfinite(frame_count) and frame_count > 0 else 0
    pid = os.getpid()
    link.send(pack_json(HELLO, {"joint_names": list(robot.joint_names), "source": args.source, "perception": args.perception,
                                "root_translation": args.root_translation, "heading": args.heading, "pid": pid}))
    stats = Stats()

    def output() -> None:
        period, next_t = 1.0 / OUTPUT_HZ, time.monotonic()
        while not link.stop.is_set():
            data = reference_message(pipe, time.monotonic(), time.time_ns())
            if data is not None:
                link.send(data)
                stats.frames += 1
            next_t += period
            link.stop.wait(max(0.0, next_t - time.monotonic()))

    clock = threading.Thread(target=output, name="bridge-output", daemon=True)
    clock.start()
    stats_at = camera_at = zone_at = 0.0
    zone_sent = None
    image_at = time.monotonic()  # the newest camera image (a gap: STATS camera "waiting")
    try:
        while not link.stop.is_set():
            for vf in src.frames():
                if link.stop.is_set():
                    break
                if vf is None:  # a live camera's gap (the source keeps waiting / reopening): keep the heartbeat
                    now = time.monotonic()
                    if now - stats_at >= 1.0:
                        stats_at = now
                        link.send(pack_json(STATS, stats.report({
                            "ik_ms": None, "capture_to_pose_ms": None, "valid": False, **pipe.status(),
                            "camera": "waiting", "camera_wait_s": round(now - image_at, 1)})))
                    continue
                if link.rezero.is_set():
                    link.rezero.clear()
                    pipe.rezero_heading()  # the poses after it carry the new heading_epoch (reference_message)
                started = image_at = time.monotonic()
                ok = pipe.process(vf.image_bgr, vf.stamp_s, wall_start=vf.stamp_s, framing=getattr(vf, "framing", None))
                process_ms = (time.monotonic() - started) * 1000
                stats.camera += 1
                stats.accepted += int(ok)
                now = time.monotonic()
                if actors is not None:
                    actors.lead = link.round == "idle"
                    snap = actors.snapshot()
                    if snap != zone_sent or now - zone_at >= 1.0:
                        zone_sent, zone_at = snap, now
                        link.send(pack_json(ZONE, snap))
                latest = pipe.state.latest
                # as reference_frame: fresh, and the person in the play zone (M6)
                valid = latest is not None and now - latest.stamp_s <= pipe.lost_after_s and latest.inside
                if args.camera_fps > 0 and now - camera_at >= 1.0 / args.camera_fps:
                    camera_at = now
                    img = vf.image_bgr
                    h, w = img.shape[:2]
                    if args.camera_width and max(w, h) > args.camera_width:  # the long side
                        scale = args.camera_width / max(w, h)
                        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
                    good, jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality])
                    if good:
                        meta = {"index": vf.index, "width": img.shape[1], "height": img.shape[0], "tracking": bool(ok),
                                "valid": bool(valid), "perception": args.perception,
                                "landmarks": overlay.landmarks if ok or overlay.landmarks else None,
                                "bbox": overlay.bbox(w, h), "process_ms": round(process_ms, 2)}
                        if video_frames:
                            meta.update(video_frame=vf.index + 1, video_frames=video_frames, video_pid=pid)
                        link.send_camera(pack_camera(time.time_ns(), meta, jpeg.tobytes()))
                if now - stats_at >= 1.0:
                    stats_at = now
                    with pipe.lock:  # x2u keeps every sample's timing: keep the recent ones only
                        st = pipe.state
                        st.ik_ms[:] = st.ik_ms[-200:]
                        st.latency_ms[:] = st.latency_ms[-200:]
                        ik = float(np.median(st.ik_ms[-50:])) if st.ik_ms else None
                        lat = float(np.median(st.latency_ms[-50:])) if st.latency_ms else None
                    extra = {"ik_ms": ik, "capture_to_pose_ms": lat, "valid": bool(valid), **pipe.status(), "camera": "ok"}
                    if video_frames:
                        extra.update(video_frame=vf.index + 1, video_frames=video_frames)
                    link.send(pack_json(STATS, stats.report(extra)))
            else:
                if link.stop.is_set():
                    break
                looping = args.loop and is_video
                link.send(pack_json(EOS, {"reason": "video_end" if is_video else "camera_closed", "looping": looping}))
                if not looping:
                    break
                src.close()
                src = parse_source(args.source, realtime=True, capture=args.camera_capture)
                stats_at = 0.0  # report the first frame of the new loop immediately
    finally:
        link.stop.set()
        clock.join(timeout=1)
        src.close()
        percep.close()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="x2motion bridge of arena show (run by the arena)")
    parser.add_argument("--fd", type=int, required=True, help="file descriptor of the socket to the arena")
    parser.add_argument("--camera-fd", type=int, help="file descriptor of the preview socket to the arena")
    parser.add_argument("--source", default="webcam:0", help="webcam:N | ros[:TOPIC] | video:PATH | replay:NPZ")
    parser.add_argument("--camera-capture", default="1280x1024",
                        help="camera mode (MJPG WxH, scaled to 640 wide) or 'default' (driver mode, cropped)")
    parser.add_argument("--perception", default="mediapipe", choices=["mediapipe", "pear"])
    parser.add_argument("--root-translation", action="store_true")
    parser.add_argument("--heading", default="start", choices=["start", "camera"])
    parser.add_argument("--smoothing", default="auto", choices=["auto", "on", "light", "off"])
    parser.add_argument("--level", default="off", choices=["off", "com", "auto"],
                        help="M1: gravity levelling (auto: com without a camera calibration, off with one)")
    parser.add_argument("--contact", default="off", choices=["off", "image"], help="M2: foot contact from the image")
    parser.add_argument("--zone", default="off", choices=["off", "feet"], help="M6: the play zone")
    parser.add_argument("--level-still", default="on", choices=["off", "on"],
                        help="M1: calibrate the levelling only while the person stands still")
    parser.add_argument("--floor", default="ankle", choices=["ankle", "calib"],
                        help="M1: pelvis height from the lowest ankle every frame, or from a floor calibrated at the start")
    parser.add_argument("--zone-file", default="", help="the standing zone, actor_zone.yaml ('default': x2motion's "
                        "calibration/actor_zone; '': none; PEAR only)")
    parser.add_argument("--zone-tuning", default="default",
                        help="its actor_tuning.yaml ('': 1113's defaults with x2u's association gates and gap_hold_s)")
    parser.add_argument("--camera-pitch-deg", type=float, default=0.0)
    parser.add_argument("--camera-roll-deg", type=float, default=0.0, help="camera turned about its axis, + = right side down")
    parser.add_argument("--level-track-s", type=float, default=0.0,
                        help="M1: after the calibration keep levelling on still frames with this time constant (0: hold)")
    parser.add_argument("--level-max-deg", type=float, default=None,
                        help="M1: bound of the levelling correction (default: 8 with a camera calibration, 30 without)")
    parser.add_argument("--camera-hfov-deg", type=float, default=70.0)
    parser.add_argument("--camera-calib", default="auto", help="off | auto (x2motion's calibration/camera/camera.yaml "
                        "when present; not for video: sources) | camera.yaml path; replaces pitch / hfov")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--camera-width", type=int, default=640, help="long side of the sent camera images (px)")
    parser.add_argument("--camera-fps", type=float, default=20.0)
    parser.add_argument("--jpeg-quality", type=int, default=70)
    parser.add_argument("--loop", action="store_true", help="restart a video (or replay clip) at its end")
    parser.add_argument("--drop", default="", help="replay only: sequence ranges not sent, e.g. 10-20,40-45")
    parser.add_argument("--stall", default="", help="replay only: sequence ranges with no message at all")
    args = parser.parse_args(argv)
    if args.source == "ros" or args.source.startswith("ros:"):
        from x2u.camera.ros_env import ensure_ros

        ensure_ros()  # may re-execute this process with ROS2's environment: before any thread starts
    os.dup2(2, 1)  # library prints go to the log (stderr), never anywhere else
    camera_sock = socket.socket(fileno=args.camera_fd) if args.camera_fd is not None else None
    link = Link(socket.socket(fileno=args.fd), camera_sock)
    signal.signal(signal.SIGTERM, lambda *_: link.stop.set())
    signal.signal(signal.SIGINT, lambda *_: link.stop.set())
    code = 0
    try:
        if args.source.startswith("replay:"):
            run_replay(args, link)
        else:
            run_x2u(args, link)
    except Exception as e:  # reported to the page, then the process ends
        import traceback

        traceback.print_exc()
        link.send(pack_json(ERROR, {"message": f"{type(e).__name__}: {e}", "fatal": True}))
        code = 2
    finally:
        link.close()
    return code


if __name__ == "__main__":
    sys.exit(main())
