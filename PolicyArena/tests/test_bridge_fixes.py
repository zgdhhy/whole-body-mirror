"""The x2motion bridge without x2motion: the heading epoch travels with its pose, and a live camera's gap keeps the
bridge up (STATS camera "waiting") instead of ending it. x2u and cv2 are fakes here."""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import types
from types import SimpleNamespace

import numpy as np

from policy_arena.show import bridge as wire

J = 3


def _frame(epoch: int, valid: bool = True):
    z = np.zeros(J)
    return SimpleNamespace(stamp_ns=5, seq=7, valid=valid, heading_epoch=epoch, joint_pos=z, joint_vel=z,
                           root_pos_w=np.zeros(3), root_quat_w=np.array([1.0, 0, 0, 0]), root_lin_vel_w=np.zeros(3),
                           root_ang_vel_w=np.zeros(3), contact=None)


class FakePipe:
    lost_after_s = 0.5

    def __init__(self, **_):
        self.lock = threading.Lock()
        self.state = SimpleNamespace(latest=None, ik_ms=[], latency_ms=[])
        self.processed = []
        self.epoch = 0

    def process(self, image, stamp_s, wall_start=None, framing=None):
        self.processed.append((stamp_s, framing))
        self.state.latest = SimpleNamespace(stamp_s=stamp_s, inside=True)
        return True

    def rezero_heading(self):
        self.epoch += 1

    def reference_frame(self, now, stamp_ns):
        return None if self.state.latest is None else _frame(self.epoch + 40)

    def status(self):
        return {"still": False, "level": None, "floor": None}


def test_reference_message_sends_the_poses_own_heading_epoch():
    pipe = FakePipe()
    assert wire.reference_message(pipe, 1.0, 5) is None
    pipe.state.latest = SimpleNamespace(stamp_s=0.9, inside=True)
    (kind, payload), = wire.Reader().feed(wire.reference_message(pipe, 1.0, 5))
    f = wire.unpack_frame(payload, J)
    assert kind == wire.FRAME and f.heading_epoch == 40 and abs(f.sample_age_ms - 100.0) < 1e-3


def _args(**changes):
    args = argparse.Namespace(camera_calib="off", source="ros:/x2u/camera/image_raw/compressed", perception="pear",
                              camera_pitch_deg=0.0, allow_cpu=False, camera_hfov_deg=70.0, camera_roll_deg=0.0, contact="off",
                              zone="off", heading="start", smoothing="auto", root_translation=False, level="off", level_still="on",
                              floor="ankle", level_track_s=0.0, level_max_deg=None, zone_file="", zone_tuning="default",
                              camera_capture="1280x1024", camera_fps=0.0, camera_width=640, jpeg_quality=70,
                              loop=False)
    vars(args).update(changes)
    return args


def _fake_x2u(monkeypatch, source_factory, pipes):
    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)

    def make_pipe(*a, **kw):
        pipes.append(FakePipe())
        return pipes[-1]

    module("cv2", CAP_PROP_FRAME_COUNT=7)
    for name in ("x2u", "x2u.core", "x2u.live"):
        module(name)
    module("x2u.core.robot", load_robot=lambda: SimpleNamespace(joint_names=tuple(f"j{k}" for k in range(J))))
    module("x2u.live.pipeline", LivePipeline=make_pipe)
    module("x2u.live.run", make_perception=lambda *a, **kw: SimpleNamespace(name="pear", close=lambda: None))
    module("x2u.live.sources", parse_source=source_factory)


def test_a_live_camera_gap_keeps_the_bridge_up(monkeypatch):
    seen = {}

    class GappySource:
        live = True

        def __init__(self, link):
            self.link = link

        def frames(self):
            yield None  # no image yet: the camera node is restarting
            yield SimpleNamespace(image_bgr=np.zeros((4, 4, 3), np.uint8), stamp_s=time.monotonic(), index=0,
                                  framing="full")
            while not self.link.stop.is_set():  # a gap: the source waits on
                time.sleep(0.01)
                yield None

        def close(self):
            pass

    def parse_source(spec, realtime=False, capture=None, persist=False):
        seen["persist"] = persist
        return GappySource(link)

    pipes: list[FakePipe] = []
    _fake_x2u(monkeypatch, parse_source, pipes)
    ours, theirs = socket.socketpair()
    link = wire.Link(theirs)
    runner = threading.Thread(target=wire.run_x2u, args=(_args(), link), daemon=True)
    runner.start()
    reader, kinds, stats, frames = wire.Reader(), [], [], []
    ours.settimeout(5.0)
    end = time.monotonic() + 5.0
    while time.monotonic() < end and not (frames and len(stats) >= 2):
        for kind, payload in reader.feed(ours.recv(65536)):
            kinds.append(kind)
            if kind == wire.STATS:
                stats.append(json.loads(payload))
            elif kind == wire.FRAME:
                frames.append(wire.unpack_frame(payload, J))
    link.stop.set()
    runner.join(timeout=5)
    link.close()
    ours.close()
    assert not runner.is_alive() and seen["persist"] is True
    assert stats[0]["camera"] == "waiting" and "camera_wait_s" in stats[0] and stats[0]["valid"] is False
    assert all(s["camera"] == "waiting" for s in stats[1:])  # the gap after the image goes on beating
    assert wire.EOS not in kinds and wire.ERROR not in kinds
    assert pipes[0].processed and pipes[0].processed[0][1] == "full"  # the source's framing reaches the pipeline
    assert frames[0].heading_epoch == 40


def test_a_video_source_still_ends_at_its_end(monkeypatch):
    class Video:
        live = True
        cap = SimpleNamespace(get=lambda prop: 1.0)

        def frames(self):
            yield SimpleNamespace(image_bgr=np.zeros((4, 4, 3), np.uint8), stamp_s=time.monotonic(), index=0)

        def close(self):
            pass

    seen = {}

    def parse_source(spec, realtime=False, capture=None, persist=False):
        seen["persist"] = persist
        return Video()

    _fake_x2u(monkeypatch, parse_source, [])
    ours, theirs = socket.socketpair()
    link = wire.Link(theirs)
    wire.run_x2u(_args(source="video:/clip.mp4"), link)
    ours.settimeout(2.0)
    reader, messages = wire.Reader(), []
    link.close()
    while data := ours.recv(65536):
        messages += reader.feed(data)
    ours.close()
    eos = [json.loads(p) for k, p in messages if k == wire.EOS]
    assert seen["persist"] is False and eos == [{"reason": "video_end", "looping": False}]


def test_the_arena_logs_a_camera_gap_once_and_its_end(tmp_path):
    from policy_arena.show.link import BridgeOptions, BridgeProcess

    logs = []
    process = BridgeProcess(tmp_path / "python", BridgeOptions(), on_log=lambda message, kind: logs.append((message, kind)))
    ours, theirs = socket.socketpair()
    for camera in ("ok", "waiting", "waiting", "ok", "ok"):
        theirs.sendall(wire.pack_json(wire.STATS, {"camera": camera}))
    theirs.close()
    process._read(ours, process.generation)
    ours.close()
    assert logs == [("bridge: waiting for the camera (no images)", "warning"), ("bridge: camera images again", "info")]
    assert process.snapshot()["stats"] == {"camera": "ok"}
