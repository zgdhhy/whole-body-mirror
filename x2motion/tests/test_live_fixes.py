"""Live line fixes: re-zero velocities, hold-last-valid, gap-split recording, the video tick clock, K for scaled vs
cropped images, the calibration file's atomic save and a webcam that survives a camera gap."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from x2u.core.motion import validate_clip
from x2u.core.robot import load_robot
from x2u.live import camera_calib, sources
from x2u.live.camera_calib import CameraCalib, Framing
from x2u.live.pipeline import RECORD_GAP_S, LivePipeline
from x2u.live.run import VideoClock

# ---------------------------------------------------------------- pipeline without perception / IK


class FakePerception:
    name = "mediapipe"

    def __init__(self):
        self.last_obs = {"joints_cam": np.zeros((22, 3)), "bbox": None}
        self.root_cam = None

    def __call__(self, image, stamp_s, dt):
        return {"pelvis": (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))}


class FakeZone:
    inside = True

    def update(self, *args):
        return self.inside

    def reset(self):
        pass


@pytest.fixture(scope="module")
def robot():
    return load_robot()


def _pipe(robot, record=False):
    pipe = LivePipeline(robot, FakePerception(), record=record, smoothing="off")
    pipe._root_kp = "pelvis"
    pipe.still.update = lambda *a: False
    pipe.heading.apply = lambda frame, pelvis: frame
    pipe.zone = FakeZone()
    pipe.next_qpos = None
    pipe.retargeter.step = lambda frame, dt, live: pipe.next_qpos
    return pipe


def _qpos(robot, yaw_deg=0.0, z=0.75, joint=0.0):
    q = np.zeros(7 + len(robot.joint_names))  # xy: 0 (no root translation follow)
    q[2] = z
    q[3:7] = Rotation.from_euler("z", yaw_deg, degrees=True).as_quat(scalar_first=True)
    q[7:] = joint
    return q


def _feed(pipe, q, stamp):
    pipe.next_qpos = q
    assert pipe.process(np.zeros((8, 8, 3), np.uint8), stamp)


def test_rezero_zeroes_velocities_until_two_new_samples(robot):
    pipe = _pipe(robot)
    _feed(pipe, _qpos(robot, 0.0), 0.0)
    _feed(pipe, _qpos(robot, 1.0), 1 / 30)
    f = pipe.reference_frame(1 / 30, 0)
    assert f.valid and f.heading_epoch == 0 and 0 < np.abs(f.root_ang_vel_w).max() < 1.0
    pipe.rezero_heading()
    # the first pose of the new heading (yaw jumps by ~170 deg, z by 0.1 m): no velocity against the old one
    _feed(pipe, _qpos(robot, 171.0, z=0.65, joint=0.5), 2 / 30)
    for _ in range(2):
        f = pipe.reference_frame(2 / 30, 0)
        assert f.valid and f.heading_epoch == 1
        assert not f.root_lin_vel_w.any() and not f.root_ang_vel_w.any() and not f.joint_vel.any()
    _feed(pipe, _qpos(robot, 172.0, z=0.65, joint=0.5), 3 / 30)
    f = pipe.reference_frame(3 / 30, 0)
    assert f.valid and np.isclose(f.root_ang_vel_w[2], np.radians(1.0) * 30) and not f.root_lin_vel_w.any()


def test_out_of_zone_and_lost_hold_the_last_valid_pose(robot):
    pipe = _pipe(robot)
    pipe.zone.inside = False
    _feed(pipe, _qpos(robot, joint=0.9), 0.0)
    assert pipe.reference_frame(0.0, 0) is None  # no frame before the first pose in the zone
    pipe.zone.inside = True
    _feed(pipe, _qpos(robot, joint=0.1), 0.1)
    _feed(pipe, _qpos(robot, joint=0.2), 0.2)
    pipe.zone.inside = False
    _feed(pipe, _qpos(robot, joint=0.7, z=0.6), 0.3)
    f = pipe.reference_frame(0.3, 0)
    assert not f.valid and np.allclose(f.joint_pos, 0.2) and f.root_pos_w[2] == 0.75
    assert not f.joint_vel.any() and not f.root_lin_vel_w.any()
    pipe.zone.inside = True
    _feed(pipe, _qpos(robot, joint=0.3), 0.4)
    f = pipe.reference_frame(0.4, 0)
    assert f.valid and np.allclose(f.joint_pos, 0.3) and np.allclose(f.joint_vel, 0.1 / 0.2)
    f = pipe.reference_frame(5.0, 0)  # lost
    assert not f.valid and np.allclose(f.joint_pos, 0.3) and not f.joint_vel.any()


def test_recording_splits_at_gaps(robot):
    pipe = _pipe(robot, record=True)
    stamps = [k / 30 for k in range(31)] + [11.0 + k / 30 for k in range(16)] + [11.5 + 0.9 * RECORD_GAP_S]
    for k, t in enumerate(stamps):
        _feed(pipe, _qpos(robot, joint=0.0 if t < 5 else 0.3), t)
    clips = pipe.recorded_clips()
    assert len(clips) == 2  # the 10 s gap is not a slow slide of the joints from 0 to 0.3
    for clip, _ in clips:
        validate_clip(clip, robot.joint_names)
    assert [len(c["joint_pos"]) for c, _ in clips] == [51, int(np.floor((stamps[-1] - 11.0) * 50 + 1e-6)) + 1]
    assert all(np.ptp(c["joint_pos"], axis=0).max() < 1e-6 for c, _ in clips)
    one = _pipe(robot, record=True)
    for k in range(10):
        _feed(one, _qpos(robot, joint=0.01 * k), k / 30)
    assert len(one.recorded_clips()) == 1


def test_save_session_writes_a_clip_per_segment(robot, tmp_path, monkeypatch):
    from x2u.live import run
    from x2u.offline import manifest

    pipe = _pipe(robot, record=True)
    for k, t in enumerate([0.0, 0.125, 0.25, 5.0, 5.125]):
        _feed(pipe, _qpos(robot, joint=0.01 * k), t)
    monkeypatch.setattr(run, "load_config", lambda: SimpleNamespace(output_root=tmp_path))
    monkeypatch.setattr(manifest, "clip_manifest", lambda name: tmp_path / f"{name}.jsonl")
    paths = run.save_session(pipe, robot, "pear", "ros")
    rows = manifest.read_jsonl(tmp_path / "live_sessions.jsonl")
    assert len(paths) == 2 and [r["clip_id"][-4:] for r in rows] == ["_s01", "_s02"]
    assert [r["frames"] for r in rows] == [13, 7]


# ---------------------------------------------------------------- the video clock


def test_video_ticks_publish_the_newest_frame_at_or_before_the_tick():
    latest, out = {"k": None}, []
    clock = VideoClock(lambda t, ns: out.append((t, ns, latest["k"])))
    fps = 30.0
    for k in range(31):
        clock.before(k / fps)
        latest["k"] = k
        clock.at(k / fps)
    assert len(out) == 51 and out[-1][0] == pytest.approx(1.0)
    for t, ns, k in out:
        assert k == int(np.floor(t * fps + 1e-9)) and ns == round(t * 1e9)


# ---------------------------------------------------------------- K for scaled / cropped images


def _cal():
    K = np.array([[1000.0, 0, 650], [0, 1000.0, 500], [0, 0, 1]])
    return CameraCalib((1280, 1024), K, np.zeros(5), np.eye(3), np.zeros(3))


def test_k_for_scaled_full_frame_and_centre_crop():
    cal = _cal()
    assert np.allclose(cal.K_for((640, 512)), [[500, 0, 325], [0, 500, 250], [0, 0, 1]])  # default: full, scaled
    cal.framing = Framing("crop", (640, 512))  # MJPG 640x512: the centre of the sensor at full resolution
    assert np.allclose(cal.K_for((640, 512)), [[1000, 0, 330], [0, 1000, 244], [0, 0, 1]])
    cal.framing = Framing("crop", (640, 480))  # the driver's default YUYV, scaled to 320 wide
    assert np.allclose(cal.K_for((320, 240)), [[500, 0, 165], [0, 500, 114], [0, 0, 1]])
    cal.framing = Framing("unknown", (640, 512), "asked the camera for 1280x1024, got 640x512")
    with pytest.raises(ValueError, match="unknown whether"):
        cal.K_for((640, 512))
    assert np.allclose(cal.K_for((1280, 1024)), cal.K)  # the calibrated size itself is unambiguous


def test_capture_framing_and_the_pipeline_passes_it_on(robot):
    assert sources.capture_framing((1280, 1024), (1280, 1024)).kind == "full"
    assert sources.capture_framing(None, (640, 480)) == Framing("crop", (640, 480))
    assert sources.capture_framing((640, 512), (640, 512)).kind == "crop"
    odd = sources.capture_framing((1280, 1024), (640, 512))
    assert odd.kind == "unknown" and "got 640x512" in odd.why
    pipe = _pipe(robot)
    pipe.perception.camera = _cal()
    pipe.next_qpos = _qpos(robot)
    pipe.process(np.zeros((8, 8, 3), np.uint8), 0.0, framing=odd)
    assert pipe.perception.camera.framing is odd


def test_camera_calib_save_is_atomic_with_unique_temporaries(tmp_path):
    path = tmp_path / "camera.yaml"
    errors = []

    def writer(n):
        try:
            for k in range(30):
                camera_calib.save({"version": 1, "writer": n, "k": k, "pad": list(range(200))}, path)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    data = yaml.safe_load(path.read_text())
    assert data["k"] == 29 and data["pad"] == list(range(200))
    assert [p.name for p in tmp_path.iterdir()] == ["camera.yaml"]


# ---------------------------------------------------------------- a webcam through a camera gap


class FakeCap:
    def __init__(self, images):
        self.images = list(images)
        self.released = False

    def read(self):
        return (True, self.images.pop(0)) if self.images else (False, None)

    def release(self):
        self.released = True


def test_persistent_webcam_reopens_after_a_gap(monkeypatch):
    image = np.zeros((4, 4, 3), np.uint8)
    opens = [FakeCap([image, image]), RuntimeError("cannot open camera 0"), FakeCap([image])]

    def open_capture(device, capture, fps=30.0):
        item = opens.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(sources, "open_capture", open_capture)
    monkeypatch.setattr(sources, "captured_size", lambda cap: (640, 480))
    monkeypatch.setattr(sources, "IDLE_S", 0.0)
    src = sources.WebcamSource(0, capture=None, width=0, persist=True)
    got = []
    for vf in src.frames():
        got.append(None if vf is None else vf.index)
        if len(got) == 6:
            break
    assert got == [0, 1, None, None, 2, None] and src.framing == Framing("crop", (640, 480))
    # without persist the camera's end is the source's end
    opens[:] = [FakeCap([image])]
    plain = sources.WebcamSource(0, capture=None, width=0)
    assert [vf.index for vf in plain.frames()] == [0]


def test_run_live_keeps_a_camera_through_a_gap_and_ends_a_video(monkeypatch):
    """`x2u camera retarget` opens its camera persistent (a gap yields None: skipped, the clock goes on); a video is
    opened as before and ends at its end."""
    from x2u.live import run

    opened = []

    class FakeSource:
        live = True

        def __init__(self, spec, persist):
            self.spec, self.persist = spec, persist

        def frames(self):
            yield None  # the camera's gap
            yield SimpleNamespace(image_bgr=np.zeros((8, 8, 3), np.uint8), stamp_s=0.0, index=0, framing=None)

        def close(self):
            pass

    def fake_parse(spec, realtime, persist=False):
        opened.append(FakeSource(spec, persist))
        return opened[-1]

    processed = []

    class FakePipe:
        def __init__(self, *a, **k):
            self.state = SimpleNamespace(perception_frames=0, accepted_frames=0, ik_ms=[], latency_ms=[])
            self.root = None

        def process(self, image, stamp, wall_start=None, framing=None):
            processed.append(stamp)
            return True

        def reference_frame(self, now_s, stamp_ns):
            return None

    monkeypatch.setattr(run, "parse_source", fake_parse)
    monkeypatch.setattr(run, "load_robot", lambda: None)
    monkeypatch.setattr(run, "make_perception", lambda *a, **k: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(run, "LivePipeline", FakePipe)
    run.run_live("webcam:0", "mediapipe", progress=False)
    assert opened[-1].persist and processed == [0.0]  # the None was skipped, the next frame processed
    monkeypatch.setattr(FakeSource, "live", False)
    run.run_live("video:/tmp/none.mp4", "mediapipe", progress=False)
    assert not opened[-1].persist
