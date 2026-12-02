"""Live line without a camera: synthetic MediaPipe landmarks from BONES-SEED joints exercise the
MediaPipe keypoint builder, heading zero, live-mode GMR, the 50 Hz clock and recording."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from x2u.core.config import load_config
from x2u.core.motion import validate_clip
from x2u.core.robot import load_robot

# MediaPipe landmark index <- BONES-SEED (SOMA) joint
MP_FROM_BONE = {11: "LeftArm", 12: "RightArm", 13: "LeftForeArm", 14: "RightForeArm",
                15: "LeftHand", 16: "RightHand", 23: "LeftLeg", 24: "RightLeg",
                25: "LeftShin", 26: "RightShin", 27: "LeftFoot", 28: "RightFoot",
                31: "LeftToeBase", 32: "RightToeBase"}


class SyntheticMediaPipe:
    """Feeds mocap joints through MediaPipePose's own filter + keypoint construction."""

    name = "mediapipe"

    def __init__(self, motion, yaw_deg=0.0):
        from x2u.live.mediapipe_pose import MediaPipePose

        self.builder = MediaPipePose.__new__(MediaPipePose)
        self.builder.filtered = None
        self.motion = motion
        self.yaw = Rotation.from_euler("z", yaw_deg, degrees=True)

    def __call__(self, image, stamp_s, dt):
        t = int(round(stamp_s * self.motion.fps))
        if t >= self.motion.num_frames:
            return None
        pts = np.zeros((33, 3))
        valid = np.zeros(33, bool)
        for i, bone in MP_FROM_BONE.items():
            pts[i] = self.yaw.apply(self.motion.positions[bone][t])
            valid[i] = True
        for side in (0, 1):  # heel ~ ankle - 5 cm forward of it backwards
            pts[29 + side] = pts[27 + side] - 0.05 * (pts[31 + side] - pts[27 + side])
            valid[29 + side] = True
        pts -= pts[[23, 24]].mean(axis=0)
        pts = self.builder._filter(pts, valid, dt)
        return self.builder._keypoints(pts, valid)

    def close(self):
        pass


@pytest.fixture(scope="module")
def motion():
    root = load_config().path("datasets.bones_seed")
    paths = sorted(root.glob("**/walk*.bvh"))
    if not paths:
        pytest.skip("BONES-SEED not available")
    from x2u.retarget.sources.bones_seed import load_bones_seed, resample_motion

    return resample_motion(load_bones_seed(paths[0]), 30)


def _segment_errors(robot, qpos, human_frame):
    import mujoco

    data = robot.new_data()
    data.qpos[:] = qpos
    mujoco.mj_kinematics(robot.model, data)
    errs = []
    for a, b, ha, hb in (("left_elbow_link", "left_wrist_roll_link", "LeftForeArm", "LeftHand"),
                         ("right_elbow_link", "right_wrist_roll_link", "RightForeArm", "RightHand"),
                         ("left_knee_link", "left_ankle_roll_link", "LeftShin", "LeftFoot"),
                         ("right_knee_link", "right_ankle_roll_link", "RightShin", "RightFoot")):
        r = data.body(b).xpos - data.body(a).xpos
        h = human_frame[hb] - human_frame[ha]
        errs.append(np.degrees(np.arccos(np.clip(np.dot(r, h) / np.linalg.norm(r) / np.linalg.norm(h), -1, 1))))
    return errs


@pytest.mark.parametrize("yaw_deg", [0.0, 70.0])
def test_mediapipe_live_matches_mocap(motion, yaw_deg):
    from x2u.live.pipeline import LivePipeline

    robot = load_robot()
    pipe = LivePipeline(robot, SyntheticMediaPipe(motion, yaw_deg), record=True)
    frames, errs = [], []
    image = np.zeros((4, 4, 3), np.uint8)
    first_yaw = None
    for t in range(min(motion.num_frames, 120)):
        stamp = t / motion.fps
        assert pipe.process(image, stamp)
        f = pipe.reference_frame(stamp, int(stamp * 1e9))
        frames.append(f)
        if first_yaw is None:
            first_yaw = Rotation.from_quat(f.root_quat_w, scalar_first=True).as_euler("ZYX")[0]
        # heading-zeroed: compare in the zeroed frame
        human = {b: pipe.heading.offset.apply(SyntheticMediaPipe(motion, yaw_deg).yaw.apply(
            motion.positions[b][t])) for b in MP_FROM_BONE.values()}
        q = np.concatenate([f.root_pos_w, f.root_quat_w, f.joint_pos])
        if t > 10:
            errs.append(_segment_errors(robot, q, human))
    assert abs(first_yaw) < np.radians(15), "heading must be zeroed at session start"
    assert all(f.valid for f in frames)
    assert np.abs(frames[-1].root_pos_w[:2]).max() < 1e-6, "no translation follow"
    errs = np.array(errs)
    assert np.median(errs) < 15, f"median limb direction error {np.median(errs):.1f} deg"
    assert [f.seq for f in frames] == list(range(1, len(frames) + 1))
    clips = pipe.recorded_clips()
    assert len(clips) == 1
    validate_clip(clips[0][0], robot.joint_names)


# ---------------------------------------------------------------- root translation follow

CAMERA_POS = np.array([6.0, 0.0, 1.0])  # world x points at the camera (geometry.CAMERA_TO_Z_UP)


class SyntheticWithRoot(SyntheticMediaPipe):
    """Also reports the mocap pelvis in the camera frame, as PEAR / PnP would."""

    def __init__(self, motion, yaw_deg=0.0):
        from x2u.live.geometry import camera_to_world

        super().__init__(motion, yaw_deg)
        self.to_world = camera_to_world(0.0)
        self.root_cam = None

    def __call__(self, image, stamp_s, dt):
        frame = super().__call__(image, stamp_s, dt)
        t = int(round(stamp_s * self.motion.fps))
        self.root_cam = (None if frame is None else
                         self.to_world.inv().apply(self.yaw.apply(self.motion.positions["Hips"][t]) - CAMERA_POS))
        return frame


@pytest.mark.parametrize("yaw_deg", [0.0, 70.0])
def test_root_translation_follows_walk(motion, yaw_deg):
    """Walking forward moves the robot forward (+x after heading zero) by root_scale x distance."""
    from x2u.live.pipeline import LivePipeline

    robot = load_robot()
    pipe = LivePipeline(robot, SyntheticWithRoot(motion, yaw_deg), root_translation=True)
    image = np.zeros((4, 4, 3), np.uint8)
    n = min(motion.num_frames, 150)
    for t in range(n):
        assert pipe.process(image, t / motion.fps)
    f = pipe.reference_frame(n / motion.fps, 0)
    hips = motion.positions["Hips"]
    walked = np.linalg.norm((hips[n - 1] - hips[0])[:2])
    xy = f.root_pos_w[:2]
    scale = pipe.retargeter.limbs.root_scale
    assert walked > 1.5
    assert np.degrees(abs(np.arctan2(xy[1], xy[0]))) < 15, f"robot moved along {xy}, not forward"
    # 0.3 s depth filter at ~1.5 m/s lags a few tenths of a metre behind
    assert scale * walked - 0.45 < np.linalg.norm(xy) <= scale * walked + 0.05
    assert np.linalg.norm(f.root_lin_vel_w[:2]) > 0.3, "root velocity must reflect the motion"


def test_root_tracker_holds_outliers_and_rebases():
    from x2u.live.geometry import camera_to_world
    from x2u.live.root import RootTracker

    tr = RootTracker(camera_to_world(0.0), 0.5, rebase_after_s=0.5)
    dt = 1 / 30
    for i in range(30):  # stand still at 3 m
        xy = tr.update(np.array([0.0, 0.2, 3.0]), i * dt, None)
    assert np.allclose(xy, 0)
    xy0 = tr.update(np.array([2.5, 0.2, 3.0]), 30 * dt, None)  # 2.5 m in one frame: held
    assert np.allclose(xy0, 0) and tr.rejected == 1
    for i in range(31, 50):  # stays there > 0.5 s: continue from there, no jump
        xy = tr.update(np.array([2.5, 0.2, 3.0]), i * dt, None)
    assert tr.rebased == 1 and np.allclose(xy, 0, atol=1e-9)
    for i in range(50, 200):  # step 1 m to the camera's right: world +y, scaled by 0.5
        xy = tr.update(np.array([3.5, 0.2, 3.0]), i * dt, None)
    assert np.allclose(xy, [0.0, 0.5], atol=1e-3)
    tr.reset()
    assert np.allclose(tr.update(np.array([9.0, 0.0, 9.0]), 0.0, None), 0)
    assert np.allclose(tr.update(None, 0.1, None), 0)


def test_pear_root_camera_geometry():
    """Crop camera -> full camera: the pelvis re-projects onto its crop pixel; a person twice as
    far has half the box but looks the same in the crop (same PEAR output) -> twice the depth;
    the focal scales depth only."""
    from x2u.live.pear_pose import pear_root_camera

    pelvis = np.array([0.0, 0.35, 0.02])
    cam = np.array([0.03, -0.6, 0.5])  # s = 2.0
    bbox = np.array([900.0, 300.0, 1100.0, 900.0])
    f = 1400.0
    p = pear_root_camera(cam, bbox, pelvis, (1920, 1080), f)
    s = cam[2] + 1.5
    pc = np.array([-pelvis[0] + cam[0], -pelvis[1] + cam[1], pelvis[2] + 24 / s])
    side = 600 * 1.25
    u_crop = 1000 - 24 * pc[0] / pc[2] * side / 2
    assert abs(f * p[0] / p[2] + 960 - u_crop) < 1e-6
    far_box = np.array([950.0, 450.0, 1050.0, 750.0])  # half the size, same centre
    far = pear_root_camera(cam, far_box, pelvis, (1920, 1080), f)
    assert abs(far[2] / p[2] - 2) < 1e-9
    p2 = pear_root_camera(cam, bbox, pelvis, (1920, 1080), 2 * f)
    assert abs(p2[2] / p[2] - 2) < 1e-9 and abs(p2[0] - p[0]) < 1e-9
    assert pear_root_camera(np.array([0, 0, -1.6]), bbox, pelvis, (1920, 1080), f) is None


def _yolox_pred(people):
    """Synthetic YOLOX head output: (cx, cy, w, h, score) people at 640x640 input scale."""
    from x2u.live.pear_pose import numpy_ops

    ops = numpy_ops()
    grids, strides = ops.yolox_decode_grid()
    pred = np.zeros((1, len(strides[0]), 85), np.float32)
    pred[0, :, 4] = 1e-4
    rng = np.random.default_rng(0)
    g, st_all = grids[0], strides[0][:, 0]
    for cx, cy, w, h, score in people:  # one stride-32 anchor near the centre per person
        a = int(np.argmin(np.where(st_all == 32, np.hypot(*(g * 32 - [cx, cy]).T), 1e9)))
        st = st_all[a]
        pred[0, a, :4] = [cx / st - g[a][0], cy / st - g[a][1], np.log(w / st), np.log(h / st)]
        pred[0, a, 4] = score
        pred[0, a, 5] = 1.0
        pred[0, a, 6:] = rng.uniform(0, 0.01, 79)
    return pred


def test_tracked_person_pick():
    pytest.importorskip("cv2")  # vendored numpy_ops imports it; only the live env has it
    from x2u.live.pear_pose import TrackedPersonPick, numpy_ops, person_boxes

    ops = numpy_ops()
    shape = (1080, 1920)
    user, mirror = (300, 300, 80, 200, 0.8), (550, 300, 80, 200, 0.95)
    pred = _yolox_pred([user, mirror])
    boxes, scores = person_boxes(pred, 1 / 3, shape)
    ref_box, ref_score, ref_n = ops.yolox_postprocess(pred, 1 / 3, shape)
    assert boxes[0].tolist() == ref_box and float(scores[0]) == ref_score and len(boxes) == ref_n == 2

    pick = TrackedPersonPick(reacquire_after=3)
    first, _, _ = pick(_yolox_pred([user]), 1 / 3, shape)  # session starts on the user
    for _ in range(5):  # the brighter reflection appears: keep the user
        box, score, _ = pick(pred, 1 / 3, shape)
        assert np.allclose(box, first) and abs(score - 0.8) < 1e-6
    for k in range(3):  # user gone: misses, then re-acquire the top person
        box, _, _ = pick(_yolox_pred([mirror]), 1 / 3, shape)
        assert box is None
    box, _, _ = pick(_yolox_pred([mirror]), 1 / 3, shape)
    assert box is not None and box[0] > 1500


def _feet_at(x, z):
    """PEAR-style camera-frame joints (relative to the root) with the ankles and feet at lateral x, depth z."""
    joints = np.zeros((24, 3))
    joints[[7, 8, 10, 11]] = [[x - 0.1, 0.9, z], [x + 0.1, 0.9, z], [x - 0.1, 0.9, z - 0.1], [x + 0.1, 0.9, z - 0.1]]
    return joints, np.zeros(3)


def _run_zone(zone, x, z, seconds, contact=(1.0, 1.0), dt=1 / 30):
    states = [zone.update(*_feet_at(x, z), None if contact is None else np.array(contact), dt)
              for _ in range(round(seconds / dt))]
    return states


def test_zone_guard_exits_and_reenters():
    from x2u.live.zone import ZoneGuard

    zone = ZoneGuard()
    assert all(_run_zone(zone, 0.0, 3.0, 2.2))  # calibrating, then centred on the start
    assert zone.centre is not None and np.allclose(zone.centre, [0.0, 2.95], atol=1e-6)
    assert all(_run_zone(zone, 0.0, 3.4, 2.0))  # within the 1 m square: still in
    out = _run_zone(zone, 0.8, 3.0, 1.5)  # a step to the side
    assert out[5] and not out[-1]
    assert 0.5 <= out.index(False) / 30 < 0.9  # the low-pass plus exit_s
    assert not any(_run_zone(zone, 0.45, 3.0, 2.0))  # back over the edge but inside its margin: still out
    back = _run_zone(zone, 0.0, 3.0, 2.0)
    assert not back[20] and back[-1] and back.index(True) / 30 >= 1.0
    assert all(_run_zone(zone, 0.0, 3.0, 2.0, contact=(1.0, 0.0)))  # one foot planted is enough
    air = _run_zone(zone, 0.0, 3.0, 2.5, contact=(0.0, 0.0))  # both feet off the floor: airborne_s, then exit_s
    assert air[int(1.9 * 30)] and not air[-1]
    zone.reset()
    assert zone.centre is None and zone.inside


def test_zone_guard_calibrates_only_on_planted_feet():
    from x2u.live.zone import ZoneGuard

    zone = ZoneGuard()
    _run_zone(zone, 1.5, 4.0, 3.0, contact=(0.0, 1.0))  # walking in: not the centre
    assert zone.centre is None
    _run_zone(zone, 0.0, 3.0, 2.5)  # then standing
    assert zone.centre is not None and abs(zone.centre[0]) < 0.05
    assert all(_run_zone(zone, 0.0, 3.0, 1.0))


def _body(arm_x=0.0):
    """A pelvis-relative keypoint frame (perception output) with the left wrist at forward offset ``arm_x``."""
    q = np.array([1.0, 0, 0, 0])
    pts = {"pelvis": [0, 0, 0], "left_ankle": [0, 0.1, -0.9], "right_ankle": [0, -0.1, -0.9],
           "spine3": [0, 0, 0.4], "left_wrist": [arm_x, 0.25, 0.0]}
    return {k: (np.array(v, float), q) for k, v in pts.items()}


def test_still_detector_needs_a_still_body_and_planted_feet():
    from x2u.live.level import StillDetector

    dt = 1 / 30
    det = StillDetector()
    assert not any(det.update(_body(0.3 * np.sin(2 * np.pi * k * dt)), "pelvis", None, dt) for k in range(60))  # waving
    still = [det.update(_body(), "pelvis", None, dt) for _ in range(30)]
    assert not still[3] and still[-1]  # still_s after the arm stops (and the low-pass settles)
    assert not det.update(_body(), "pelvis", np.array([1.0, 0.0]), dt)  # a foot moving in the image
    assert not det.update(_body(), "pelvis", np.array([1.0, 1.0]), dt)  # restarts still_s
    again = [det.update(_body(), "pelvis", np.array([1.0, 1.0]), dt) for _ in range(15)]
    assert not again[5] and again[-1]  # planted again: still after still_s (0.3 s = 9 frames)


def test_gravity_level_skips_frames_when_not_still():
    from x2u.live.level import GravityLevel

    robot = load_robot()
    level = GravityLevel(robot)
    qpos = robot.model.qpos0.copy()
    qpos[2] = 0.8
    for _ in range(10):
        level.update(qpos, None, still=False)
    assert level.count == 0 and level.status()["state"] == "waiting"
    for _ in range(level.frames):
        level.update(qpos, None, still=True)
    st = level.status()
    assert st["state"] == "done" and st["progress"] == level.frames
    assert set(st) >= {"pitch_deg", "roll_deg", "com_offset_cm"}


def test_gravity_level_tracks_on_still_frames_after_the_calibration():
    from x2u.live.level import GravityLevel

    robot = load_robot()
    qpos = robot.model.qpos0.copy()
    qpos[2] = 0.8
    hold, track = GravityLevel(robot), GravityLevel(robot, track_tau_s=2.0)
    for lv in (hold, track):
        for _ in range(lv.frames):
            lv.update(qpos, None, still=True)
    assert hold.status()["state"] == "done" and track.status()["state"] == "tracking"
    lean = qpos.copy()
    lean[3:7] = Rotation.from_euler("y", 8, degrees=True).as_quat(scalar_first=True)  # the body leaning forward
    r_hold, r_track = hold.rot.as_rotvec(), track.rot.as_rotvec()
    for _ in range(30):
        hold.update(lean, None, still=True)
        track.update(lean, None, still=False)  # moving: no update
    assert np.allclose(hold.rot.as_rotvec(), r_hold) and np.allclose(track.rot.as_rotvec(), r_track)
    for _ in range(30):
        track.update(lean, None, still=True)
    w = track.rot.as_rotvec() - r_track
    assert w[1] < -np.deg2rad(1)  # turned back (about -y) by a fraction of the lean in 1 s of still time
    assert np.linalg.norm(w) < np.deg2rad(8)
    assert track.count == track.frames  # progress stays at the calibration's frames


def test_gravity_level_max_deg_bounds_the_correction():
    from x2u.live.level import GravityLevel

    robot = load_robot()
    lv = GravityLevel(robot, max_deg=5.0, gain=1.0)
    qpos = robot.model.qpos0.copy()
    qpos[2] = 0.8
    qpos[3:7] = Rotation.from_euler("y", 20, degrees=True).as_quat(scalar_first=True)
    for _ in range(lv.frames):
        lv.update(qpos, None, still=True)
    assert np.degrees(np.linalg.norm(lv.rot.as_rotvec())) <= 5.0 + 1e-6


def test_camera_to_world_pitch_and_roll():
    from x2u.live.geometry import camera_to_world

    pitch, roll = np.deg2rad(12.0), np.deg2rad(5.0)
    # The camera built by hand in the Z-up frame (x toward the camera): pitched down, then its right side down.
    c, s = np.cos(pitch), np.sin(pitch)
    right, fwd = np.array([0.0, 1.0, 0.0]), np.array([-c, 0.0, -s])
    down = np.cross(fwd, right)
    right, down = np.cos(roll) * right + np.sin(roll) * down, np.cos(roll) * down - np.sin(roll) * right
    assert right[2] < 0  # right side down
    world_from_cam = np.stack([right, down, fwd], 1)  # camera x right, y down, z forward
    assert np.allclose(camera_to_world(12.0, 5.0).as_matrix(), world_from_cam, atol=1e-9)
    assert np.allclose(camera_to_world(12.0).as_matrix(), camera_to_world(12.0, 0.0).as_matrix())


def test_floor_height_keeps_the_rule_on_the_floor_and_rises_in_the_air():
    from x2u.live.floor import FloorHeight

    dt = 1 / 30
    floor = FloorHeight(1.0)
    feet = lambda v_left, v_right: np.array([[-0.1, v_left], [0.1, v_right]])  # noqa: E731 (image metres, v down)
    assert floor.pelvis_height(0.7, dt) == 0.7  # nothing seen yet: the ankle rule
    for _ in range(20):  # standing: the floor line at v = 1.0
        floor.observe(feet(1.0, 1.0), np.array([1.0, 1.0]), dt)
    assert floor.calibrated and floor.status()["state"] == "done"
    # A step: one foot up, the other planted: the rule.
    floor.observe(feet(1.0, 0.8), np.array([1.0, 0.0]), dt)
    assert floor.pelvis_height(0.7, dt) == 0.7
    # Both feet moving but not above the line (fast moves, legs spreading, the person coming closer): the rule.
    for _ in range(10):
        floor.observe(feet(1.03, 1.1), np.array([0.0, 0.0]), dt)
        assert floor.pelvis_height(0.7, dt) == 0.7
    # A jump: both feet 25 cm above the line: rises towards 0.7 + 0.25 - hover.
    for _ in range(30):
        floor.observe(feet(0.75, 0.75), np.array([0.0, 0.0]), dt)
        z = floor.pelvis_height(0.7, dt)
    assert abs(z - (0.7 + 0.25 - floor.hover_m)) < 0.01
    # Landing (a foot planted again): straight back to the rule.
    floor.observe(feet(1.0, 0.9), np.array([1.0, 0.0]), dt)
    assert floor.pelvis_height(0.7, dt) == 0.7


