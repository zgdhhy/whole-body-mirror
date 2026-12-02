
import numpy as np
import pytest

from x2u.core.config import load_config
from x2u.core.motion import validate_clip
from x2u.core.postprocess import finalize_clip
from x2u.core.robot import load_robot
from x2u.retarget.task import CONFIG_DIR, RetargetSpec, X2Retargeter, keypoint_frame

ADAPTERS = sorted(p.stem for p in (CONFIG_DIR / "adapters").glob("*.json"))


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_adapter_covers_task(adapter):
    spec = RetargetSpec.load(adapter)
    cfg = spec.gmr_config()
    robot = load_robot()
    for table in ("ik_match_table1", "ik_match_table2"):
        for link in cfg[table]:
            robot.model.body(link)  # raises if the training model lacks the link
    assert set(cfg["human_scale_table"]) >= set(spec.task["links"].values())


def test_spec_digest_changes_with_task():
    a = RetargetSpec.load("bones_seed")
    b = RetargetSpec({**a.task, "joint_velocity_limit": 1.0}, a.adapter, "bones_seed")
    assert a.digest != b.digest


@pytest.fixture(scope="module")
def bones_clip():
    root = load_config().path("datasets.bones_seed")
    paths = sorted(root.glob("**/*.bvh"))
    if not paths:
        pytest.skip("BONES-SEED not available")
    from x2u.retarget.sources.bones_seed import load_bones_seed, resample_motion

    return resample_motion(load_bones_seed(paths[0]), 50)


def test_bones_seed_retarget_end_to_end(bones_clip):
    robot = load_robot()
    spec = RetargetSpec.load("bones_seed")
    rt = X2Retargeter(robot, spec, bones_clip.human_height)
    frames = [keypoint_frame(spec, bones_clip.frame(t)) for t in range(60)]
    rt.prepare_sequence(frames)
    qpos = np.stack([rt.step(f, 0.02) for f in frames])
    clip, report = finalize_clip(robot, qpos[:, :3], qpos[:, 3:7], qpos[:, 7:])
    assert validate_clip(clip, robot.joint_names) == 60
    # Pelvis follows the person's root horizontally, at the adapter's one human->robot scale.
    scale = spec.adapter["keypoints"]["pelvis"]["scale"]
    human = np.stack([f["pelvis"][0] for f in frames])
    drift = (clip["root_pos_w"][:, :2] - clip["root_pos_w"][0, :2]) - scale * (human[:, :2] - human[0, :2])
    assert np.abs(drift).max() < 0.05


def _turned(frame, yaw_deg):
    from scipy.spatial.transform import Rotation

    turn = Rotation.from_euler("z", yaw_deg, degrees=True)
    return {k: (turn.apply(p), (turn * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True))
            for k, (p, q) in frame.items()}


@pytest.mark.parametrize("facing_deg", [0.0, 90.0, 179.0, -179.0])
def test_first_frame_faces_the_person(bones_clip, facing_deg):
    """A person facing -x must not leave the robot turned away with crossed legs (warm start
    from the zero pose cannot turn ~180 deg)."""
    from scipy.spatial.transform import Rotation

    robot = load_robot()
    spec = RetargetSpec.load("bones_seed")
    offset = Rotation.from_quat(spec.adapter["keypoints"]["pelvis"]["rot_offset"], scalar_first=True)
    frame = keypoint_frame(spec, bones_clip.frame(0))
    facing = (Rotation.from_quat(frame["pelvis"][1], scalar_first=True) * offset).as_euler("ZYX")[0]
    frame = _turned(frame, facing_deg - np.degrees(facing))
    rt = X2Retargeter(robot, spec, bones_clip.human_height)
    q = rt.step(frame, 0.02)
    target = Rotation.from_quat(frame["pelvis"][1], scalar_first=True) * offset
    err = (target.inv() * Rotation.from_quat(q[3:7], scalar_first=True)).magnitude()
    assert np.degrees(err) < 10
    data = robot.new_data()
    data.qpos[:] = q
    import mujoco

    mujoco.mj_kinematics(robot.model, data)
    left = data.body("left_ankle_roll_link").xpos - data.body("right_ankle_roll_link").xpos
    pelvis_left = data.body("pelvis").xmat.reshape(3, 3)[:, 1]
    assert np.dot(left, pelvis_left) > 0.1, "legs crossed"


def test_generated_configs_are_current():
    """tools/gen_retarget_configs.py reproduces the checked-in task and adapters."""
    import importlib.util
    import json
    from pathlib import Path

    ik = Path("~/桌面/motion_redirect/AgibotX2-Retargeter/gmr_x2_overlay/ik_configs").expanduser()
    soma = Path("~/桌面/motion_redirect/soma-retargeter").expanduser()
    if not (ik.is_dir() and soma.is_dir()):
        pytest.skip("AgibotX2-Retargeter / soma-retargeter checkouts not available")
    tool = Path(__file__).resolve().parents[1] / "tools/gen_retarget_configs.py"
    mod_spec = importlib.util.spec_from_file_location("gen_retarget_configs", tool)
    gen = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(gen)
    expected = {"x2_task.json": gen.task_definition(soma),
                "adapters/smplx.json": gen.smplx_adapter(ik),
                "adapters/bones_seed.json": gen.bones_seed_adapter(soma)}
    for name, data in expected.items():
        assert json.loads((CONFIG_DIR / name).read_text()) == json.loads(json.dumps(data)), name


def test_live_mode_centres_pelvis(bones_clip):
    robot = load_robot()
    spec = RetargetSpec.load("bones_seed")
    rt = X2Retargeter(robot, spec, bones_clip.human_height)
    q = rt.step(keypoint_frame(spec, bones_clip.frame(30)), 0.02, live=True)
    assert np.abs(q[:2]).max() < 0.05


def test_live_recovers_flipped_shoulder():
    """An arm parked on the flipped shoulder branch (pitch ~100 deg, roll ~170 deg: over the
    shoulder, elbow bending the wrong way) stays there under continuous IK; the live solver
    re-seeds it and the rate-limited output follows."""
    paths = sorted(load_config().path("datasets.bones_seed").glob("**/dance_hiphop_jumping_rop_R_002__A313.bvh"))
    if not paths:
        pytest.skip("BONES-SEED clip not available")
    from x2u.retarget.sources.bones_seed import load_bones_seed, resample_motion

    motion = resample_motion(load_bones_seed(paths[0]), 50)
    robot = load_robot()
    k = robot.joint_names.index
    spec = RetargetSpec.load("bones_seed")
    frame = keypoint_frame(spec, motion.frame(38))
    errors = {}
    for live in (False, True):
        rt = X2Retargeter(robot, spec, motion.human_height)
        q = rt.step(frame, 0.02, live=live)
        assert max(rt.arm_errors().values()) < np.deg2rad(10)
        for joint, deg in (("shoulder_pitch", 99), ("shoulder_roll", 170), ("shoulder_yaw", 3), ("elbow", -104)):
            q[7 + k(f"left_{joint}_joint")] = np.deg2rad(deg)
        rt.gmr.configuration.update(q)
        rt._previous = q.copy()
        for _ in range(30):
            q = rt.step(frame, 0.02, live=live)
        errors[live] = rt.arm_errors()["left"]
        assert (rt.arm_recoveries > 0) == live
    assert errors[False] > np.deg2rad(30), "continuous IK left the flipped branch on its own"
    assert errors[True] < np.deg2rad(10)
    assert q[7 + k("left_shoulder_roll_joint")] < np.deg2rad(120)


def test_operating_limits_cannot_widen_training_model():
    robot = load_robot()
    a = RetargetSpec.load("bones_seed")
    task = {**a.task, "joint_limits": {"rad": {"waist_pitch_joint": [-0.4887, 0.4887]}}}
    with pytest.raises(ValueError, match="outside the training model"):
        RetargetSpec(task, a.adapter, "bones_seed").joint_ranges(robot)


def test_retargeter_solves_under_operating_limits(bones_clip):
    robot = load_robot()
    spec = RetargetSpec.load("bones_seed")
    rt = X2Retargeter(robot, spec, bones_clip.human_height)
    j = robot.model.joint("left_ankle_roll_joint").id
    assert np.allclose(rt.gmr.model.jnt_range[j], [-0.261799, 0.261799])
    assert robot.model.jnt_range[j][1] == pytest.approx(0.2967)  # shared model untouched
    frames = [keypoint_frame(spec, bones_clip.frame(t)) for t in range(60)]
    rt.prepare_sequence(frames)
    q = np.stack([rt.step(f, 0.02) for f in frames])[:, 7:]
    assert np.all(q >= rt.joint_ranges[:, 0] - 1e-3) and np.all(q <= rt.joint_ranges[:, 1] + 1e-3)


def test_unmeasured_orientations_are_not_tracked():
    """Live sources declare forearm/hand orientation unavailable; BONES-SEED tracks it."""
    for adapter, tracked in (("bones_seed", True), ("smplx", False), ("mediapipe", False)):
        cfg = RetargetSpec.load(adapter).gmr_config()
        for table in ("ik_match_table1", "ik_match_table2"):
            assert (cfg[table]["left_wrist_roll_link"][2] > 0) == tracked, adapter
            assert (cfg[table]["right_elbow_link"][2] > 0) == tracked, adapter
            assert cfg[table]["pelvis"][2] > 0


def test_smooth_limit_task_only_acts_near_limits():
    import mink

    from x2u.retarget.task import SmoothLimitTask

    model = load_robot().model
    spec = RetargetSpec.load("bones_seed").task["smooth_limit_filter"]
    assert "left_shoulder_roll_joint" not in spec["joints"]  # lopsided range: would hold arms out
    task = SmoothLimitTask(model, spec)
    conf = mink.Configuration(model)
    j = model.joint("left_shoulder_yaw_joint")
    i = list(spec["joints"]).index("left_shoulder_yaw_joint")
    lo, hi = model.jnt_range[j.id]
    q = model.qpos0.copy()
    conf.update(q)
    assert np.allclose(task.compute_error(conf), 0.0)  # mid-range: no pull, no damping
    assert np.allclose(task.compute_jacobian(conf), 0.0)
    for qj, sign in ((lo + 0.05, -1), (hi - 0.05, 1)):
        q[model.jnt_qposadr[j.id]] = qj
        conf.update(q)
        e, jac = task.compute_error(conf)[i], task.compute_jacobian(conf)
        assert np.sign(e) == sign  # error > 0 above centre -> the step lowers q
        h = 1e-6
        q2 = q.copy()
        q2[model.jnt_qposadr[j.id]] += h
        conf.update(q2)
        fd = (task.compute_error(conf)[i] - e) / h
        assert jac[i, j.dofadr[0]] == pytest.approx(fd, rel=1e-3)
        conf.update(q)
