import numpy as np
import pytest

from x2u.core.motion import ClipError, validate_clip
from x2u.core.postprocess import finalize_clip, resample
from x2u.core.robot import RobotModelMismatch, load_robot
from x2u.core.rotations import canonical_wxyz, rotation_from_wxyz, wxyz_from_rotation

EXPECTED_ORDER = (
    [f"{s}_{j}_joint" for s in ("left", "right")
     for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    + ["waist_yaw_joint", "waist_pitch_joint", "waist_roll_joint"]
    + [f"{s}_{j}_joint" for s in ("left", "right")
       for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                 "wrist_yaw", "wrist_pitch", "wrist_roll")]
)


@pytest.fixture(scope="module")
def robot():
    return load_robot()


def test_joint_order_matches_training_model(robot):
    assert list(robot.joint_names) == EXPECTED_ORDER
    assert robot.model.nq == 7 + 29


def test_robot_copy_matches_supermimic(robot):
    """assets/ holds a copy of supermimic's training model (ADR 0004); flag drift."""
    from x2u.core.config import load_config
    from x2u.core.robot import sha256_file

    upstream = load_config().get("robot.upstream_mjcf")
    if not upstream:
        pytest.skip("robot.upstream_mjcf not configured")
    from x2u.core.config import resolve_path

    path = resolve_path(upstream)
    if not path.is_file():
        pytest.skip(f"supermimic model not on this machine: {path}")
    assert sha256_file(path) == robot.sha256, "supermimic's X2 model changed: re-copy assets/robot"


def test_policy_arena_uses_the_same_robot(robot):
    """Policy Arena's X2 package is exported from the same training model; flag drift."""
    import yaml

    from x2u.core.config import load_config, resolve_path

    ref = load_config().get("robot.arena_robot_yaml")
    if not ref or not resolve_path(ref).is_file():
        pytest.skip("Policy Arena X2 package not on this machine")
    path = resolve_path(ref)
    src = yaml.safe_load(path.read_text())["source"]["sha256"]
    assert src == robot.sha256, "Policy Arena's X2 package is stale: re-run supermimic export_arena_robot.py"
    meshes = sorted((path.parent / "assets").iterdir())
    mine = resolve_path(load_config().get("robot.mjcf")).parent / "assets"
    assert meshes and all(m.read_bytes() == (mine / m.name).read_bytes() for m in meshes)


def test_hash_mismatch_is_rejected(monkeypatch):
    from x2u.core import config as cfg

    cfg.load_config.cache_clear()
    monkeypatch.setenv("X2U_ROBOT__SHA256", "0" * 64)
    try:
        with pytest.raises(RobotModelMismatch):
            load_robot()
    finally:
        cfg.load_config.cache_clear()


def _standing_clip(robot, frames=30):
    pos = np.tile([0.0, 0.0, 0.7], (frames, 1))
    pos[:, 0] = np.linspace(0, 0.3, frames)
    quat = np.tile([1.0, 0, 0, 0], (frames, 1))
    dof = np.zeros((frames, robot.num_joints))
    return finalize_clip(robot, pos, quat, dof)


def test_finalize_produces_valid_grounded_clip(robot):
    clip, report = _standing_clip(robot)
    assert validate_clip(clip, robot.joint_names) == 30
    feet = robot.lowest_foot_z(clip["root_pos_w"], clip["root_quat_w"], clip["joint_pos"])
    assert abs(feet.min()) < 1e-5
    np.testing.assert_allclose(clip["root_lin_vel_w"][:, 0], 0.3 / (29 / 50), atol=1e-4)


def test_validator_rejects_wrong_joint_order(robot):
    clip, _ = _standing_clip(robot)
    clip["joint_names"] = clip["joint_names"][::-1]
    with pytest.raises(ClipError, match="joint_names"):
        validate_clip(clip, robot.joint_names)


def test_clamp_reports_overshoot(robot):
    pos = np.tile([0.0, 0.0, 0.7], (10, 1))
    quat = np.tile([1.0, 0, 0, 0], (10, 1))
    dof = np.zeros((10, robot.num_joints))
    k = robot.joint_names.index("waist_pitch_joint")
    dof[:, k] = robot.joint_ranges[k, 1] + np.deg2rad(10)
    clip, report = finalize_clip(robot, pos, quat, dof)
    assert report.clamped_deg["waist_pitch_joint"] == pytest.approx(10, abs=0.01)
    assert clip["joint_pos"][:, k].max() <= robot.joint_ranges[k, 1] + 1e-6


def test_resample_120_to_50_and_quat_roundtrip():
    n = 121  # 1 s at 120 fps
    yaw = np.linspace(0, np.pi / 2, n)
    from scipy.spatial.transform import Rotation

    quat = wxyz_from_rotation(Rotation.from_euler("z", yaw[:, None]))
    pos, q, dof = resample(120, np.zeros((n, 3)), quat, np.zeros((n, 2)), 50)
    assert len(pos) == 51
    end_yaw = rotation_from_wxyz(q[-1]).as_euler("xyz")[2]
    assert end_yaw == pytest.approx(np.pi / 2, abs=1e-6)
    assert (canonical_wxyz(-quat)[:, 0] >= 0).all()




def test_compiled_model_cache_is_keyed_by_welded_joints(tmp_path):
    """A different robot.welded_joints must not load the cached 29-joint model."""
    import copy

    from x2u.core.config import Config, load_config
    from x2u.core.robot import model_cache_path

    raw = copy.deepcopy(load_config().raw)
    raw["cache_root"] = str(tmp_path)
    assert len(load_robot(Config(raw)).joint_names) == 29
    raw["robot"]["welded_joints"] = ["head_pitch_joint"]
    assert len(load_robot(Config(raw)).joint_names) == 30
    assert len(list((tmp_path / "robot").glob("*.mjb"))) == 2
    a = model_cache_path(tmp_path, "d" * 64, ("head_yaw_joint", "head_pitch_joint"))
    assert a == model_cache_path(tmp_path, "d" * 64, ("head_pitch_joint", "head_yaw_joint"))
