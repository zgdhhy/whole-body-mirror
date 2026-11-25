"""M4 foot lock (show/footlock.py) on the AgiBot X2 Ultra package: the balance tilt on the stand leaned forward about
its ankles (band, shift), single-support balance (balance_single), lock settling (settle) and squaring (square)."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from policy_arena.core.math_utils import quat_from_rotvec, quat_mul, quat_rotate
from policy_arena.core.robot import Robot, load_robot_spec
from policy_arena.show.footlock import FootLock, FootLockCfg
from policy_arena.show.session import Pose, ShowSession

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
DT = 0.02
pytestmark = pytest.mark.skipif(not (X2 / "robot.yaml").exists(), reason="X2 Ultra package not present")


@pytest.fixture(scope="module")
def x2():
    robot = Robot(load_robot_spec(X2))
    return robot, ShowSession._stand_pose(SimpleNamespace(robot=robot))


def leaned(lock: FootLock, stand: Pose, deg: float) -> Pose:
    """The stand turned forward by ``deg`` about its ankle midpoint (the X2 faces +x)."""
    feet, _ = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    pivot = feet.mean(0)
    q = quat_from_rotvec(np.array([0.0, math.radians(deg), 0.0]))
    z = np.zeros(3)
    return Pose(pivot + quat_rotate(q, stand.root_pos - pivot), quat_mul(q, stand.root_quat), stand.joint_pos.copy(),
                np.zeros_like(stand.joint_pos), z, z.copy())


def com_fwd(lock: FootLock, pose: Pose) -> float:
    lock._set(pose.root_pos, pose.root_quat, pose.joint_pos)
    mujoco.mj_comPos(lock.m, lock.d)
    feet = lock.d.xpos[lock.feet].mean(0)
    return float(lock.d.subtree_com[lock.robot.root_body_id][0] - feet[0])


def settle(x2, cfg: FootLockCfg, deg: float) -> tuple[float, float]:
    """(COM ahead of the ankles in the input, in the output after 6 s of the same frame), m."""
    robot, stand = x2
    lock = FootLock(robot, DT, stand, cfg)
    pose = leaned(lock, stand, deg)
    raw = com_fwd(lock, pose)
    for _ in range(round(6 / DT)):
        out = lock(pose)
    assert lock.locked == (True, True)
    return raw, com_fwd(lock, out)


def test_balance_turns_the_com_to_the_stands(x2):
    for deg in (-2.0, 3.0, 8.0):
        _, out = settle(x2, FootLockCfg(), deg)
        assert abs(out - 0.031) < 0.005


def test_balance_band_leaves_a_com_inside_it_alone(x2):
    cfg = FootLockCfg(com_fwd_max=0.08)
    raw, out = settle(x2, cfg, 3.0)
    assert 0.04 < raw < 0.07 and abs(out - raw) < 0.002
    raw, out = settle(x2, cfg, 9.0)
    assert raw > 0.1 and abs(out - 0.08) < 0.005
    raw, out = settle(x2, cfg, -3.0)
    assert raw < 0.031 and abs(out - 0.031) < 0.005


def test_balance_shift_moves_the_com_without_turning_the_body(x2):
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg(balance_shift=True))
    pose = leaned(lock, stand, 5.0)
    for _ in range(round(6 / DT)):
        out = lock(pose)
    assert abs(com_fwd(lock, out) - 0.031) < 0.005
    assert np.allclose(out.root_quat, pose.root_quat) and not np.any(lock.tilt)


def _one_foot_up(robot, stand: Pose) -> Pose:
    q = stand.joint_pos.copy()
    q[robot.joint_names.index("right_hip_pitch_joint")] -= 0.4
    q[robot.joint_names.index("right_knee_joint")] += 0.8
    z = np.zeros(3)
    return Pose(stand.root_pos.copy(), stand.root_quat.copy(), q, np.zeros_like(q), z, z.copy())


def _com_to_left_foot(lock: FootLock, pose: Pose) -> float:
    lock._set(pose.root_pos, pose.root_quat, pose.joint_pos)
    mujoco.mj_comPos(lock.m, lock.d)
    com = lock.d.subtree_com[lock.robot.root_body_id]
    return float(np.linalg.norm(com[:2] - lock.d.xpos[lock.feet[0]][:2]))


@pytest.mark.parametrize("single", [False, True])
def test_balance_single_moves_the_com_over_the_support_foot(x2, single):
    robot, stand = x2
    lock = FootLock(robot, DT, stand, FootLockCfg(balance_single=single, min_knee_deg=0.0))
    pose = _one_foot_up(robot, stand)
    out = [lock(pose) for _ in range(150)]  # 3 s on one foot
    assert lock.locked == (True, False)  # the left foot stands, the raised right one is free
    before, after = _com_to_left_foot(lock, out[5]), _com_to_left_foot(lock, out[-1])
    tilt = np.degrees(np.linalg.norm(lock.tilt))
    if single:
        assert after < 0.5 * before  # the weight moved onto the support foot
        assert 1.0 < tilt <= lock.cfg.single_max_deg + 1e-6
        assert abs(lock.roll_deg) > abs(lock.pitch_deg)  # mostly a sideways lean
    else:
        assert tilt < 1e-6 and abs(after - before) < 1e-3  # double-support balance only: untouched


def _staggered(robot, lock: FootLock, stand: Pose, ahead: float) -> Pose:
    """The stand with the right foot ``ahead`` m forward on the floor (the leg re-solved)."""
    pos, quat = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    q, _ = lock._solve_leg(1, stand.root_pos, stand.root_quat, stand.joint_pos, pos[1] + [ahead, 0, 0], quat[1])
    z = np.zeros(3)
    return Pose(stand.root_pos.copy(), stand.root_quat.copy(), q, np.zeros_like(q), z, z.copy())


def _feet_gap(lock: FootLock, pose: Pose) -> float:
    pos, _ = lock._fk(pose.root_pos, pose.root_quat, pose.joint_pos)
    return float(pos[1, 0] - pos[0, 0])  # right minus left, along the heading (+x)


def test_settle_moves_a_lock_made_in_passing(x2):
    """Both feet lock while the right one is 8 cm forward (the person still settling), then the raw right foot stands
    level: the lock creeps there instead of holding the stale stance; without settle it stays."""
    robot, stand = x2
    for settle in (False, True):
        lock = FootLock(robot, DT, stand, FootLockCfg(settle=settle, square=False, balance=False, min_knee_deg=0.0))
        passing = _staggered(robot, lock, stand, 0.08)
        for _ in range(10):
            lock(passing)
        assert lock.locked == (True, True)
        out = [lock(stand) for _ in range(200)]  # 4 s standing level (well within the release distances)
        assert lock.locked == (True, True)
        gap = _feet_gap(lock, out[-1])
        if settle:
            assert abs(gap) < 0.015
        else:
            assert abs(gap - 0.08) < 0.01


@pytest.mark.parametrize("square,ahead,kept", [(False, 0.07, True), (True, 0.07, False), (True, 0.18, True)])
def test_square_aligns_small_staggers_only(x2, square, ahead, kept):
    robot, stand = x2
    cfg = FootLockCfg(square=square, settle=False, balance=False, min_knee_deg=0.0)
    lock = FootLock(robot, DT, stand, cfg)
    pose = _staggered(robot, lock, stand, ahead)
    assert abs(_feet_gap(lock, pose) - ahead) < 0.005
    out = [lock(pose) for _ in range(300)]  # 6 s standing (square_tau_s 1.5 s)
    assert lock.locked == (True, True)
    gap = _feet_gap(lock, out[-1])
    if kept:  # off, or a split stance wider than square_max: as the person stands
        assert abs(gap - ahead) < 0.01
    else:  # squared: side by side, the pelvis where it was (the legs reach)
        assert abs(gap) < 0.01
        assert np.linalg.norm(out[-1].root_pos[:2] - out[3].root_pos[:2]) < 0.005
        assert lock.stagger_cm is not None and abs(lock.stagger_cm) < 1.0
