"""M4 foot lock's balance tilt (show/footlock.py) on the X2 stand leaned forward about its ankles."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from policy_arena.core.robot import Robot, load_robot_spec
from policy_arena.show.footlock import FootLock, FootLockCfg, qmul, qrot, quat_of
from policy_arena.show.session import Pose, ShowSession

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
DT = 0.02


@pytest.fixture(scope="module")
def x2():
    robot = Robot(load_robot_spec(X2))
    return robot, ShowSession._stand_pose(SimpleNamespace(robot=robot))


def leaned(lock: FootLock, stand: Pose, deg: float) -> Pose:
    """The stand turned forward by ``deg`` about its ankle midpoint (the X2 faces +x)."""
    feet, _ = lock._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    pivot = feet.mean(0)
    q = quat_of(np.array([0.0, math.radians(deg), 0.0]))
    z = np.zeros(3)
    return Pose(pivot + qrot(q, stand.root_pos - pivot), qmul(q, stand.root_quat), stand.joint_pos.copy(),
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
