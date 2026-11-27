"""M7 step follow (show/stepper.py) on the AgiBot X2 Ultra package: steps toward a drifted robot's ghost, a walking
person followed (their planted feet moved), a kick not taken for walking, the legs given back when the person lifts a
foot during a drift's steps."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from policy_arena.core.robot import Robot, load_robot_spec
from policy_arena.show.footlock import FootLock, FootLockCfg
from policy_arena.show.session import Pose, ShowSession
from policy_arena.show.stepper import StepCfg, StepFollow

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
DT = 0.02
pytestmark = pytest.mark.skipif(not (X2 / "robot.yaml").exists(), reason="X2 Ultra package not present")


@pytest.fixture(scope="module")
def x2():
    robot = Robot(load_robot_spec(X2))
    return robot, ShowSession._stand_pose(SimpleNamespace(robot=robot))


def _pose(stand: Pose, q=None, root=None) -> Pose:
    z = np.zeros(3)
    q = stand.joint_pos.copy() if q is None else q
    return Pose(stand.root_pos.copy() if root is None else root, stand.root_quat.copy(), q, np.zeros_like(q), z,
                z.copy())


def _follow(robot, stand, **kw) -> StepFollow:
    return StepFollow(FootLock(robot, DT, stand, FootLockCfg(min_knee_deg=0.0)), stand, StepCfg(**kw))


def _shifted(ik: FootLock, stand: Pose, d) -> Pose:
    """The stand moved by ``d`` (world xy): a person standing elsewhere (root translation on)."""
    root = stand.root_pos + np.array([d[0], d[1], 0.0])
    return _pose(stand, stand.joint_pos.copy(), root)


def test_a_drifted_robot_steps_back_to_the_ghost(x2):
    """The person stands at the origin, the robot 40 cm to their right: after the calm time the legs step left (the
    left foot leads, feet flat on landing), and once the robot is there the foot lock takes over again."""
    robot, stand = x2
    sf = _follow(robot, stand)
    sf.robot_xy = np.array([0.0, -0.40])
    still = _pose(stand)
    for _ in range(round(0.8 / DT)):
        sf(still)
        assert not sf.stepping  # not calm yet
    lifted, lead = 0.0, None
    for _ in range(round(1.6 / DT)):
        out = sf(still)
        if sf.stepping:
            feet, _ = sf.lock._fk(out.root_pos, out.root_quat, out.joint_pos)
            rise = feet[:, 2] - sf.lock.floor_z
            if lead is None and rise.max() > 0.02:
                lead = int(np.argmax(rise))
            lifted = max(lifted, float(rise.max()))
    assert sf.step_stats["drifts"] == 1 and lead == 0  # the left foot first: the ghost is to the robot's left
    assert 0.04 < lifted < 0.08
    assert sf.gen_feet[0, 1] > stand.root_pos[1] + 0.1  # the left foot landed further left
    sf.robot_xy = np.array([0.0, 0.0])  # the robot got there
    for _ in range(round(1.5 / DT)):
        sf(still)
    assert not sf.stepping and sf.lock.locked == (True, True)


def test_a_kick_is_not_walking_but_moved_feet_are(x2):
    """A foot raised and put back where it stood while the pelvis shakes 15 cm (a kick as the camera sees it) starts
    no steps; the person standing 30 cm further forward (both feet moved) does."""
    robot, stand = x2
    sf = _follow(robot, stand)
    ik = FootLock(robot, DT, stand)
    sf.robot_xy = np.array([0.0, 0.0])
    feet, quat = ik._fk(stand.root_pos, stand.root_quat, stand.joint_pos)
    for _ in range(round(1.0 / DT)):
        sf(_pose(stand))
    for k in range(round(1.2 / DT)):  # the right foot up 20 cm and back, the pelvis swaying 15 cm forward
        u = k / round(1.2 / DT)
        root = stand.root_pos + np.array([0.15 * np.sin(np.pi * u), 0.0, 0.0])
        q, _ = ik._solve_leg(0, root, stand.root_quat, stand.joint_pos, feet[0], quat[0])
        q, _ = ik._solve_leg(1, root, stand.root_quat, q, feet[1] + [0.0, 0.0, 0.2 * np.sin(np.pi * u)], quat[1])
        sf(_pose(stand, q, root), contact=(1.0, 0.0 if 0.1 < u < 0.9 else 1.0))
        assert not sf.stepping
    for _ in range(round(1.5 / DT)):
        sf(_shifted(ik, stand, (0.30, 0.0)))
        if sf.stepping:
            break
    assert sf.stepping and sf.reason == "walk"


def test_a_lifted_foot_ends_a_drifts_steps(x2):
    """While the robot walks back to a drifted ghost, the person lifting a foot (a kick coming) ends the steps at once:
    the legs are the person's again, and no new steps for the cooldown."""
    robot, stand = x2
    sf = _follow(robot, stand)
    sf.robot_xy = np.array([0.30, 0.0])
    for _ in range(round(1.5 / DT)):
        sf(_pose(stand))
    assert sf.stepping and sf.reason == "drift"
    sf(_pose(stand), contact=(1.0, 0.0))
    assert not sf.stepping and sf.cooldown > 0 and sf.step_stats["aborts"] == 1
    for _ in range(round(1.0 / DT)):
        sf(_pose(stand))
    assert not sf.stepping


def test_the_lock_is_seen_through(x2):
    """The session and the page read the foot lock's settings and state through the step follow (``cfg.balance``,
    ``feet``, ``locked``, ``fwd_cm`` ...): its own are named apart."""
    robot, stand = x2
    sf = _follow(robot, stand)
    sf(_pose(stand))
    assert sf.cfg is sf.lock.cfg and sf.cfg.balance and sf.feet is sf.lock.feet and sf.prev is sf.lock.prev
    assert sf.locked == sf.lock.locked and sf.fwd_cm == sf.lock.fwd_cm and sf.stats is sf.lock.stats
    assert sf.phase == sf.lock.phase and not sf.stepping
