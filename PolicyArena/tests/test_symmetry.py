"""Symmetrized inference (symmetry.py) on the AgiBot X2 Ultra: the joint mirror map against the model's kinematics,
the input maps against observations computed in the mirrored world, and the symmetrized policy being exactly
symmetric (skipped without the X2 package or the exported SuperMimic policy)."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import mujoco
import numpy as np
import pytest

from policy_arena.core.math_utils import quat_rotate
from policy_arena.core.motion import MotionSource
from policy_arena.core.robot import load_robot
from policy_arena.symmetry import S, joint_mirror

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
POLICY = X2 / "policies" / "x2_gencoord_13k"
CLIPS = X2 / "motions" / "test"
pytestmark = pytest.mark.skipif(not (X2 / "robot.yaml").exists(), reason="X2 Ultra package not present")


def _quat(q):  # the rotation S R S: (w, x, y, z) -> (w, -x, y, -z)
    return q * np.array([1.0, -1.0, 1.0, -1.0])


def _axial(w):
    return -S * w


def test_joint_mirror_matches_the_kinematics():
    robot = load_robot(X2)
    perm, sign = joint_mirror(robot, robot.joint_names)
    names = robot.joint_names
    assert names[perm[names.index("left_knee_joint")]] == "right_knee_joint"
    assert sign[names.index("left_hip_roll_joint")] == -1 and sign[names.index("left_hip_pitch_joint")] == 1
    assert sign[names.index("waist_yaw_joint")] == -1 and perm[names.index("waist_yaw_joint")] == names.index("waist_yaw_joint")
    m, d = robot.model, robot.new_data()
    rng = np.random.default_rng(0)
    lo, hi = robot.soft_joint_range.T
    mlo, mhi = np.where(sign > 0, lo[perm], -hi[perm]), np.where(sign > 0, hi[perm], -lo[perm])
    lo, hi = np.maximum(lo, mlo), np.minimum(hi, mhi)  # poses whose mirror is within the limits too (waist yaw)
    for _ in range(5):
        q = rng.uniform(lo, hi)
        pos = []
        for joints in (q, sign * q[perm]):
            robot.write_state(d, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), joints, np.zeros(3),
                              np.zeros(3), np.zeros(len(q)))
            mujoco.mj_kinematics(m, d)
            pos.append(d.xpos.copy())
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if not name.startswith(robot.prefix):
                continue
            other = name.replace("left", "@").replace("right", "left").replace("@", "right")
            o = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, other)
            assert np.allclose(S * pos[0][b], pos[1][o], atol=6e-3), name  # the arms: URDF rounding


@pytest.fixture(scope="module")
def agent():
    if not (POLICY / f"{POLICY.name}.onnx").is_file():
        pytest.skip("x2_gencoord_13k is not exported")
    from policy_arena.agent import Agent

    a = Agent.from_policy(POLICY)
    src = MotionSource(CLIPS)
    a.clip = src.clip(src.index("dance_latino_chase_mambo_pivot_R_001__A311"), a.robot.root_body)
    a.set_clip(a.clip)
    a.set_symmetric(True)
    return a


def test_input_maps_equal_the_observations_of_the_mirrored_world(agent):
    """Mirror the reference clip and the robot's state, observe again: the inputs are the mapped ones."""
    from policy_arena.agent import Agent

    a = agent
    a.set_clip(a.clip, 40)
    for _ in range(25):
        a.step()
    mir = a.mirror
    c = a.clip
    assert list(c.joint_names) == a.joint_names  # the clip's joints in policy order: mirrored by the same map
    flipped = dataclasses.replace(
        c, root_pos=c.root_pos * S, root_quat=_quat(c.root_quat), joint_pos=c.joint_pos[:, mir.perm] * mir.sign,
        joint_vel=c.joint_vel[:, mir.perm] * mir.sign, root_lin_vel_w=c.root_lin_vel_w * S,
        root_ang_vel_w=_axial(c.root_ang_vel_w))
    b = Agent.from_policy(POLICY)
    b.set_clip(flipped, a.start_frame)
    b.frame, b.steps, b.start_frame = a.frame, a.steps, a.start_frame
    r = a.robot
    qd = a.data.qvel[r.dadr]
    lin, ang = r.root_lin_vel_w(a.data), quat_rotate(r.root_quat(a.data), r.root_ang_vel_b(a.data))
    r.write_state(b.data, r.root_pos(a.data) * S, _quat(r.root_quat(a.data)), mir.apply(a.data.qpos[r.qadr]),
                  lin * S, _axial(ang), mir.apply(qd))
    mujoco.mj_forward(r.model, b.data)
    for g in b.groups.values():
        g.reset()
    b.last_action = mir.apply(a.last_action)
    got = b._observe()
    want = mir.inputs(a.inputs)
    for k in want:
        assert np.allclose(got[k], want[k], atol=1e-4), (k, np.abs(got[k] - want[k]).max())


def test_symmetrized_policy_is_exactly_symmetric(agent):
    a = agent
    a.set_clip(a.clip, 100)
    for _ in range(10):
        a.step()
    act = a.mirror.act(a.backend, a.inputs, a)
    act_of_mirror = a.mirror.act(a.backend, a.mirror.inputs(a.inputs), a)
    assert np.allclose(a.mirror.apply(act), act_of_mirror, atol=1e-5)
