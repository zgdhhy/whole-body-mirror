"""Motion replay (no policy) and the shared core it is built on, on the tiny self-contained robot."""

from __future__ import annotations


import numpy as np
import pytest
from test_core import JOINTS

from policy_arena.replay.stage import ReplayStage


def _clip(path, T=31, fps=30.0, root_z=0.55, joints=None, names=JOINTS):
    jp = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1)) if joints is None else joints
    kw = {"joint_names": np.array(names)} if names is not None else {}
    np.savez(path, fps=fps, root_pos=np.tile([0, 0, root_z], (T, 1)), root_quat=np.tile([1.0, 0, 0, 0], (T, 1)),
             joint_pos=jp, **kw)
    return path


@pytest.fixture()
def stage(workspace) -> ReplayStage:
    st = ReplayStage()
    st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "stand.npz")
    return st


def test_puppet_shows_the_recorded_frames(stage):
    p = stage.puppets[0]
    assert p.kind == "replay" and p.error is None and p.ref.fps == 30.0 and p.ref.T == 61  # the clip's own rate
    for _ in range(10):
        stage.step()
    assert p.frame == 10 and np.allclose(p.data.qpos, p.ref.qpos[10])
    assert np.allclose(p.data.xpos[p.robot.root_body_id], p.ref.root_pos[10])  # forwarded, not just written


def test_checks_find_joint_range_and_floor_problems(workspace):
    T = 20
    joints = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1))
    joints[5:8, 0] = 1.5  # hip_l range is [-1, 1]
    _clip(workspace / "bad.npz", T=T, root_z=0.3, joints=joints)  # legs are 0.55 m long: they reach into the floor
    st = ReplayStage()
    p = st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "bad.npz")
    summary = p.check.summary()
    assert summary["joint_frames"] == 3 and summary["max_joint"] == "hip_l"
    assert summary["max_joint_excess"] == pytest.approx(0.5)
    assert summary["floor_frames"] == T and summary["max_floor_penetration"] > 0.1
    st.seek(6 / 30)
    row = st.frame_rows()[0]
    assert row["joints_over"] == 1 and row["worst_joint"] == "hip_l" and row["joint_excess"] == pytest.approx(0.5)
    assert np.isclose(p.data.qpos[p.robot.qadr[0]], 1.5)  # shown as recorded, not clipped to the range
    assert p.joint_unit("hip_l") == ("deg", pytest.approx(180 / np.pi))
    st.seek(0.0)
    assert st.frame_rows()[0]["joints_over"] == 0


