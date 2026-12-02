"""The warm-up's left-right mirror (play page 热身): the robot faces the person, so the person's right hand is the
robot's left. A game and a capture (seen from behind the robot) are never mirrored.

The joint rule (partner on the other side; roll and yaw change sign, pitch keeps it) is checked on X2 Ultra by forward
kinematics: the mirrored pose's bodies must be the reflected partner bodies. The session and the stage are checked on
the show tests' tiny robot and fake bridge."""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np
import pytest
from test_play_mocap import play_stage  # noqa: F401  (fixture)
from test_show import show_workspace  # noqa: F401  (fixture)

from policy_arena.core.robot import Robot, load_robot_spec
from policy_arena.show import bridge as wire
from policy_arena.show.session import mirror_frame, mirror_map, side_partner

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
X2ULTRA_XML = Path(__file__).resolve().parents[2] / "x2motion" / "assets" / "robot" / "x2_ultra" / "x2_ultra.xml"
REFLECT = np.diag([1.0, -1.0, 1.0])
ASYMMETRY_M = 0.004  # the model's own left-right asymmetry (wrist / elbow offsets): 3.3 mm at worst


@pytest.fixture(scope="module")
def x2() -> Robot:
    return Robot(load_robot_spec(X2))


def frame(names, rng, contact=(1.0, 0.0)):
    q = rng.normal(size=4)
    return wire.WireFrame(time.time_ns(), 1, True, 0, 0.0, rng.normal(size=len(names)), rng.normal(size=len(names)),
                          rng.normal(size=3), q / np.linalg.norm(q), rng.normal(size=3), rng.normal(size=3),
                          np.array(contact))


def test_partner_names():
    assert side_partner("left_hip_roll_joint") == "right_hip_roll_joint"
    assert side_partner("right_wrist_yaw_joint") == "left_wrist_yaw_joint"
    assert side_partner("waist_yaw_joint") == "waist_yaw_joint"


def test_x2_joint_rule(x2):
    names = list(x2.joint_names)
    perm, sign = mirror_map(x2, names)
    col = {n: i for i, n in enumerate(names)}
    for i, n in enumerate(names):
        assert names[perm[i]] == side_partner(n)
        kind = "pitch" if ("pitch" in n or "knee" in n or "elbow" in n) else "roll/yaw"
        assert ("roll" in n or "yaw" in n) == (kind == "roll/yaw"), n  # every X2 joint is one of the two kinds
        assert sign[i] == (1.0 if kind == "pitch" else -1.0), n
    assert perm[col["left_shoulder_roll_joint"]] == col["right_shoulder_roll_joint"]
    assert perm[col["waist_yaw_joint"]] == col["waist_yaw_joint"] and sign[col["waist_yaw_joint"]] == -1.0


def _check_fk(model: mujoco.MjModel, names: list[str], perm, sign, poses: int = 50) -> float:
    """Worst distance between the mirrored pose's bodies and the reflected partner bodies (m)."""
    data = mujoco.MjData(model)
    jid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    if min(jid) < 0:  # this robot's names carry a prefix
        full = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j).split("/")[-1]: j for j in range(model.njnt)}
        jid = [full[n] for n in names]
    adr = model.jnt_qposadr[jid]
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(model.nbody)]
    other = [bodies.index(b.replace("left_", "@").replace("right_", "left_").replace("@", "right_")) for b in bodies]
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(poses):
        q = model.qpos0.copy()
        q[adr] = rng.uniform(model.jnt_range[jid, 0], model.jnt_range[jid, 1])
        root = rng.normal(size=4)
        q[0:3], q[3:7] = rng.normal(size=3), root / np.linalg.norm(root)
        f = wire.WireFrame(0, 0, True, 0, 0.0, q[adr], np.zeros(len(names)), q[0:3], q[3:7], np.zeros(3), np.zeros(3))
        m = mirror_frame(f, perm, sign)
        qm = q.copy()
        qm[adr], qm[0:3], qm[3:7] = m.joint_pos, m.root_pos_w, m.root_quat_w
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        pos = data.xpos.copy()
        data.qpos[:] = qm
        mujoco.mj_kinematics(model, data)
        for b in range(1, model.nbody):
            worst = max(worst, float(np.abs(REFLECT @ pos[b] - data.xpos[other[b]]).max()))
    return worst


def test_x2_mirror_is_the_reflected_body(x2):
    """Wrong signs or partners would be off by tens of cm; the rule is exact up to the model's own asymmetry."""
    names = list(x2.joint_names)
    perm, sign = mirror_map(x2, names)
    assert _check_fk(x2.model, names, perm, sign) < ASYMMETRY_M


@pytest.mark.skipif(not X2ULTRA_XML.is_file(), reason="x2motion is not next to this checkout")
def test_x2motion_model_agrees(x2):
    """The stream's angles are x2motion's: the same rule holds on its own model."""
    model = mujoco.MjModel.from_xml_path(str(X2ULTRA_XML))
    names = list(x2.joint_names)
    perm, sign = mirror_map(x2, names)
    assert _check_fk(model, names, perm, sign) < ASYMMETRY_M


def test_mirror_frame_twice_is_identity_and_turns_the_heading(x2):
    names = list(x2.joint_names)
    perm, sign = mirror_map(x2, names)
    rng = np.random.default_rng(2)
    f = frame(names, rng)
    m = mirror_frame(f, perm, sign)
    back = mirror_frame(m, perm, sign)
    for k in ("joint_pos", "joint_vel", "root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "contact"):
        assert np.allclose(getattr(back, k), getattr(f, k)), k
    assert m.seq == f.seq and m.valid == f.valid and m.heading_epoch == f.heading_epoch
    assert np.allclose(m.contact, [0.0, 1.0])  # left and right foot swapped
    w, x, y, z = f.root_quat_w
    wm, xm, ym, zm = m.root_quat_w
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    yaw_m = np.arctan2(2 * (wm * zm + xm * ym), 1 - 2 * (ym * ym + zm * zm))
    assert np.isclose(yaw_m, -yaw)
    # an angular velocity is an axial vector: it turns with the reflected rotation
    assert np.allclose(m.root_ang_vel_w, f.root_ang_vel_w * [-1, 1, -1])
    assert np.allclose(m.root_lin_vel_w, f.root_lin_vel_w * [1, -1, 1])


def test_unmirrorable_streams_are_refused(x2):
    names = [n for n in x2.joint_names if n != "right_knee_joint"]  # left knee without its partner
    with pytest.raises(ValueError):
        mirror_map(x2, names)
    with pytest.raises(ValueError):  # sides not named left_ / right_: nothing would be swapped
        mirror_map(x2, ["waist_yaw_joint", "waist_pitch_joint"])


def test_warmup_mirrors_and_games_and_captures_do_not(play_stage):  # noqa: F811
    stage, bridge = play_stage
    s = stage.session
    assert not s.mirror
    stage.mocap_start()
    assert s.mirror
    stage.mocap_pause()
    stage.mocap_start()  # resumed
    assert s.mirror
    stage.begin_round("game")
    assert not s.mirror and stage.mocap_state == "idle"
    stage.end_round("test")
    stage.mocap_start()
    assert s.mirror
    stage.begin_round("capture")
    assert not s.mirror


def test_session_follows_the_mirrored_stream(play_stage):  # noqa: F811
    """On the tiny robot (hip_l, knee_l, hip_r): with a mirror map the robot is given the partner angles; a round of
    another kind gets the stream as it is. The tiny robot's own joints cannot be mirrored: without a map the frames
    pass unmirrored (and a warning says so)."""
    stage, bridge = play_stage
    s = stage.session
    stage.mocap_start()
    bridge.push([0.1, 0.2, 0.3], count=5)
    for _ in range(5):
        stage.step()
    assert s._mirror_map is None and s.mirror  # the tiny robot: no left_/right_ joints
    s._mirror_map = (np.array([2, 1, 0]), np.array([1.0, 1.0, 1.0]))  # hip_l <-> hip_r
    bridge.push([0.1, 0.2, 0.3], count=60)
    for _ in range(60):
        stage.step()
    assert s.mode == "live"
    idx = [s.robot.joint_names.index(n) for n in ("hip_l", "knee_l", "hip_r")]
    assert np.allclose(s._head.joint_pos[idx], [0.3, 0.2, 0.1])
    stage.begin_round("game")
    bridge.push([0.1, 0.2, 0.3], count=60)
    for _ in range(60):
        stage.step()
    assert s.mode == "live" and np.allclose(s._head.joint_pos[idx], [0.1, 0.2, 0.3])
