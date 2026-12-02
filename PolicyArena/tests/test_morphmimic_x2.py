"""The MorphMimic X2 Ultra package (assets/agibot-x2-ultra-mm): its robot against MorphMimic's deployment constants
(x2.json), its kinematics against x2motion's model, and the policy plugin's inputs against MorphMimic's own numpy
implementation (deploy/sim2sim/obs.py). Parts that need the sibling checkouts are skipped without them."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "assets" / "agibot-x2-ultra-mm"
POLICY = PACKAGE / "policies" / "x2_all_A"
DEPLOY = POLICY / "x2.json"
MORPHMIMIC = ROOT.parent / "morphmimic"
X2ULTRA_XML = ROOT.parent / "x2motion" / "assets" / "robot" / "x2_ultra" / "x2_ultra.xml"
TEST_CLIPS = ROOT / "assets" / "agibot-x2-ultra" / "motions" / "test"

needs_package = pytest.mark.skipif(not DEPLOY.is_file() or not (PACKAGE / "scene.xml").is_file(),
                                   reason="the MorphMimic X2 package is not exported")
needs_model = pytest.mark.skipif(not (POLICY / "policy.onnx").is_file(), reason="policy.onnx is not exported")


@pytest.fixture(scope="module")
def deploy():
    return json.loads(DEPLOY.read_text())["robot"]


@pytest.fixture(scope="module")
def robot():
    from policy_arena.core.robot import load_robot

    return load_robot(PACKAGE)


@needs_package
def test_robot_matches_the_deployment_constants(robot, deploy):
    from policy_arena.policy import load_policy_spec

    native = deploy["native_joint_names"]
    assert robot.joint_names == native and len(native) == 31
    assert robot.untracked_joints == {"head_yaw_joint", "head_pitch_joint"}
    assert robot.tracked_body_names == deploy["tracked_bodies"] and robot.anchor_body == deploy["anchor_body"]
    assert np.allclose(robot.default_joint_pos, deploy["default_joint_pos"], atol=1e-7)
    m = robot.model
    assert m.opt.timestep == pytest.approx(deploy["timing"]["physics_dt"])
    spec = load_policy_spec(POLICY)
    assert spec.control_dt == pytest.approx(deploy["timing"]["physics_dt"] * deploy["timing"]["decimation"])
    act = robot.joint_actuator
    assert (act >= 0).all() and robot.actuator_is_position[act].all()
    assert np.allclose(m.actuator_gainprm[act, 0], deploy["pd"]["kp"], rtol=1e-6)
    assert np.allclose(-m.actuator_biasprm[act, 2], deploy["pd"]["kd"], rtol=1e-6)
    assert np.allclose(m.actuator_forcerange[act, 1], deploy["pd"]["effort_limit"], rtol=1e-6)
    assert np.allclose(m.dof_armature[robot.dadr], 0.03) and np.allclose(m.dof_frictionloss[robot.dadr], 0.3)


@needs_package
@pytest.mark.skipif(not X2ULTRA_XML.is_file(), reason="x2motion is not next to this checkout")
def test_kinematics_equal_x2motions_model(robot):
    """x2motion's references play on this robot unchanged: same joints, axes and body placements by name."""
    theirs = mujoco.MjModel.from_xml_path(str(X2ULTRA_XML))
    ours, P = robot.model, robot.prefix
    for j in range(theirs.njnt):
        name = mujoco.mj_id2name(theirs, mujoco.mjtObj.mjOBJ_JOINT, j)
        if theirs.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        k = mujoco.mj_name2id(ours, mujoco.mjtObj.mjOBJ_JOINT, P + name)
        assert k >= 0, name
        assert np.allclose(theirs.jnt_axis[j], ours.jnt_axis[k]), name
    for b in range(1, theirs.nbody):
        name = mujoco.mj_id2name(theirs, mujoco.mjtObj.mjOBJ_BODY, b)
        k = mujoco.mj_name2id(ours, mujoco.mjtObj.mjOBJ_BODY, P + name)
        if k < 0:
            continue
        assert np.allclose(theirs.body_pos[b], ours.body_pos[k], atol=1e-6), name
        assert np.allclose(theirs.body_quat[b], ours.body_quat[k], atol=1e-6), name


@needs_package
@needs_model
def test_x2motion_clips_play_and_are_tracked():
    from policy_arena.agent import Agent
    from policy_arena.core.motion import MotionSource

    agent = Agent.from_policy(POLICY)
    src = MotionSource(TEST_CLIPS)
    clip = src.clip(src.index("jog_backward_loop_001__A040_M"), agent.robot.root_body)
    agent.set_clip(clip)
    assert agent.error is None and agent.backend.obj.lookahead_frames == 10
    for _ in range(150):
        agent.step()
    m = agent.metrics
    assert m.fell_at is None and m.mean_reward > 0.6, m.summary()


@needs_package
@needs_model
@pytest.mark.skipif(not (MORPHMIMIC / "deploy" / "sim2sim" / "obs.py").is_file(), reason="morphmimic is not next to this checkout")
def test_plugin_inputs_equal_morphmimics_deploy_code():
    """The plugin's history, goal and joint targets equal deploy/sim2sim/obs.py's from the same measurements."""
    from policy_arena.agent import Agent
    from policy_arena.core.motion import MotionSource

    ms = importlib.util.spec_from_file_location("morphmimic_obs", MORPHMIMIC / "deploy" / "sim2sim" / "obs.py")
    obs = importlib.util.module_from_spec(ms)
    sys.modules[ms.name] = obs  # dataclasses look their module up
    try:
        ms.loader.exec_module(obs)
    finally:
        sys.modules.pop(ms.name, None)
    doc = json.loads(DEPLOY.read_text())
    mm = obs.Robot.from_dict(doc["robot"])

    agent = Agent.from_policy(POLICY)
    src = MotionSource(TEST_CLIPS)
    agent.set_clip(src.clip(src.index("dance_hiphop_james_brown_R_002__A313_M"), agent.robot.root_body))
    plugin, r = agent.backend.obj, agent.robot
    history = obs.History(plugin.history_length)
    imu = mujoco.mj_name2id(r.model, mujoco.mjtObj.mjOBJ_BODY, r.prefix + "pelvis")
    slots = [r.tracked_body_names.index(b) for b in mm.tracked_bodies]
    last = np.zeros(29)
    for _ in range(40):
        d = agent.data
        q, dq = d.qpos[r.qadr].copy(), d.qvel[r.dadr].copy()
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(r.model, d, mujoco.mjtObj.mjOBJ_XBODY, imu, vel, 1)
        want_hist = history.push(obs.proprio_frame(mm, q, dq, d.xquat[imu].copy(), vel[:3], last))
        ref, idx = agent.ref, agent.ref.window(agent.frame, 10)
        states = np.zeros((10, 240))
        states[:, :29] = mm.to_canonical(ref.joint_pos[idx])
        states[:, 29:58] = mm.to_canonical_delta(ref.joint_vel[idx])
        states[:, 58:100] = ref.body_pos_w[idx][:, slots].reshape(10, -1)
        states[:, 100:156] = ref.body_quat_w[idx][:, slots].reshape(10, -1)
        want_goal = obs.goal_motion(states, mm.anchor_quat(d.xquat[imu] / np.linalg.norm(d.xquat[imu]), q))
        frames_before = None if plugin.frames is None else plugin.frames.copy()
        got_hist, got_goal = plugin.observation(agent)
        plugin.frames = frames_before  # observation() pushed: let the step push it again
        assert np.allclose(got_hist, want_hist, atol=1e-5)
        assert np.allclose(got_goal, want_goal, atol=1e-5)
        agent.step()
        last = plugin.last_action.copy()
        assert np.allclose(agent.action_target, mm.targets(last), atol=1e-6)
