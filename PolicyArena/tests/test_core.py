"""Core tests on a tiny self-contained robot (no external data needed)."""

from __future__ import annotations

import pickle
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from policy_arena.agent import Agent
from policy_arena.arena import Arena
from policy_arena.core.motion import MotionSource, load_clip
from policy_arena.obs import ObsGroup

ROBOT_XML = """
<mujoco model="hopper2">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="base" pos="0 0 0.6">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.05" mass="2"/>
      <body name="thigh_l" pos="0 0.08 -0.05">
        <joint name="hip_l" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.5"/>
        <body name="shin_l" pos="0 0 -0.25">
          <joint name="knee_l" type="hinge" axis="0 1 0" range="0 2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.3"/>
        </body>
      </body>
      <body name="thigh_r" pos="0 -0.08 -0.05">
        <joint name="hip_r" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.5"/>
        <body name="shin_r" pos="0 0 -0.25">
          <joint name="knee_r" type="hinge" axis="0 1 0" range="0 2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.3"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="hip_l" ctrlrange="-30 30" ctrllimited="true"/>
    <motor joint="knee_l" ctrlrange="-30 30" ctrllimited="true"/>
    <motor joint="hip_r" ctrlrange="-30 30" ctrllimited="true"/>
    <motor joint="knee_r" ctrlrange="-30 30" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
JOINTS = ["hip_l", "knee_l", "hip_r", "knee_r"]

PLUGIN = '''
import numpy as np

class HoldPose:
    """Outputs zero actions (hold the default pose) and records what it was given."""

    def __init__(self, spec, robot, gain=1.0):
        self.calls = 0
        self.gain = gain

    def reset(self):
        self.calls = 0

    def act(self, inputs, agent):
        self.calls += 1
        assert inputs["obs"].shape == (1, 3 * (4 + 4 + 3))
        return np.zeros(len(agent.joint_names))
'''


@pytest.fixture()
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "robot").mkdir()
    (tmp_path / "robot" / "robot.xml").write_text(ROBOT_XML)
    # A standing clip: base at 0.55 m, knees slightly bent, 2 s at 30 fps (resampled to 50 Hz by the arena).
    T = 61
    t = np.arange(T) / 30
    jp = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1)) + 0.05 * np.sin(2 * np.pi * t)[:, None]
    np.savez(tmp_path / "stand.npz", fps=30.0, root_pos=np.tile([0, 0, 0.55], (T, 1)), root_quat=np.tile([1.0, 0, 0, 0], (T, 1)),
             joint_pos=jp, joint_names=np.array(JOINTS))
    pol = tmp_path / "plugin_policy"
    pol.mkdir()
    (pol / "hold.py").write_text(PLUGIN)
    (pol / "policy.yaml").write_text(yaml.safe_dump({
        "name": "hold", "robot": "../robot/robot.xml", "format": "plugin", "plugin": "hold.py:HoldPose", "plugin_args": {"gain": 2.0},
        "control_dt": 0.02, "default_joint_pos": [0.1, 0.2, 0.1, 0.2],
        "action": {"scale": 0.5, "control": "pd", "kp": 60.0, "kd": 2.0},
        "inputs": {"obs": {"history": 3, "terms": ["joint_pos_rel", "joint_vel_rel", "projected_gravity"]}},
    }))
    return tmp_path


def test_robot_from_plain_xml(workspace):
    from policy_arena.core.robot import load_robot

    r = load_robot(workspace / "robot" / "robot.xml")
    assert r.joint_names == JOINTS
    assert r.root_body == "base" and (r.joint_actuator >= 0).all() and not r.actuator_is_position.any()
    # no floor in the MJCF: one is added
    assert sum(int(r.model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_PLANE) for g in range(r.model.ngeom)) == 1


def test_resample_and_formats(workspace):
    c = load_clip(workspace / "stand.npz")
    assert c.fps == 30 and c.length == 61
    r = c.resampled(50)
    assert r.length == 101 and np.allclose(r.duration, c.duration)
    assert np.allclose(r.joint_pos[0], c.joint_pos[0]) and np.allclose(r.joint_pos[-1], c.joint_pos[-1])
    assert np.allclose(r.joint_pos[5], c.joint_pos[3])  # t = 0.1 s exists in both
    # csv (Unitree layout, xyzw) and GMR pkl give the same clip
    a = np.concatenate([c.root_pos, c.root_quat[:, [1, 2, 3, 0]], c.joint_pos], 1)
    (workspace / "csv").mkdir()
    np.savetxt(workspace / "csv" / "stand.csv", a, delimiter=",")
    (workspace / "csv" / "fps.txt").write_text("30")
    (workspace / "csv" / "manifest.csv").write_text("name,keep\nstand,1\n")  # not a clip: skipped
    src = MotionSource(workspace / "csv")
    assert src.names == ["stand"]
    c2 = src.clip(0)
    assert np.allclose(c2.joint_pos, c.joint_pos) and np.allclose(c2.root_quat, c.root_quat)
    with open(workspace / "stand.pkl", "wb") as f:
        pickle.dump({"fps": 30, "root_pos": c.root_pos, "root_rot": c.root_quat[:, [1, 2, 3, 0]], "dof_pos": c.joint_pos}, f)
    c3 = load_clip(workspace / "stand.pkl")
    assert np.allclose(c3.joint_vel, c.joint_vel)


def test_history_ordering():
    class Fake:
        k = 0

    from policy_arena import obs as O

    O.register_term("_a")(lambda a: np.array([a.k, a.k]))
    O.register_term("_b")(lambda a: np.array([10 + a.k]))
    f = Fake()
    tm = ObsGroup("x", {"history": 3, "terms": ["_a", "_b"]})
    ti = ObsGroup("y", {"history": 3, "flatten": "time_major", "terms": ["_a", "_b"]})
    for k in range(3):
        f.k = k
        a, b = tm.compute(f)[0], ti.compute(f)[0]
    # after pushes 0, 1, 2 (oldest -> newest)
    assert a.tolist() == [0, 0, 1, 1, 2, 2, 10, 11, 12]
    assert b.tolist() == [0, 0, 10, 1, 1, 11, 2, 2, 12]
    tm.reset()
    f.k = 7
    assert tm.compute(f)[0].tolist() == [7, 7, 7, 7, 7, 7, 17, 17, 17]  # first push fills the history


def test_plugin_pd_policy_and_episode(workspace):
    ar = Arena()
    a = ar.add_policy(workspace / "plugin_policy")
    assert a.control == "pd" and a.decimation == 4 and a.backend.obj.gain == 2.0
    ar.add_motions(workspace / "stand.npz")
    assert a.error is None and a.ref.T == 101
    while not a.done:
        ar.step()
    # mjlab semantics: T steps for a T-frame clip (the last frame is tracked twice)
    assert a.steps == a.ref.T == a.metrics.steps
    assert a.backend.obj.calls == a.ref.T
    # PD to the default pose keeps the robot near the reference and the torques inside ctrlrange
    assert np.all(np.abs(a.data.ctrl) <= 30 + 1e-9)
    assert a.metrics.fell_at is None or a.metrics.fell_at > 0.2
    s = a.metrics.summary()
    assert 0 < s["normalized_return"] <= 1.0


def test_reference_pose_scores_perfectly(workspace):
    a = Agent.from_policy(workspace / "plugin_policy")
    a.set_clip(load_clip(workspace / "stand.npz"))
    r = a.ref
    for frame in range(r.T):
        a.robot.write_state(a.data, r.root_pos[frame], r.root_quat[frame], r.joint_pos[frame],
                            r.root_lin_vel_w[frame], r.root_ang_vel_w[frame], r.joint_vel[frame])
        a.metrics.update(a, frame, None, None, a.fall)
    assert a.metrics.mean_reward > 0.999
    assert a.metrics.fell_at is None


def test_incompatible_clip_reports_error(workspace):
    T = 10
    np.savez(workspace / "other.npz", fps=50.0, root_pos=np.zeros((T, 3)), root_quat=np.tile([1.0, 0, 0, 0], (T, 1)),
             joint_pos=np.zeros((T, 2)), joint_names=np.array(["a", "b"]))
    ar = Arena()
    a = ar.add_policy(workspace / "plugin_policy")
    ar.add_motions(workspace / "other.npz")
    assert a.error and "lacks joints" in a.error and a.done
    ar.step()  # does not raise


def test_reference_below_floor_warns(workspace):
    from policy_arena.core.reference import RefTrack
    from policy_arena.core.robot import load_robot

    r = load_robot(workspace / "robot" / "robot.xml")
    assert RefTrack(load_clip(workspace / "stand.npz"), r, 50).warning is None
    # The same motion 10 cm lower (as when a clip retargeted to a shorter robot is played): reported, with the clip's robot.
    with np.load(workspace / "stand.npz") as d:
        clip = {k: d[k] for k in d.files}
    clip["root_pos"] = clip["root_pos"] - [0, 0, 0.1]
    np.savez(workspace / "sunk.npz", robot="x2", **clip)
    ref = RefTrack(load_clip(workspace / "sunk.npz"), r, 50)
    assert ref.warning and "'x2'" in ref.warning and 0.1 < ref.ground_depth < 0.13
    ar = Arena()
    ar.add_policy(workspace / "plugin_policy")
    ar.add_motions(workspace / "sunk.npz")
    assert any(e["kind"] == "warning" and "低于地面" in e["message"] for e in ar.events)


def test_agent_added_mid_clip_restarts_the_clip_for_everyone(workspace):
    ar = Arena()
    a = ar.add_policy(workspace / "plugin_policy")
    ar.add_motions(workspace / "stand.npz")
    for _ in range(20):
        ar.step()
    assert a.steps == 20 and ar.time > 0
    b = ar.add_policy(workspace / "plugin_policy")  # imported mid-clip: everyone starts again, together
    assert ar.time == 0 and a.steps == 0 and b.steps == 0 and a.episode == 2
    assert [e["reason"] for e in ar.episodes] == ["restarted"]  # the first run's score is kept
    assert any("restarting" in m for m in ar.messages)
    ar.step()  # one period each, no catch-up burst
    assert a.steps == 1 and b.steps == 1


def test_clip_names_are_unique_within_a_source(workspace):
    from policy_arena.core.ui.control import StageController

    for sub in ("a", "b", "c"):
        (workspace / "lib" / sub).mkdir(parents=True)
    with np.load(workspace / "stand.npz") as d:
        data = {k: d[k] for k in d.files}
    for rel in ("a/walk.npz", "b/walk.npz", "c/run.npz", "c/jump.npz"):
        np.savez(workspace / "lib" / rel, **data)
    c = load_clip(workspace / "stand.npz")
    np.savetxt(workspace / "lib" / "c" / "jump.csv", np.concatenate([c.root_pos, c.root_quat[:, [1, 2, 3, 0]], c.joint_pos], 1),
               delimiter=",")
    src = MotionSource(workspace / "lib")
    assert src.names == ["a/walk", "b/walk", "c/jump.csv", "c/jump.npz", "run"]  # plain stems where unique
    assert src.clip(1).name == "b/walk" and src.clip(1).path == workspace / "lib" / "b" / "walk.npz"
    ar = Arena()
    ar.add_motions(workspace / "lib")
    assert ar.select_name("b/walk") and ar.clip_idx == 1
    StageController(ar, file_dialog="web").dispatch({"command": "select", "clip": "a/walk"})
    assert ar.clip_idx == 0 and ar.clip_name == "a/walk"
    assert MotionSource(workspace / "lib" / "a").names == ["walk"]  # unique within the source


def test_clock_stops_at_the_end_of_the_clip(workspace):
    ar = Arena()
    a = ar.add_policy(workspace / "plugin_policy")
    ar.cfg.on_end = "stop"
    ar.add_motions(workspace / "stand.npz")
    while not ar.all_done:
        ar.step()
        assert ar.time <= ar.duration + 1e-9
    assert a.steps == a.ref.T and np.isclose(ar.time, ar.duration)


def test_eval_records_an_agent_error_and_goes_on(workspace, monkeypatch, capsys):
    import csv

    from policy_arena.cli import Eval

    step = Agent.step

    def failing(self):
        if self.name == "hold#2" and self.steps == 5:
            raise ValueError("policy actions must be finite")
        step(self)

    monkeypatch.setattr(Agent, "step", failing)
    out = workspace / "eval.csv"
    pol = str(workspace / "plugin_policy")
    Eval(policy=[pol, pol], motions=str(workspace / "stand.npz"), out=out).run()
    with out.open() as f:
        rows = {r["agent"]: r for r in csv.DictReader(f)}
    assert rows["hold"]["error"] == "" and float(rows["hold"]["normalized_return"]) > 0
    assert rows["hold#2"]["error"] == "ValueError: policy actions must be finite"
    assert rows["hold#2"]["steps"] == "5"  # metrics up to the failure
    assert "no successful clip" in capsys.readouterr().out
