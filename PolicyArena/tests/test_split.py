"""F3-a: the show split into a compute end and a sim end (policy_arena/split.py, show/split.py). In lockstep with
an in-process sim end the split stage must be bit for bit the single-process ShowStage: the same robot state after
every step, through entries, a rezero, a fall and its respawn, a policy error and a recenter.

Runs on test_show's hopper; the X2 with SuperMimic 13k on a recorded stream runs when eval's stage-A streams are
there (eval/runs, not in git)."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from policy_arena.agent import Agent
from policy_arena.core.robot import load_robot
from policy_arena.show.session import ShowCfg
from policy_arena.show.split import SplitShowStage
from policy_arena.show.stage import ShowStage, ShowStageCfg
from policy_arena.split import Actuation, Command, RobotState, SimWorld, check_layout, mirror
from test_show import FakeBridge, show_workspace  # noqa: F401  (fixture)

EVAL = Path(__file__).resolve().parents[3] / "eval"


class Boom:
    """A backend that fails (and resets like the one it wraps)."""

    def __init__(self, backend):
        self.backend = backend

    def __call__(self, *_):
        raise RuntimeError("boom")

    def __getattr__(self, name):
        return getattr(self.backend, name)


def pair(policy, cfg=lambda: ShowCfg(smoothing=0.0, entry_blend_s=0.1), bridge=lambda: FakeBridge(["hip_l", "knee_l", "hip_r"])):
    """A ShowStage and a SplitShowStage on the same policy, each with its own bridge."""
    out = []
    for cls in (ShowStage, SplitShowStage):
        b = bridge()
        stage = cls(ShowStageCfg(layout="overlay", show=cfg()), bridge=b)
        agent = stage.start(policy)
        stage.session.now = lambda stage=stage: stage.time
        out.append((stage, b, agent))
    return out


def same(single, split, where, sim=True):
    """``sim``: compare the sim end's state too (it follows a reset with the next command)."""
    (s1, _, a1), (s2, _, a2) = single, split
    d1, d2 = a1.data, s2.sim.data
    if sim:
        assert np.array_equal(d1.qpos, d2.qpos) and np.array_equal(d1.qvel, d2.qvel), f"{where}: robot state differs"
    assert np.array_equal(d1.qpos, a2.data.qpos) and np.array_equal(d1.xpos, a2.data.xpos), f"{where}: mirror differs"
    assert s1.time == s2.time and a1.steps == a2.steps and a1.episode == a2.episode, where
    assert s1.session.mode == s2.session.mode and s1.session.falls == s2.session.falls, where
    assert a1.inputs.keys() == a2.inputs.keys() and all(np.array_equal(a1.inputs[k], a2.inputs[k]) for k in a1.inputs), where


def test_split_stage_is_the_single_process_stage_bit_for_bit(show_workspace):
    single, split = pair(show_workspace / "show_policy")
    same(single, split, "start", sim=False)
    t = np.arange(400) * 0.02
    for k in range(400):
        q = [0.3 + 0.2 * np.sin(2 * t[k]), 0.4 + 0.3 * np.sin(3 * t[k]), 0.3 - 0.2 * np.sin(2 * t[k])]
        for stage, b, agent in (single, split):
            if k == 120:  # a fall: the robot lies still, then respawns on the stand
                stage.session.cfg.fall_height = 10.0
            if k == 122:
                stage.session.cfg.fall_height = -1.0
            if k == 200:  # a policy error: back to the stand
                agent.ok, agent.backend = agent.backend, Boom(agent.backend)
            if k == 201:
                agent.backend = agent.ok
            if k == 300:
                stage.recenter()
            b.push(q, epoch=int(k >= 250), yaw=0.3 if k >= 250 else 0.0, valid=not 150 <= k < 160)
            stage.step()
        same(single, split, f"step {k}")
    assert [e["reason"] for e in single[0].episodes] == ["fell", "error", "recenter"] and split[2].steps > 50


def test_mirror_reproduces_the_kinematics(show_workspace):
    robot = load_robot(show_workspace / "robot" / "robot.yaml")
    check_layout(robot)
    m, rng = robot.model, np.random.default_rng(0)
    sim, mir = robot.new_data(), robot.new_data()
    sim.qpos[:] = robot.model.qpos0 + 0.1 * rng.standard_normal(m.nq)
    sim.qpos[3:7] /= np.linalg.norm(sim.qpos[3:7])
    sim.qvel[:] = rng.standard_normal(m.nv)
    sim.ctrl[:] = rng.standard_normal(m.nu)
    for _ in range(5):
        mujoco.mj_step(m, sim)
    mujoco.mj_forward(m, sim)
    mirror(robot, mir, RobotState.read(robot, sim))
    for name in ("qpos", "qvel", "xpos", "xquat", "xmat", "xipos", "cvel", "subtree_com", "cdof", "cinert"):
        assert np.array_equal(getattr(sim, name), getattr(mir, name)), name


def test_reset_command_is_write_state(show_workspace):
    agent = Agent.from_policy(show_workspace / "show_policy")
    world = SimWorld(agent.robot, Actuation.of(agent))
    r = agent.robot
    J = len(r.joint_names)
    for _ in range(3):
        world.apply(Command(1, np.full(len(agent.joint_names), 0.3)))
    r.write_state(agent.data, [0.1, 0.2, 0.6], [0.9, 0.1, 0.0, 0.0] / np.linalg.norm([0.9, 0.1]), np.full(J, 0.2),
                  [0.1, 0.0, 0.0], [0.0, 0.2, 0.0], np.full(J, 0.5))
    world.apply(Command(2, None, RobotState.read(r, agent.data)))
    for name in ("qpos", "qvel", "xpos", "ctrl", "qacc_warmstart", "time"):
        assert np.array_equal(getattr(world.data, name), getattr(agent.data, name)), name
    target = np.full(len(agent.joint_names), 0.1)
    state = world.apply(Command(3, target))
    agent.physics(target)
    assert state.seq == 3 and state.stepped and np.array_equal(world.data.qpos, agent.data.qpos)


def test_handshake_rejects_another_robot(show_workspace, tmp_path):
    agent = Agent.from_policy(show_workspace / "show_policy")
    act = Actuation.of(agent)
    assert act.control == "pd" and act.decimation == agent.decimation and np.array_equal(act.kp, agent.kp)
    other = load_robot(show_workspace / "robot" / "robot.yaml")
    other.model.body_mass[1] += 1.0
    with pytest.raises(ValueError, match="robot mismatch"):
        SimWorld(other, act)


def stage_a_stream() -> Path | None:
    streams = sorted((EVAL / "runs").glob("hold_m1m2_rec1_*_a.npz")) if (EVAL / "runs").is_dir() else []
    return streams[0] if streams else None


@pytest.mark.skipif(stage_a_stream() is None, reason="no stage-A stream in eval/runs")
def test_split_matches_on_the_x2_with_supermimic_13k():
    import sys

    sys.path.insert(0, str(EVAL))
    from stage_b_track import POLICIES, FakeBridge as StreamBridge

    a = dict(np.load(stage_a_stream(), allow_pickle=False))
    stages = []
    for cls in (ShowStage, SplitShowStage):
        stage = cls(ShowStageCfg(layout="overlay", show=ShowCfg(lookahead=11, smoothing=1.0)))
        stage.bridge = StreamBridge(a, lambda stage=stage: stage.time)
        agent = stage.start(POLICIES["sm13k"])
        stage.session.now = lambda stage=stage: stage.time
        stages.append((stage, stage.bridge, agent))
    for k in range(250):
        for stage, _, _ in stages:
            stage.step()
        same(stages[0], stages[1], f"step {k}")
    assert stages[0][0].session.mode == "live"

