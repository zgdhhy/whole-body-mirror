"""F3-a: the show split into a compute end and a sim end (policy_arena/split.py, show/split.py). In lockstep with
an in-process sim end the split stage must be bit for bit the single-process ShowStage: the same robot state after
every step, through entries, a rezero, a fall and its respawn, a policy error and a recenter.

Runs on test_show's hopper; the X2 with SuperMimic 13k on a recorded stream runs when eval's stage-A streams are
there (eval/runs, not in git)."""

# ruff: noqa: F811  (an imported fixture is also the tests' argument)

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from test_show import FakeBridge, show_workspace  # noqa: F401  (fixture)

from policy_arena.agent import Agent
from policy_arena.core.robot import load_robot
from policy_arena.show.session import ShowCfg
from policy_arena.show.split import ComputeEnd, RemoteShowStage, SplitShowStage
from policy_arena.show.stage import ShowStage, ShowStageCfg
from policy_arena.split import (
    Actuation,
    Command,
    RobotState,
    SimEnd,
    SimWorld,
    check_layout,
    ground_forces,
    mirror,
    model_fingerprint,
    robot_loader,
)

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
    world.apply(Command(2, None, RobotState.read(r, agent.data), reset_id=1))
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


class Ends:
    """A sim end and a compute end wired together without threads: every state is answered inside ``send``."""

    def __init__(self, policy, **kw):
        self.bridge = FakeBridge(["hip_l", "knee_l", "hip_r"])
        self.stage = RemoteShowStage(ShowStageCfg(layout="overlay", show=ShowCfg(smoothing=0.0, entry_blend_s=0.1)), bridge=self.bridge)
        self.agent = self.stage.start(policy)
        self.stage.session.now = lambda: self.stage.time
        self.clock = 0.0
        self.drop = False  # lose the commands
        self.states = []
        self.sim = SimEnd(lambda name: self.agent.robot, self.state_out, now=lambda: self.clock, **kw)
        self.compute = ComputeEnd(self.stage, self.command_out, self.connect, retry_s=0.0, now=lambda: self.clock)

    def connect(self, actuation):
        if self.drop:
            raise ConnectionError("no route to the sim end")
        return self.sim.connect(actuation)

    def state_out(self, state):
        self.states.append(state)
        self.compute.heard = self.clock
        self.compute.handle(state)

    def command_out(self, cmd):
        if not self.drop:
            self.sim.submit(cmd)

    def run(self, steps):
        for _ in range(steps):
            self.sim.step()
            self.clock += 0.02


def test_remote_ends_in_lockstep_are_the_single_process_stage(show_workspace):
    single = ShowStage(ShowStageCfg(layout="overlay", show=ShowCfg(smoothing=0.0, entry_blend_s=0.1)),
                       bridge=FakeBridge(["hip_l", "knee_l", "hip_r"]))
    a1 = single.start(show_workspace / "show_policy")
    single.session.now = lambda: single.time
    ends = Ends(show_workspace / "show_policy", lockstep=True)
    a2, s2 = ends.agent, ends.stage
    q = lambda k: [0.3 + 0.2 * np.sin(0.04 * k), 0.4 + 0.3 * np.sin(0.06 * k), 0.3 - 0.2 * np.sin(0.04 * k)]
    rows = []

    def events(stage, agent, bridge, k):
        if k == 120:
            stage.session.cfg.fall_height = 10.0
        if k == 122:
            stage.session.cfg.fall_height = -1.0
        if k == 200:
            stage.recenter()
        bridge.push(q(k))

    def settled(compute):  # after step k - 1, before step k
        k = compute.steps
        rows.append((s2.time, a2.steps, s2.session.mode, s2.session.falls, ends.sim.world.data.qpos.copy(), a2.data.xpos.copy(),
                     {n: v.copy() for n, v in a2.inputs.items()}))
        events(s2, a2, ends.bridge, k)

    ends.compute.on_step = settled
    events(s2, a2, ends.bridge, 0)
    ends.sim.step()  # the handshake
    ends.run(321)
    for k in range(320):
        events(single, a1, single.bridge, k)
        single.step()
        time, steps, mode, falls, qpos, xpos, inputs = rows[k]
        assert (time, steps, mode, falls) == (single.time, a1.steps, single.session.mode, single.session.falls), k
        assert np.array_equal(a1.data.qpos, qpos), k
        assert np.array_equal(a1.data.xpos, xpos), k
        assert all(np.array_equal(a1.inputs[n], inputs[n]) for n in inputs), k
    assert [e["reason"] for e in single.episodes] == ["fell", "recenter"] == [e["reason"] for e in s2.episodes]
    assert ends.sim.stats["held"] == 0 and s2.held == 0


def test_a_missing_command_holds_the_target_and_a_lost_one_is_resent(show_workspace):
    ends = Ends(show_workspace / "show_policy", wait_s=0.0, lost_s=0.5)
    ends.run(30)
    sim = ends.sim
    assert sim.stats["on_time"] == 29 and sim.stats["held"] == 0  # the first state was the handshake
    target = sim.target.copy()
    ends.drop = True
    ends.run(3)
    assert sim.stats["held"] == 3 and np.array_equal(sim.target, target)
    assert ends.agent.steps == 31 and ends.stage.held == 2  # held steps are settled, too (28 + 3; the last state is due)
    ends.stage.recenter()  # the reset's command is lost, too
    reset_id = sim.world.reset_id
    ends.run(2)
    assert sim.world.reset_id == reset_id
    ends.drop = False
    ends.run(2)
    assert sim.world.reset_id == reset_id + 1
    last = ends.states[-1]  # mirrored again: the compute end's robot is the state it got
    assert last.reset_id == reset_id + 1 and np.array_equal(ends.agent.data.qpos[:3], last.root_pos)


def test_losing_the_compute_end_puts_the_robot_back_at_the_origin(show_workspace):
    ends = Ends(show_workspace / "show_policy", wait_s=0.0, lost_s=0.5)
    ends.run(20)
    home = ends.sim.world.home
    ends.stage.session.cfg.trigger = "button"
    ends.stage.session.round = "running"
    ends.drop = True
    ends.run(40)
    sim = ends.sim
    assert sim.stats["lost"] >= 1 and sim.session == 0
    assert np.array_equal(sim.world.data.qpos[:3], home.root_pos)
    ends.drop = False
    ends.run(5)
    assert sim.session and ends.compute.session == sim.session and ends.compute.lost >= 1
    assert ends.stage.session.round == "idle" and ends.compute.status == "connected"


def test_pausing_the_sim_end_is_not_a_loss(show_workspace):
    ends = Ends(show_workspace / "show_policy", wait_s=0.0, lost_s=0.5)
    ends.run(20)
    steps = ends.agent.steps
    ends.sim.pause(True)
    ends.run(100)
    assert ends.agent.steps - steps <= 1 and ends.sim.stats["lost"] == 0 and ends.compute.status == "paused"
    ends.sim.pause(False)
    ends.run(10)
    assert ends.sim.stats["lost"] == 0 and ends.compute.lost == 0 and ends.agent.steps > steps + 5


def test_states_sent_before_the_handshake_are_dropped(show_workspace):
    ends = Ends(show_workspace / "show_policy", wait_s=0.0, lost_s=0.5)
    ends.run(1)  # the handshake, inside the first state
    first = ends.states[0]
    assert first.session == 0 and ends.compute.session
    ends.run(5)
    session, steps = ends.compute.session, ends.compute.steps
    ends.compute.handle(first)  # still in flight while the handshake ran
    assert ends.compute.session == session and ends.compute.lost == 0 and ends.compute.steps == steps
    ends.run(5)
    assert ends.sim.stats["held"] == 0 and ends.compute.lost == 0


def test_the_sim_end_loads_robots_by_name_and_reports_ground_forces(show_workspace):
    agent = Agent.from_policy(show_workspace / "show_policy")
    load = robot_loader([show_workspace])
    robot = load(agent.robot.name)
    assert robot is load(agent.robot.name) and model_fingerprint(robot.model) == model_fingerprint(agent.robot.model)
    with pytest.raises(ValueError, match="no robot named"):
        load("nobody")
    world = SimWorld(robot, Actuation.of(agent))
    m = robot.model
    forces = []
    for _ in range(100):  # the hopper falls over and bounces: on the floor now and then
        world.drive(agent.default_joint_pos.copy())
        forces.append(ground_forces(robot, world.data))
    f = np.array(forces)
    assert f.shape == (100, m.nbody) and f.sum() > 0 and not f[:, 0].any()  # the floor's own contacts are not the robot's
    assert all(m.body_rootid[b] == m.body_rootid[robot.root_body_id] for b in np.flatnonzero(f.sum(0)))


def test_memory_is_released_after_a_scene_rebuild_only(show_workspace, monkeypatch):
    from policy_arena.show import remote, web

    calls = []
    for module in (web, remote):  # the single-process page, the sim end's
        monkeypatch.setattr(module, "release_memory", lambda name=module.__name__: calls.append(name))
    marks = SimpleNamespace(update=lambda *_: None)
    single = SimpleNamespace(show=None, root_marks=marks)
    page = remote.RemotePage(Ends(show_workspace / "show_policy").sim, lambda payload: {}, port=0)
    try:
        for decorate in (lambda rebuilt: web.ShowWeb.decorate(single, rebuilt), page.decorate):
            before = len(calls)
            decorate(False)
            assert len(calls) == before
            decorate(True)
            assert len(calls) == before + 1
        assert calls == [web.__name__, remote.__name__]
    finally:
        page.close()


def test_releasing_memory_is_a_noop_without_glibc(monkeypatch):
    from policy_arena.show import web

    def missing(error):
        def load(name):
            raise error
        return load

    for load in (missing(OSError()), missing(TypeError()), lambda name: object()):  # no library, CDLL(None), no symbol
        monkeypatch.setattr(web.ctypes, "CDLL", load)
        web.release_memory()


class PageBridge(FakeBridge):
    """FakeBridge with what the page reads."""

    def snapshot(self):
        return {"state": self.state, "options": {"source": "replay:x", "root_translation": False}}

    def camera(self):
        return (7, b"image")


def test_the_page_is_served_by_the_sim_end_and_commanded_on_the_compute_end(show_workspace):
    import json

    from policy_arena.show.remote import ComputePage, RemotePage

    ends = Ends(show_workspace / "show_policy", wait_s=0.0, lost_s=0.5)
    ends.bridge.__class__ = PageBridge
    compute = ComputePage(ends.stage, ends.bridge)

    def forward(payload):  # the page service
        return json.loads(json.dumps(compute.request(json.dumps(payload))))

    page = RemotePage(ends.sim, forward, port=0)
    try:
        assert page.snapshot()["split"]["compute"] == "disconnected" and page.remote.actors == []
        ends.run(30)
        page.receive_snapshot(compute.snapshot())
        page.receive_view(compute.view())
        with page.remote.lock:
            page.controller.clock.advance(0.02)
        a = page.remote.actors[0]
        assert a.robot is ends.sim.world.robot and np.array_equal(a.data.qpos, ends.sim.world.data.qpos)
        assert a.ref is not None and a.ref.qpos.shape == (1, a.robot.model.nq) and page.remote.time == ends.stage.time
        assert ends.stage.session.mode == "stand" and not page.ghost  # no round yet: no ghost, as in the show
        page.receive_view({**compute.view(), "ghost": True})  # as in a round
        with page.remote.lock:  # the scene: the sim end's robot with the compute end's reference as its ghost
            assert page.view.refresh(page.ghost, True, 0.02)
            page.decorate(True)
        d = page.view.display
        assert d.shown(0, "r") and d.shown(0, "g")
        src, dst = d.maps[0]["r"]
        assert np.array_equal(d.data.qpos[dst], a.data.qpos[src])
        snap = page.snapshot()
        assert snap["split"]["compute"] == "connected" and snap["agent"]["name"] == "hold"
        page.controller.dispatch({"command": "play"})
        assert ends.sim.paused and page.snapshot()["playback"]["paused"]
        page.controller.dispatch({"command": "play"})
        assert not ends.sim.paused
        page.controller.dispatch({"command": "settings", "follow": False, "extra_buffer": 2})
        assert not page.controller.follow and ends.stage.session.cfg.extra_buffer == 2
        assert page.snapshot()["playback"]["extra_buffer"] == 2  # the compute end's snapshot after the command
        page.controller.dispatch({"command": "recenter"})
        assert ends.stage.episodes[-1]["reason"] == "recenter" and page.controller.camera_request
        with pytest.raises(ValueError, match="Not available"):
            page.controller.dispatch({"command": "next"})
        with pytest.raises(ValueError):
            page.controller.dispatch({"command": "settings", "extra_buffer": 99})
        assert page.controller.files(str(show_workspace), "video")["path"] == str(show_workspace)
        assert compute.camera() == (7, b"image")
    finally:
        page.close()


def stage_a_stream() -> Path | None:
    streams = sorted((EVAL / "runs").glob("hold_m1m2_rec1_*_a.npz")) if (EVAL / "runs").is_dir() else []
    return streams[0] if streams else None


@pytest.mark.skipif(stage_a_stream() is None, reason="no stage-A stream in eval/runs")
def test_split_matches_on_the_x2_with_supermimic_13k():
    import sys

    sys.path.insert(0, str(EVAL))
    from stage_b_track import POLICIES
    from stage_b_track import FakeBridge as StreamBridge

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

