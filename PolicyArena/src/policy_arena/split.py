"""The policy and the physics as two ends (F3): the compute end runs the policy on a mirror of the robot's state, the
sim end (a stand-in for the real robot) runs the physics. No transport here: the ends exchange ``Command`` and
``RobotState`` (show/split.py runs them in one process; the ROS nodes carry them over the network).

One control step: the compute end sends a ``Command`` (joint targets; sim-only: a reset of the world first), the sim
end applies it and answers with the ``RobotState`` after the step. ``mirror`` writes that state into the compute
end's MjData and runs the forward pass: positions, orientations, velocities and centres of mass depend on qpos, qvel
and the model only, so the observations computed on the mirror are bit for bit those of the simulated data. Contact
forces are not mirrored (they depend on the controls and the solver's warm start): read them on the sim end.

This module imports neither the policy runtimes nor the show: the sim end needs MuJoCo and the robot only.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


def drive(m: mujoco.MjModel, d: mujoco.MjData, act, target: np.ndarray) -> None:
    """The physics of one control step: ``act.decimation`` MuJoCo steps holding the joint targets (position
    actuators, or PD torques on motors), then a forward pass. ``act``: an Agent, or its ``Actuation``."""
    for _ in range(act.decimation):
        if act.control == "position":
            d.ctrl[act.actuators] = target
        else:
            tau = act.kp * (target - d.qpos[act.qadr]) - act.kd * d.qvel[act.dadr]
            d.ctrl[act.actuators] = np.clip(tau / act.gear, act.ctrl_lo, act.ctrl_hi)
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)


def model_fingerprint(m: mujoco.MjModel) -> str:
    """A short hash of what the physics and the kinematics depend on: both ends must load the same robot."""
    h = hashlib.sha1()
    h.update(np.array([m.nq, m.nv, m.nu, m.nbody, m.njnt, m.ngeom], dtype=np.int64).tobytes())
    for a in (m.opt.timestep, m.body_mass, m.body_pos, m.body_quat, m.body_inertia, m.jnt_range, m.dof_damping,
              m.dof_armature, m.actuator_gainprm, m.actuator_biasprm, m.actuator_ctrlrange, m.geom_size, m.geom_friction):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def ground_forces(robot, d: mujoco.MjData) -> np.ndarray:
    """Normal force (N) each body of the model gets from anything outside the robot (the floor): a sim-end reading
    (the mirror's contact forces are not the simulated ones)."""
    m = robot.model
    root = m.body_rootid[robot.root_body_id]
    out = np.zeros(m.nbody)
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
        mine1, mine2 = m.body_rootid[b1] == root, m.body_rootid[b2] == root
        if mine1 == mine2:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        out[b1 if mine1 else b2] += abs(f6[0])
    return out


def robot_loader(roots):
    """``load(name)`` for ``SimEnd``: the robot whose robot.yaml under one of ``roots`` has that ``name``
    ("name:variant": that variant). Loaded robots are kept."""
    from policy_arena.core.robot import load_robot, load_robot_spec

    cache = {}

    def load(name: str):
        if name not in cache:
            base, _, variant = name.partition(":")
            found = [p for root in roots for p in sorted(Path(root).rglob("robot.yaml")) if load_robot_spec(p).name == base]
            if not found:
                raise ValueError(f"the sim end has no robot named {base!r} (robot.yaml under {[str(r) for r in roots]})")
            cache[name] = load_robot(found[0], variant or None)
        return cache[name]

    return load


@dataclass
class Actuation:
    """How joint targets drive the actuators (the Agent's control settings): what the compute end tells the sim
    end in the handshake. ``qadr`` / ``dadr``: the policy joints' qpos / qvel addresses (PD torques)."""

    robot: str  # the robot's name ("name:variant" for a variant)
    fingerprint: str  # model_fingerprint of the robot's model
    control: str  # position | pd
    decimation: int
    actuators: np.ndarray
    qadr: np.ndarray
    dadr: np.ndarray
    kp: np.ndarray | None = None
    kd: np.ndarray | None = None
    gear: np.ndarray | None = None
    ctrl_lo: np.ndarray | None = None
    ctrl_hi: np.ndarray | None = None

    @classmethod
    def of(cls, agent) -> Actuation:
        r = agent.robot
        pd = agent.control == "pd"
        return cls(r.name, model_fingerprint(r.model), agent.control, agent.decimation, agent.actuators.copy(),
                   agent.qadr.copy(), agent.dadr.copy(), *(getattr(agent, k).copy() if pd else None
                                                          for k in ("kp", "kd", "gear", "ctrl_lo", "ctrl_hi")))

    def check(self, robot) -> None:
        """The sim end's side of the handshake: its robot must be the compute end's."""
        mine = model_fingerprint(robot.model)
        if mine != self.fingerprint:
            raise ValueError(f"robot mismatch: the compute end runs {self.robot} ({self.fingerprint}), "
                             f"the sim end loaded {robot.name} ({mine})")
        if self.control not in ("position", "pd"):
            raise ValueError(f"unknown control {self.control!r}")
        if self.decimation < 1:
            raise ValueError(f"decimation {self.decimation} < 1")


@dataclass
class RobotState:
    """The robot's state after a control step, split as a real robot would report it.

    A real robot's drivers give the joints and the IMU (``joint_pos``, ``joint_vel``, ``root_quat``,
    ``root_ang_vel_b``: the base's angular velocity in its own frame); ``root_pos`` and ``root_lin_vel_w`` exist in
    simulation only (on a robot: a state estimator). Joint arrays in the robot's joint order, float64 as simulated.
    """

    seq: int  # the command this state answers (-1: none yet)
    stepped: bool  # the physics ran for it
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_quat: np.ndarray
    root_ang_vel_b: np.ndarray
    root_pos: np.ndarray  # sim only
    root_lin_vel_w: np.ndarray  # sim only
    reset_id: int = 0  # the last reset command applied (0: none)
    tick: int = 0  # the sim end's control step
    session: int = 0  # the handshake it runs under (0: none, the compute end has to connect)
    paused: bool = False  # the sim end is paused: no command expected

    @classmethod
    def read(cls, robot, d: mujoco.MjData, seq: int = -1, stepped: bool = False) -> RobotState:
        fq, fd = robot.free_qadr, robot.free_dadr
        return cls(seq, stepped, d.qpos[robot.qadr].copy(), d.qvel[robot.dadr].copy(), d.qpos[fq + 3 : fq + 7].copy(),
                   d.qvel[fd + 3 : fd + 6].copy(), d.qpos[fq : fq + 3].copy(), d.qvel[fd : fd + 3].copy())

    def write(self, robot, d: mujoco.MjData) -> None:
        """Into ``d``'s qpos / qvel (no forward pass)."""
        fq, fd = robot.free_qadr, robot.free_dadr
        d.qpos[fq : fq + 3] = self.root_pos
        d.qpos[fq + 3 : fq + 7] = self.root_quat
        d.qpos[robot.qadr] = self.joint_pos
        d.qvel[fd : fd + 3] = self.root_lin_vel_w
        d.qvel[fd + 3 : fd + 6] = self.root_ang_vel_b
        d.qvel[robot.dadr] = self.joint_vel


def check_layout(robot) -> None:
    """``RobotState`` covers the whole state: the model's qpos / qvel are the free joint and the robot's joints."""
    m = robot.model
    q = {robot.free_qadr + i for i in range(7)} | {int(a) for a in robot.qadr}
    v = {robot.free_dadr + i for i in range(6)} | {int(a) for a in robot.dadr}
    if q != set(range(m.nq)) or v != set(range(m.nv)) or m.na:
        raise ValueError(f"{robot.name}: the model has state outside the robot's free joint and joints "
                         f"(nq {m.nq}, nv {m.nv}, na {m.na}): it cannot be mirrored")


def mirror(robot, d: mujoco.MjData, state: RobotState) -> None:
    """The compute end: ``state`` into its MjData, kinematics only (positions, velocities, centres of mass)."""
    state.write(robot, d)
    mujoco.mj_forward(robot.model, d)


@dataclass
class Command:
    """The compute end's answer to a state: the joint targets of one control step (policy joint order).

    ``target`` None: no physics this step (the robot lies fallen, the agent idles or failed). ``reset`` (sim only):
    put the world into this state first, as ``Robot.write_state`` does (``mj_resetData``, the state, a forward pass):
    the robot back on its stand. A real robot cannot do either; there they become "hold still" / "damp".
    """

    seq: int
    target: np.ndarray | None
    reset: RobotState | None = None
    reset_id: int = 0  # numbers the resets from 1: a resent reset is applied once
    tick: int = -1  # the state's tick this answers
    session: int = 0


class SimWorld:
    """The sim end's physics: one robot in its MjData, driven by commands."""

    def __init__(self, robot, actuation: Actuation):
        actuation.check(robot)
        check_layout(robot)
        self.robot, self.act = robot, actuation
        self.data = robot.new_data()
        mujoco.mj_forward(robot.model, self.data)
        self.seq = -1
        self.reset_id = 0
        self.home: RobotState | None = None  # the first reset: the robot on its stand at the origin

    def state(self, stepped: bool = False) -> RobotState:
        s = RobotState.read(self.robot, self.data, self.seq, stepped)
        s.reset_id = self.reset_id
        return s

    def reset(self, state: RobotState) -> None:
        """As ``Robot.write_state``."""
        mujoco.mj_resetData(self.robot.model, self.data)
        state.write(self.robot, self.data)
        mujoco.mj_forward(self.robot.model, self.data)

    def apply_reset(self, cmd: Command) -> bool:
        """The command's reset, unless it was applied before (the compute end resends it until a state shows it)."""
        if cmd.reset is None or cmd.reset_id == self.reset_id:
            return False
        self.home = self.home or cmd.reset
        self.reset(cmd.reset)
        self.reset_id = cmd.reset_id
        return True

    def drive(self, target: np.ndarray) -> None:
        drive(self.robot.model, self.data, self.act, target)

    def apply(self, cmd: Command) -> RobotState:
        self.apply_reset(cmd)
        if cmd.target is not None:
            self.drive(cmd.target)
        self.seq = cmd.seq
        return self.state(cmd.target is not None)


class SimEnd:
    """The sim end's clock without a transport: every control step it sends the state and waits for the command
    answering it (``Command.tick``).

    Real time: at most ``wait_s``; without one the last target is held (``held``), a command that comes later is
    dropped (``late``; its reset still counts). After ``lost_s`` of wall clock without a command the compute end is
    gone: the robot goes back to its stand at the origin, still, and the session ends (the states' ``session`` is 0)
    until the compute end connects again. ``lockstep``: every step waits for its command, however long.

    ``step`` runs in one thread; ``submit`` (commands), ``connect`` and ``pause`` may come from others.
    """

    def __init__(self, load, send, lockstep: bool = False, wait_s: float = 0.010, lost_s: float = 0.5,
                 now=time.monotonic):
        self.load, self.send = load, send  # load(robot name) -> Robot; send(RobotState)
        self.lockstep, self.wait_s, self.lost_s, self.now = lockstep, wait_s, lost_s, now
        self.cond = threading.Condition()
        self.world: SimWorld | None = None
        self.session = 0
        self.tick = 0
        self.paused = False
        self.closed = False
        self.target: np.ndarray | None = None  # the last target, held when a command is missing
        self.stats = {"steps": 0, "on_time": 0, "held": 0, "late": 0, "lost": 0}
        self.rtt: deque[float] = deque(maxlen=200_000)  # s from a state out to the command answering it in
        self.on_step = None  # called after every step's physics with the world (recording)
        self._stepped = False
        self._inbox: Command | None = None
        self._heard = None  # wall clock of the last command (or the handshake)
        self._sent_at: dict[int, float] = {}  # tick -> when its state went out (the last ones)

    def connect(self, actuation: Actuation) -> tuple[int, int]:
        """The handshake: load the compute end's robot (checked); the new session's id and the tick it starts after
        (states up to that tick were sent before it)."""
        robot = self.load(actuation.robot)
        world = SimWorld(robot, actuation)
        with self.cond:
            self.world, self.session = world, time.time_ns()  # unique across restarts of the sim end
            self.target, self._inbox, self._stepped = None, None, False
            self._heard = None  # lost counts from the first command on
            self.cond.notify_all()
            return self.session, self.tick

    def submit(self, cmd: Command) -> None:
        with self.cond:
            if not self.session or cmd.session != self.session:
                return
            self._heard = self.now()
            sent = self._sent_at.pop(cmd.tick, None)
            if sent is not None:
                self.rtt.append(self._heard - sent)
            if cmd.tick < self.tick:
                self.stats["late"] += 1
                if self.world.apply_reset(cmd):
                    self.target = None
                return
            self._inbox = cmd
            self.cond.notify_all()

    def pause(self, paused: bool) -> None:
        with self.cond:
            self.paused = paused
            self._heard = None  # a pause is not a loss
            self.cond.notify_all()

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def state(self) -> RobotState:
        with self.cond:
            s = self.world.state(self._stepped) if self.world is not None else RobotState(-1, False, *[np.zeros(0)] * 6)
            s.tick, s.session, s.paused = self.tick, self.session, self.paused
            return s

    def step(self) -> bool:
        """One control step: the state out, the command in, the physics. False: nothing ran (no robot yet, paused,
        disconnected, closed); the state was still sent (the heartbeat; empty without a robot)."""
        with self.cond:
            self.tick += 1
            session, tick = self.session, self.tick
        state = self.state()
        with self.cond:
            self._sent_at[tick] = self.now()
            self._sent_at.pop(tick - 100, None)
        self.send(state)
        with self.cond:
            if self.closed or self.paused or self.world is None or not session:
                return False
            deadline = None if self.lockstep else self.now() + self.wait_s
            while not (self.closed or self.paused or self.session != session
                       or (self._inbox is not None and self._inbox.tick == tick)):
                left = None if deadline is None else deadline - self.now()
                if left is not None and left <= 0:
                    break
                self.cond.wait(left)
            if self.closed or self.paused or self.session != session:
                return False
            cmd, self._inbox = self._inbox, None
            self.stats["steps"] += 1
            if cmd is not None and cmd.tick == tick:
                self.stats["on_time"] += 1
                self.world.apply(cmd)
                self.target, self._stepped = cmd.target, cmd.target is not None
            else:
                if cmd is not None:
                    self.stats["late"] += 1
                    if self.world.apply_reset(cmd):
                        self.target = None
                self.stats["held"] += 1
                self._stepped = self.target is not None
                if self._stepped:
                    self.world.drive(self.target)
                if self._heard is not None and self.now() - self._heard >= self.lost_s:
                    self._lose()
            if self.on_step is not None:
                self.on_step(self)
            return True

    def _lose(self) -> None:
        self.stats["lost"] += 1
        self.session, self.target, self._stepped = 0, None, False
        if self.world.home is not None:
            self.world.reset(self.world.home)
