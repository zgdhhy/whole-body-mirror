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
from dataclasses import dataclass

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


@dataclass
class Actuation:
    """How joint targets drive the actuators (the Agent's control settings): what the compute end tells the sim
    end in the handshake. ``qadr`` / ``dadr``: the policy joints' qpos / qvel addresses (PD torques)."""

    robot: str  # the robot's name (and variant)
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
        name = f"{r.name}:{r.variant}" if getattr(r, "variant", None) else r.name
        pd = agent.control == "pd"
        return cls(name, model_fingerprint(r.model), agent.control, agent.decimation, agent.actuators.copy(),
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


class SimWorld:
    """The sim end's physics: one robot in its MjData, driven by commands."""

    def __init__(self, robot, actuation: Actuation):
        actuation.check(robot)
        check_layout(robot)
        self.robot, self.act = robot, actuation
        self.data = robot.new_data()
        mujoco.mj_forward(robot.model, self.data)
        self.seq = -1

    def state(self, stepped: bool = False) -> RobotState:
        return RobotState.read(self.robot, self.data, self.seq, stepped)

    def apply(self, cmd: Command) -> RobotState:
        m, d = self.robot.model, self.data
        if cmd.reset is not None:
            mujoco.mj_resetData(m, d)
            cmd.reset.write(self.robot, d)
            mujoco.mj_forward(m, d)
        if cmd.target is not None:
            drive(m, d, self.act, cmd.target)
        self.seq = cmd.seq
        return self.state(cmd.target is not None)
