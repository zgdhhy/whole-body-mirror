"""Robot-state checks shared by the front ends: contacts, joint limits, ground penetration.

Distances are metres and angles radians.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from policy_arena.core.reference import RefTrack
from policy_arena.core.robot import Robot

PENETRATION_TOL = 0.005  # contacts shallower than this are resting contact, not penetration
JOINT_TOL = 1e-4  # numerical slack on joint ranges


def _robot_geoms(robot: Robot, model: mujoco.MjModel, contact) -> tuple[bool, bool]:
    bodies = model.geom_bodyid[[contact.geom1, contact.geom2]]
    belongs = model.body_rootid[bodies] == robot.root_body_id
    return bool(belongs[0]), bool(belongs[1])


def contacts(robot: Robot, data: mujoco.MjData) -> dict:
    """Active contacts of the robot after a physics step: with the environment, with itself, total normal force."""
    model = robot.model
    environment, self_contact, normal_force = 0, 0, 0.0
    for index in range(data.ncon):
        contact = data.contact[index]
        if contact.efc_address < 0:
            continue
        a, b = _robot_geoms(robot, model, contact)
        if not (a or b):
            continue
        if a and b:
            self_contact += 1
        else:
            environment += 1
            force = np.zeros(6)
            mujoco.mj_contactForce(model, data, index, force)
            normal_force += abs(float(force[0]))
    return {"environment": environment, "self": self_contact, "normal_force": normal_force}


def penetration(robot: Robot, data: mujoco.MjData, tol: float = PENETRATION_TOL) -> tuple[float, float, int]:
    """(deepest penetration into the environment, deepest self-penetration, self-colliding pairs) of the current
    pose; needs mj_collision (or mj_forward). Only geom pairs the MJCF lets collide are seen."""
    model = robot.model
    env, own, pairs = 0.0, 0.0, 0
    for index in range(data.ncon):
        contact = data.contact[index]
        depth = -float(contact.dist)
        if depth <= tol:
            continue
        a, b = _robot_geoms(robot, model, contact)
        if a and b:
            own, pairs = max(own, depth), pairs + 1
        elif a or b:
            env = max(env, depth)
    return env, own, pairs


def joint_excess(robot: Robot, joint_pos: np.ndarray) -> np.ndarray:
    """How far each joint (robot joint order, last axis) is outside its MJCF range; 0 inside."""
    lo, hi = robot.joint_range[:, 0], robot.joint_range[:, 1]
    return np.maximum(np.maximum(lo - joint_pos, joint_pos - hi), 0.0)


@dataclass(eq=False)  # compared (and hashed) by identity: views of a check are cached per object
class ClipCheck:
    """Per-frame kinematic checks of a reference clip on a robot (arrays of length T)."""

    joint_excess: np.ndarray  # (T,) largest joint-range excess of the frame
    worst_joint: np.ndarray  # (T,) robot joint index of that excess (-1: none)
    joints_over: np.ndarray  # (T,) number of joints outside their range
    floor_penetration: np.ndarray  # (T,) deepest penetration into the environment
    self_penetration: np.ndarray  # (T,) deepest self-penetration
    self_pairs: np.ndarray  # (T,) self-colliding geom pairs
    root_height: np.ndarray  # (T,)
    joint_names: list[str]
    fps: float

    @property
    def T(self) -> int:
        return len(self.root_height)

    def frame(self, f: int) -> dict:
        w = int(self.worst_joint[f])
        return {"joints_over": int(self.joints_over[f]), "joint_excess": float(self.joint_excess[f]),
                "worst_joint": self.joint_names[w] if w >= 0 else None,
                "floor_penetration": float(self.floor_penetration[f]),
                "self_penetration": float(self.self_penetration[f]), "self_pairs": int(self.self_pairs[f]),
                "root_height": float(self.root_height[f])}

    def summary(self) -> dict:
        """Clip totals: how many frames break each check and the worst value."""
        j = self.joint_excess > JOINT_TOL
        worst = int(np.argmax(self.joint_excess))
        return {"frames": self.T, "duration": (self.T - 1) / self.fps,
                "joint_frames": int(j.sum()), "max_joint_excess": float(self.joint_excess.max(initial=0.0)),
                "max_joint": self.joint_names[int(self.worst_joint[worst])] if j.any() else None,
                "floor_frames": int((self.floor_penetration > 0).sum()),
                "max_floor_penetration": float(self.floor_penetration.max(initial=0.0)),
                "self_frames": int((self.self_pairs > 0).sum()),
                "max_self_penetration": float(self.self_penetration.max(initial=0.0)),
                "min_root_height": float(self.root_height.min(initial=np.inf)),
                "max_root_height": float(self.root_height.max(initial=-np.inf))}

    def flags(self) -> dict[str, np.ndarray]:
        """Per check, the frames that break it."""
        return {"joint": self.joint_excess > 0, "floor": self.floor_penetration > 0, "self": self.self_pairs > 0}

    def segments(self, limit: int = 200) -> list[dict]:
        """Runs of consecutive frames breaking a check, in frame order: {check, start, end (inclusive), peak}."""
        values = {"joint": self.joint_excess, "floor": self.floor_penetration, "self": self.self_penetration}
        out = []
        for check, bad in self.flags().items():
            edges = np.flatnonzero(np.diff(np.concatenate([[0], bad.astype(np.int8), [0]])))
            for start, stop in zip(edges[::2], edges[1::2]):
                out.append({"check": check, "start": int(start), "end": int(stop - 1),
                            "peak": float(values[check][start:stop].max())})
        out.sort(key=lambda s: (s["start"], s["check"]))
        return out[:limit]

    def timeline(self, bins: int = 400) -> dict:
        """The checks over the clip in at most ``bins`` bins, each the maximum of its frames (spikes survive)."""
        T = self.T
        n = min(bins, T)
        edges = np.linspace(0, T, n + 1).astype(int)
        def pool(a, reduce=np.maximum):
            return reduce.reduceat(np.asarray(a, dtype=np.float64), edges[:-1]) if T else np.zeros(0)
        return {"frames": T, "bins": n, "start": edges[:-1].tolist(),
                "joint": pool(self.joint_excess), "floor": pool(self.floor_penetration),
                "self": pool(self.self_pairs), "self_depth": pool(self.self_penetration),
                "height": pool(self.root_height, np.minimum)}  # dips (falls, crouches) survive


def check_clip(robot: Robot, ref: RefTrack, tol: float = PENETRATION_TOL) -> ClipCheck:
    """Pose the robot in every frame of ``ref`` (kinematics + collision detection only, no dynamics)."""
    m = robot.model
    d = mujoco.MjData(m)
    excess = joint_excess(robot, ref.joint_pos)
    excess[excess <= JOINT_TOL] = 0.0
    over = (excess > 0).sum(1)
    worst = np.where(over > 0, excess.argmax(1), -1)
    T = ref.T
    floor, own, pairs = np.zeros(T), np.zeros(T), np.zeros(T, dtype=int)
    for f in range(T):
        d.qpos[:] = ref.qpos[f]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        floor[f], own[f], pairs[f] = penetration(robot, d, tol)
    return ClipCheck(joint_excess=excess.max(1, initial=0.0), worst_joint=worst, joints_over=over,
                     floor_penetration=floor, self_penetration=own, self_pairs=pairs,
                     root_height=ref.root_pos[:, 2].copy(), joint_names=list(robot.joint_names), fps=ref.fps)
