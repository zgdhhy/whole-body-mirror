"""Left-right symmetrized inference: ``a = (pi(o) + M pi(M o)) / 2``.

A policy trained without a symmetry loss or mirrored data is not left-right symmetric: on a perfectly symmetric
stand SuperMimic GenCoord 13k leans 2 deg to the left (the same in mjlab, the training environment: the network's
own bias, a persistent right ankle roll command). Averaging the policy with its mirror image makes the controller
exactly symmetric, standing and tracking alike, for one more inference per step.

``M`` is the reflection through the robot's sagittal plane (y -> -y in the root frame):

* joints: each joint swaps with its partner (``left`` <-> ``right``; a centre joint with itself) and keeps or flips
  its sign, from the model: a hinge's angle keeps its sign when the reflected axis is the partner's (pitch axes) and
  flips when it is the opposite (roll and yaw axes). The model is checked to be mirror-symmetric at its zero pose
  (anchors and axes), and the policy's default pose and action scale to be symmetric under the map;
* vectors (gravity, linear velocity, positions) negate y; angular velocities (axial) negate x and z;
* rot6d (the first two columns of a rotation matrix, row-major) of ``S R S``: signs (+, -, -, +, +, -).

Each observation term says how it mirrors (``TERM_MIRRORS``, ``FEATURE_MIRRORS``); a term without one cannot be
symmetrized (``ValueError``). The groups' history and flattening are followed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from policy_arena.agent import Agent

S = np.array([1.0, -1.0, 1.0])  # the reflection y -> -y
VEC = (1.0, -1.0, 1.0)  # polar vectors
AXIAL = (-1.0, 1.0, -1.0)  # angular velocities
ROT6D = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)  # S R S, first two columns row-major
SCALAR = (1.0,)


def _partner(name: str) -> str:
    for a, b in (("left", "right"), ("Left", "Right"), ("LEFT", "RIGHT")):
        if a in name:
            return name.replace(a, b)
        if b in name:
            return name.replace(b, a)
    return name


def joint_mirror(robot, joint_names: list[str], anchor_tol: float = 5e-3, axis_tol: float = 2e-3
                 ) -> tuple[np.ndarray, np.ndarray]:
    """``(perm, sign)`` with ``mirror(v) = sign * v[perm]`` for vectors over ``joint_names``, from the model's joint
    anchors and axes at the zero pose (root at the origin, upright). ValueError when the model is not symmetric
    (``anchor_tol``: the X2's arms are 2.5 mm off at the wrists, URDF rounding along the chain)."""
    m = robot.model
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    root = d.xpos[robot.root_body_id].copy()
    jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, robot.prefix + n) for n in joint_names}
    perm, sign = np.zeros(len(joint_names), dtype=int), np.zeros(len(joint_names))
    for k, name in enumerate(joint_names):
        other = _partner(name)
        if other not in jid:
            raise ValueError(f"symmetrize: joint {name} has no mirror partner {other} among the policy joints")
        i, j = jid[name], jid[other]
        if m.jnt_type[i] != mujoco.mjtJoint.mjJNT_HINGE or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"symmetrize: {name} is not a hinge joint")
        if np.abs(S * (d.xanchor[i] - root) - (d.xanchor[j] - root)).max() > anchor_tol:
            raise ValueError(f"symmetrize: the model is not mirror-symmetric at {name} / {other} (joint anchors)")
        s = -float((S * d.xaxis[i]) @ d.xaxis[j])  # an axial vector reflects as -S a
        if abs(abs(s) - 1.0) > axis_tol:
            raise ValueError(f"symmetrize: the model is not mirror-symmetric at {name} / {other} (joint axes)")
        perm[k], sign[k] = joint_names.index(other), np.sign(s)
    return perm, sign


def _fixed(signs) -> callable:
    signs = np.asarray(signs, dtype=np.float64)
    return lambda a, **_: (np.arange(len(signs)), signs)


def _joints(a: Agent, **_) -> tuple[np.ndarray, np.ndarray]:
    return a.mirror.perm, a.mirror.sign


def _concat(parts) -> tuple[np.ndarray, np.ndarray]:
    idx, sgn, off = [], [], 0
    for p, s in parts:
        idx.append(p + off)
        sgn.append(s)
        off += len(p)
    return np.concatenate(idx), np.concatenate(sgn)


FEATURE_MIRRORS = {
    "joint_pos_rel": _joints, "joint_pos": _joints, "joint_vel": _joints,
    "root_projected_gravity": _fixed(VEC), "root_ang_vel_b": _fixed(AXIAL), "root_lin_vel_b": _fixed(VEC),
    "root_lin_vel_heading": _fixed(VEC), "root_height": _fixed(SCALAR), "root_ori_rel_rot6d": _fixed(ROT6D),
    "root_pos_rel_heading": _fixed(VEC),
}


def _motion_future(a: Agent, frames: int = 10, step: int = 1, features: list[str] | None = None, **_):
    from policy_arena.obs import MOTION_FEATURES

    features = features or MOTION_FEATURES
    missing = [f for f in features if f not in FEATURE_MIRRORS]
    if missing:
        raise ValueError(f"symmetrize: no mirror for the motion features {missing}")
    frame = _concat([FEATURE_MIRRORS[f](a) for f in features])
    return _concat([frame] * frames)


TERM_MIRRORS = {
    "joint_pos_rel": _joints, "joint_pos": _joints, "joint_vel": _joints, "joint_vel_rel": _joints,
    "last_action": _joints, "actions": _joints,
    "base_ang_vel": _fixed(AXIAL), "base_lin_vel": _fixed(VEC), "projected_gravity": _fixed(VEC),
    "root_height": _fixed(SCALAR),
    "motion_future": _motion_future,
    "motion_command": lambda a, **_: _concat([_joints(a), _joints(a)]),
    "motion_anchor_pos_b": _fixed(VEC), "motion_anchor_ori_b": _fixed(ROT6D),
}


def group_mirror(group, agent: Agent) -> tuple[np.ndarray, np.ndarray]:
    """``(idx, sign)`` with ``mirror(x) = sign * x[idx]`` for the group's flat input (history and flattening)."""
    terms = []
    for name, fn, params, _scale, _clip in group.terms:
        if name not in TERM_MIRRORS:
            raise ValueError(f"symmetrize: input {group.name}: no mirror for the observation term {name!r}")
        idx, sgn = TERM_MIRRORS[name](agent, **params)
        if agent.ref is not None:  # the reference terms need a clip to be evaluated (else: checked in ``inputs``)
            n = int(np.asarray(fn(agent, **params)).size)
            if len(idx) != n:
                raise ValueError(f"symmetrize: input {group.name}: term {name} has {n} values, its mirror {len(idx)}")
        terms.append((idx, sgn))
    H = max(group.history, 1)
    if H == 1 or group.flatten == "term_major":  # [A_1 .. A_H, B_1 .. B_H]
        return _concat([p for t in terms for p in [t] * H])
    return _concat([t for _ in range(H) for t in terms])  # time_major: [A_1, B_1, ..., A_H, B_H]


class Mirror:
    """The agent's mirror maps (joints, every input group) and the symmetrized action."""

    def __init__(self, agent: Agent):
        if agent.spec.format == "plugin":
            raise ValueError("symmetrize: plugin policies build their own observation")
        if agent.spec.format == "torchscript" and hasattr(agent.backend.module, "reset"):
            raise ValueError("symmetrize: the TorchScript policy keeps a state between calls")
        self.perm, self.sign = joint_mirror(agent.robot, agent.joint_names)
        if not np.allclose(self.apply(agent.action_offset), agent.action_offset, atol=1e-5):
            raise ValueError("symmetrize: the policy's default pose is not left-right symmetric")
        if not np.allclose(agent.action_scale[self.perm], agent.action_scale, rtol=1e-5):
            raise ValueError("symmetrize: the policy's action scale is not left-right symmetric")
        before, agent.mirror = agent.mirror, self  # the joint terms read it while the group maps are built
        try:
            self.groups = {k: group_mirror(g, agent) for k, g in agent.groups.items()}
        except Exception:
            agent.mirror = before
            raise

    def apply(self, v: np.ndarray) -> np.ndarray:
        """A joint vector (actions, joint positions relative to a symmetric pose) mirrored."""
        return self.sign * v[self.perm]

    def inputs(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out = {}
        for k, v in inputs.items():
            idx, sgn = self.groups[k]
            if v.shape[-1] != len(idx):
                raise ValueError(f"symmetrize: input {k} has {v.shape[-1]} values, its mirror {len(idx)}")
            out[k] = (v[..., idx] * sgn).astype(v.dtype)
        return out

    def act(self, backend, inputs: dict[str, np.ndarray], agent: Agent) -> np.ndarray:
        """``(pi(o) + M pi(M o)) / 2``."""
        raw = np.asarray(backend(inputs, agent)).reshape(-1)
        mirrored = np.asarray(backend(self.inputs(inputs), agent)).reshape(-1)
        return 0.5 * (raw + self.apply(mirrored))
