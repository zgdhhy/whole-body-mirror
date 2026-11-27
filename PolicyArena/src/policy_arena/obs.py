"""Observation terms and groups.

A policy input is an observation *group*: an ordered list of terms, each optionally clipped and scaled, with
an optional history. Semantics follow mjlab's ObservationManager:

* pipeline per term: compute -> clip -> scale -> history;
* history is ordered oldest -> newest; after a reset the first observation fills the whole history;
* ``flatten: term_major`` (mjlab default): [A_t-H+1 .. A_t, B_t-H+1 .. B_t, ...];
  ``flatten: time_major``: [A_t-H+1, B_t-H+1, ..., A_t, B_t].

Group spec (policy.yaml)::

    obs_hist:
      history: 10
      flatten: term_major
      terms:
        - joint_pos_rel
        - {name: joint_vel_rel, scale: 0.05, clip: [-100, 100]}
        - {name: motion_future, frames: 10, features: [joint_pos_rel, joint_vel]}

Terms receive the Agent (see agent.py) and keyword parameters; joint terms use the policy's joint order.
Custom terms can be added with ``register_term``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from policy_arena.core.math_utils import (
    projected_gravity,
    quat_apply_inverse,
    quat_conj,
    quat_mul,
    quat_to_mat,
    yaw_quat,
)

if TYPE_CHECKING:
    from policy_arena.agent import Agent

TERMS: dict[str, Callable[..., np.ndarray]] = {}


def register_term(name: str):
    def deco(fn):
        TERMS[name] = fn
        return fn

    return deco


# ---------------------------------------------------------------------- proprioception


@register_term("joint_pos_rel")
def joint_pos_rel(a: Agent) -> np.ndarray:
    return a.data.qpos[a.qadr] - a.default_joint_pos


@register_term("joint_pos")
def joint_pos(a: Agent) -> np.ndarray:
    return a.data.qpos[a.qadr].copy()


@register_term("joint_vel")
def joint_vel(a: Agent) -> np.ndarray:
    return a.data.qvel[a.dadr].copy()


TERMS["joint_vel_rel"] = joint_vel  # default joint velocity is zero


@register_term("base_ang_vel")
def base_ang_vel(a: Agent) -> np.ndarray:
    return a.robot.root_ang_vel_b(a.data)


@register_term("base_lin_vel")
def base_lin_vel(a: Agent) -> np.ndarray:
    return quat_apply_inverse(a.robot.root_quat(a.data), a.robot.root_lin_vel_w(a.data))


@register_term("projected_gravity")
def projected_gravity_term(a: Agent) -> np.ndarray:
    return projected_gravity(a.robot.root_quat(a.data))


@register_term("root_height")
def root_height(a: Agent) -> np.ndarray:
    return a.robot.root_pos(a.data)[2:3]


@register_term("last_action")
def last_action(a: Agent) -> np.ndarray:
    return a.last_action.copy()


TERMS["actions"] = last_action

# ---------------------------------------------------------------------- reference motion

FEATURES: dict[str, Callable[[Agent, np.ndarray], np.ndarray]] = {
    # (agent, frame indices (k,)) -> (k, d)
    "joint_pos_rel": lambda a, f: a.ref.joint_pos[f][:, a.pidx] - a.default_joint_pos,
    "joint_pos": lambda a, f: a.ref.joint_pos[f][:, a.pidx],
    "joint_vel": lambda a, f: a.ref.joint_vel[f][:, a.pidx],
    "root_projected_gravity": lambda a, f: projected_gravity(a.ref.root_quat[f]),
    "root_ang_vel_b": lambda a, f: quat_apply_inverse(a.ref.root_quat[f], a.ref.root_ang_vel_w[f]),
    "root_lin_vel_b": lambda a, f: quat_apply_inverse(a.ref.root_quat[f], a.ref.root_lin_vel_w[f]),
    "root_lin_vel_heading": lambda a, f: quat_apply_inverse(yaw_quat(a.ref.root_quat[f]), a.ref.root_lin_vel_w[f]),
    "root_height": lambda a, f: a.ref.root_pos[f][:, 2:3],
    # Reference root orientation relative to the robot's current root, rot6d (first two matrix columns, row-major).
    "root_ori_rel_rot6d": lambda a, f: quat_to_mat(
        quat_mul(quat_conj(a.robot.root_quat(a.data))[None, :], a.ref.root_quat[f])
    )[..., :2].reshape(len(f), 6),
    # Reference root position / heading relative to the robot's current root (heading frame).
    "root_pos_rel_heading": lambda a, f: quat_apply_inverse(
        yaw_quat(np.broadcast_to(a.robot.root_quat(a.data), (len(f), 4))), a.ref.root_pos[f] - a.robot.root_pos(a.data)
    ),
}


MOTION_FEATURES = ["joint_pos_rel", "joint_vel", "root_projected_gravity", "root_ang_vel_b", "root_lin_vel_heading",
                   "root_height"]  # motion_future's default features


@register_term("motion_future")
def motion_future(a: Agent, frames: int = 10, step: int = 1, features: list[str] | None = None) -> np.ndarray:
    """Reference features at frames t, t+step, ... (clamped at the clip end), frame-major."""
    features = features or MOTION_FEATURES
    idx = a.ref.window(a.frame, frames, step)
    return np.concatenate([FEATURES[n](a, idx) for n in features], axis=1).reshape(-1)


@register_term("motion_command")
def motion_command(a: Agent) -> np.ndarray:
    """BeyondMimic's command: reference joint positions and velocities of the current frame."""
    f = a.frame
    return np.concatenate([a.ref.joint_pos[f][a.pidx], a.ref.joint_vel[f][a.pidx]])


def _anchor_rel(a: Agent) -> tuple[np.ndarray, np.ndarray]:
    rob_p = a.data.xpos[a.robot.anchor_body_id]
    rob_q = a.data.xquat[a.robot.anchor_body_id]
    ref_p = a.ref.anchor_pos_w[a.frame]
    ref_q = a.ref.anchor_quat_w[a.frame]
    pos = quat_apply_inverse(rob_q, ref_p - rob_p)
    ori = quat_mul(quat_conj(rob_q), ref_q)
    return pos, ori


@register_term("motion_anchor_pos_b")
def motion_anchor_pos_b(a: Agent) -> np.ndarray:
    return _anchor_rel(a)[0]


@register_term("motion_anchor_ori_b")
def motion_anchor_ori_b(a: Agent) -> np.ndarray:
    """First two columns of the relative rotation matrix, row-major (6)."""
    return quat_to_mat(_anchor_rel(a)[1])[:, :2].reshape(-1)


# ---------------------------------------------------------------------- groups


def _parse_term(t) -> tuple[str, dict, np.ndarray | None, tuple | None]:
    if isinstance(t, str):
        return t, {}, None, None
    t = dict(t)
    name = t.pop("name")
    scale = t.pop("scale", None)
    clip = t.pop("clip", None)
    return name, t, (None if scale is None else np.asarray(scale, dtype=np.float64)), (None if clip is None else tuple(clip))


class ObsGroup:
    def __init__(self, name: str, spec: dict | list):
        if isinstance(spec, list):
            spec = {"terms": spec}
        self.name = name
        self.history = int(spec.get("history", 0))
        self.flatten = spec.get("flatten", "term_major")
        if self.flatten not in ("term_major", "time_major"):
            raise ValueError(f"input {name}: flatten must be term_major or time_major")
        self.terms = []
        for t in spec["terms"]:
            tname, params, scale, clip = _parse_term(t)
            if tname not in TERMS:
                raise ValueError(f"input {name}: unknown observation term {tname!r} (known: {sorted(TERMS)})")
            self.terms.append((tname, TERMS[tname], params, scale, clip))
        self._buf: list[deque] = [deque(maxlen=max(self.history, 1)) for _ in self.terms]

    def reset(self) -> None:
        for b in self._buf:
            b.clear()

    def term_values(self, agent: Agent) -> list[np.ndarray]:
        out = []
        for _, fn, params, scale, clip in self.terms:
            v = np.asarray(fn(agent, **params), dtype=np.float64).reshape(-1)
            if clip is not None:
                v = np.clip(v, clip[0], clip[1])
            if scale is not None:
                v = v * scale
            out.append(v)
        return out

    def compute(self, agent: Agent) -> np.ndarray:
        """Compute the current values, push them into the history and return the flat (1, D) float32 input."""
        vals = self.term_values(agent)
        if self.history <= 0:
            return np.concatenate(vals)[None].astype(np.float32)
        for b, v in zip(self._buf, vals):
            if not b:
                b.extend([v] * self.history)
            else:
                b.append(v)
        if self.flatten == "term_major":
            flat = np.concatenate([np.concatenate(list(b)) for b in self._buf])
        else:
            flat = np.concatenate([np.concatenate([b[h] for b in self._buf]) for h in range(self.history)])
        return flat[None].astype(np.float32)

    def describe(self, agent: Agent) -> list[tuple[str, int]]:
        return [(t[0], int(np.asarray(t[1](agent, **t[2])).size) * max(self.history, 1)) for t in self.terms]
