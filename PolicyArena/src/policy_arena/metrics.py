"""Tracking metrics: BeyondMimic / SuperMimic reward terms, errors and fall detection, per control step.

The reward terms (weight, std) are those of SuperMimic Table A.2; rewards are scaled by the control period as in
mjlab, so a perfect step earns dt * sum(positive weights). The *normalized return* divides the episode return by
that maximum times max(steps, clip frames), i.e. the Appendix-F benchmark number (a fall that ends the clip early
keeps the missing steps at zero). The arena evaluates the rewards after the physics step against the reference
frame the action was chosen for (as mjlab does); small deviations from the training numbers come from mjlab's
one-substep-stale kinematics in its reward terms.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from policy_arena.core.math_utils import (
    projected_gravity,
    quat_apply,
    quat_conj,
    quat_error_magnitude,
    quat_mul,
    yaw_quat,
)
from policy_arena.core.reference import body_link_velocities

if TYPE_CHECKING:
    from policy_arena.agent import Agent

REWARD_TERMS = {  # name: (weight, std)
    "anchor_pos": (0.5, 0.3),
    "anchor_ori": (0.5, 0.4),
    "body_pos": (1.0, 0.3),
    "body_ori": (1.0, 0.4),
    "body_lin_vel": (1.0, 1.0),
    "body_ang_vel": (1.0, 3.14),
}
PENALTIES = {"action_rate": -0.1, "joint_limit": -2.0}
POSITIVE_WEIGHT = sum(w for w, _ in REWARD_TERMS.values())


@dataclass
class FallCfg:
    height: float = 0.25  # |root z - ref root z|
    tilt: float = 0.8  # |projected gravity z - ref projected gravity z|


@dataclass
class TrackingMetrics:
    dt: float
    clip_frames: int
    history_s: float = 6.0
    steps: int = 0
    ret: float = 0.0
    fell_at: float | None = None
    last_terms: dict = field(default_factory=dict)
    last_errors: dict = field(default_factory=dict)
    sums: dict = field(default_factory=dict)
    hist: dict = field(default_factory=dict)
    last_frame: int | None = None
    body_errors: np.ndarray | None = None
    penalties: dict = field(default_factory=dict)
    stability: dict = field(default_factory=dict)

    def __post_init__(self):
        n = max(int(self.history_s / self.dt), 2)
        self.hist = {k: deque(maxlen=n) for k in (
            "time", "reward", *REWARD_TERMS, "body_error", "joint_error", "height_error", "tilt_error", "action_delta",
        )}

    @property
    def normalized_return(self) -> float:
        return self.ret / (self.dt * POSITIVE_WEIGHT * max(self.steps, self.clip_frames, 1))

    @property
    def mean_reward(self) -> float:
        """Average per-step reward so far, as a fraction of the maximum (1 = perfect)."""
        return self.ret / (self.dt * POSITIVE_WEIGHT * max(self.steps, 1))

    def mean(self, key: str) -> float:
        return self.sums.get(key, 0.0) / max(self.steps, 1)

    def update(self, a: Agent, f: int, action: np.ndarray | None, prev_action: np.ndarray | None, fall: FallCfg) -> bool:
        """Score the current robot state against reference frame f. Returns True if this step is a fall."""
        r, d, ref = a.robot, a.data, a.ref
        ids = r.tracked_body_ids
        rob_pos, rob_quat = d.xpos[ids], d.xquat[ids]
        rob_lin, rob_ang = body_link_velocities(r.model, d, ids)
        rob_anchor_p, rob_anchor_q = d.xpos[r.anchor_body_id], d.xquat[r.anchor_body_id]
        ref_anchor_p, ref_anchor_q = ref.anchor_pos_w[f], ref.anchor_quat_w[f]

        # Reference bodies re-anchored at the robot anchor (xy, yaw), as BeyondMimic's relative body terms.
        delta_p = rob_anchor_p.copy()
        delta_p[2] = ref_anchor_p[2]
        delta_q = yaw_quat(quat_mul(rob_anchor_q, quat_conj(ref_anchor_q)))
        rel_pos = delta_p + quat_apply(np.broadcast_to(delta_q, (len(ids), 4)), ref.body_pos_w[f] - ref_anchor_p)
        rel_quat = quat_mul(np.broadcast_to(delta_q, (len(ids), 4)), ref.body_quat_w[f])

        e = {
            "anchor_pos": float(np.sum((ref_anchor_p - rob_anchor_p) ** 2)),
            "anchor_ori": float(quat_error_magnitude(ref_anchor_q, rob_anchor_q) ** 2),
            "body_pos": float(np.mean(np.sum((rel_pos - rob_pos) ** 2, -1))),
            "body_ori": float(np.mean(quat_error_magnitude(rel_quat, rob_quat) ** 2)),
            "body_lin_vel": float(np.mean(np.sum((ref.body_lin_vel_w[f] - rob_lin) ** 2, -1))),
            "body_ang_vel": float(np.mean(np.sum((ref.body_ang_vel_w[f] - rob_ang) ** 2, -1))),
        }
        terms = {k: float(np.exp(-e[k] / std**2)) for k, (_, std) in REWARD_TERMS.items()}
        reward = sum(REWARD_TERMS[k][0] * terms[k] for k in terms)
        action_delta = 0.0
        if action is not None and prev_action is not None:
            action_delta = float(np.sum((action - prev_action) ** 2))
            reward += PENALTIES["action_rate"] * action_delta
        q = d.qpos[r.qadr]
        lo, hi = r.soft_joint_range[:, 0], r.soft_joint_range[:, 1]
        joint_violation = float(np.sum(np.clip(lo - q, 0, None) + np.clip(q - hi, 0, None)))
        reward += PENALTIES["joint_limit"] * joint_violation
        self.penalties = {"action_rate": PENALTIES["action_rate"] * action_delta / POSITIVE_WEIGHT,
                          "joint_limit": PENALTIES["joint_limit"] * joint_violation / POSITIVE_WEIGHT}
        reward *= self.dt

        self.steps += 1
        self.ret += reward
        root_err = float(np.linalg.norm(ref.root_pos[f] - r.root_pos(d)))
        errors = {
            "anchor_pos_err": float(np.sqrt(e["anchor_pos"])),
            "anchor_ori_err": float(np.sqrt(e["anchor_ori"])),
            "body_pos_err": float(np.mean(np.linalg.norm(rel_pos - rob_pos, axis=-1))),
            "body_pos_err_global": float(np.mean(np.linalg.norm(ref.body_pos_w[f] - rob_pos, axis=-1))),
            "joint_pos_err": float(np.mean(np.abs(ref.joint_pos[f] - q))),
            "root_pos_err": root_err,
        }
        for k, v in errors.items():
            self.sums[k] = self.sums.get(k, 0.0) + v
        self.last_terms, self.last_errors = terms, errors
        self.last_frame = f
        self.body_errors = np.linalg.norm(rel_pos - rob_pos, axis=-1)
        self.hist["reward"].append(reward / (self.dt * POSITIVE_WEIGHT))
        for k, v in terms.items():
            self.hist[k].append(v)

        # Fall: root height / tilt deviation from the reference (SuperMimic's termination).
        dz = abs(ref.root_pos[f][2] - r.root_pos(d)[2])
        dg = abs(projected_gravity(ref.root_quat[f])[2] - projected_gravity(r.root_quat(d))[2])
        self.stability = {"height_error": float(dz), "height_threshold": float(fall.height),
                          "tilt_error": float(dg), "tilt_threshold": float(fall.tilt)}
        for key, value in {"time": self.steps * self.dt, "body_error": errors["body_pos_err"],
                           "joint_error": errors["joint_pos_err"], "height_error": dz, "tilt_error": dg,
                           "action_delta": float(np.sqrt(action_delta / max(len(q), 1)))}.items():
            self.hist[key].append(float(value))
        fell = dz > fall.height or dg > fall.tilt
        if fell and self.fell_at is None:
            self.fell_at = self.steps * self.dt
        return fell

    def summary(self) -> dict:
        return {
            "steps": self.steps,
            "normalized_return": self.normalized_return,
            "mean_reward": self.mean_reward,
            "fell_at": self.fell_at,
            **{f"mean_{k}": self.mean(k) for k in self.sums},
        }
