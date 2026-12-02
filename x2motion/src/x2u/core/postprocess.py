"""Shared clip post-processing for every retarget backend (ported from supermimic's
soma_csv_to_npz.py): resample, clamp to the training model's limits, snap the
lowest foot contact to z=0, finite-difference velocities."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Slerp

from .motion import CLIP_FPS, make_clip
from .robot import X2Robot
from .rotations import rotation_from_wxyz, wxyz_from_rotation


def resample(
    fps_in: float,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    fps_out: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear (positions, joints) and slerp (orientation) resampling over the clip span."""
    n_in = len(root_pos)
    if np.isclose(fps_in, fps_out):
        return root_pos.copy(), root_quat_wxyz.copy(), joint_pos.copy()
    t_in = np.arange(n_in) / fps_in
    duration = t_in[-1]
    n_out = int(np.floor(duration * fps_out + 1e-6)) + 1
    t_out = np.minimum(np.arange(n_out) / fps_out, duration)
    pos = np.stack([np.interp(t_out, t_in, root_pos[:, k]) for k in range(3)], -1)
    dof = np.stack([np.interp(t_out, t_in, joint_pos[:, k]) for k in range(joint_pos.shape[1])], -1)
    rot = Slerp(t_in, rotation_from_wxyz(root_quat_wxyz))(t_out)
    return pos, wxyz_from_rotation(rot), dof


def velocities(dt: float, root_pos, root_quat_wxyz, joint_pos):
    """Central-difference world-frame root twist and joint velocities (ends one-sided)."""
    lin = np.gradient(root_pos, dt, axis=0)
    dof_vel = np.gradient(joint_pos, dt, axis=0)
    rot = rotation_from_wxyz(root_quat_wxyz)
    if len(rot) >= 3:
        omega = (rot[2:] * rot[:-2].inv()).as_rotvec() / (2.0 * dt)
        ang = np.concatenate([omega[:1], omega, omega[-1:]], axis=0)
    else:
        omega = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
        ang = np.concatenate([omega, omega], axis=0)
    return lin, ang, dof_vel


@dataclass
class FinalizeReport:
    z_shift_m: float
    clamped_deg: dict[str, float] = field(default_factory=dict)  # joint -> max overshoot


def finalize_clip(
    robot: X2Robot,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    *,
    fps: float = CLIP_FPS,
    ground_snap: bool = True,
    joint_ranges: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], FinalizeReport]:
    """Turn backend output already in robot joint order at ``fps`` into a contract clip.

    Joints are clamped to ``joint_ranges`` (29, 2) rad, the retarget's operating limits;
    default the training model's ranges."""
    if joint_pos.shape[1] != robot.num_joints:
        raise ValueError(f"joint_pos has {joint_pos.shape[1]} columns, robot has {robot.num_joints}")
    root_pos = np.asarray(root_pos, np.float64).copy()
    quat = wxyz_from_rotation(rotation_from_wxyz(root_quat_wxyz))
    ranges = robot.joint_ranges if joint_ranges is None else np.asarray(joint_ranges)
    lo, hi = ranges[:, 0], ranges[:, 1]
    clamped = np.clip(joint_pos, lo, hi)
    over = np.rad2deg(np.abs(clamped - joint_pos).max(axis=0))
    report = FinalizeReport(
        z_shift_m=0.0,
        clamped_deg={
            robot.joint_names[k]: round(float(over[k]), 2) for k in np.flatnonzero(over > 0.5)
        },
    )
    if ground_snap:
        shift = float(robot.lowest_foot_z(root_pos, quat, clamped).min())
        root_pos[:, 2] -= shift
        report.z_shift_m = -shift
    lin, ang, dof_vel = velocities(1.0 / fps, root_pos, quat, clamped)
    clip = make_clip(robot.joint_names, clamped, dof_vel, root_pos, quat, lin, ang, fps=fps)
    return clip, report
