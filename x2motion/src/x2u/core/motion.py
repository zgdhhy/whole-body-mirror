"""Clip npz format (docs/contracts/clip_npz.md), compatible with mjlab's MotionLoader."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

CLIP_FPS = 50.0
FRAME_FIELDS = (
    "joint_pos",
    "joint_vel",
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
)
CLIP_KEYS = ("fps", "joint_names", *FRAME_FIELDS)


class ClipError(ValueError):
    pass


def validate_clip(clip: Mapping[str, np.ndarray], joint_names: Sequence[str]) -> int:
    """Raise ClipError listing every contract violation; return the frame count."""
    problems: list[str] = []
    missing = [k for k in CLIP_KEYS if k not in clip]
    if missing:
        raise ClipError(f"missing keys: {missing}")
    n = len(joint_names)
    widths = {"joint_pos": n, "joint_vel": n, "root_pos_w": 3, "root_quat_w": 4,
              "root_lin_vel_w": 3, "root_ang_vel_w": 3}

    names = [str(x) for x in np.asarray(clip["joint_names"]).tolist()]
    if names != list(joint_names):
        problems.append(f"joint_names differ from the robot's: {names} vs {list(joint_names)}")
    fps = np.asarray(clip["fps"])
    if fps.shape != (1,) or not np.isclose(float(fps[0]), CLIP_FPS):
        problems.append(f"fps must be [{CLIP_FPS}], got {fps!r}")

    length = np.asarray(clip["joint_pos"]).shape[0]
    if length < 2:
        problems.append(f"need at least 2 frames, got {length}")
    for key, width in widths.items():
        arr = np.asarray(clip[key])
        if arr.dtype != np.float32:
            problems.append(f"{key}: dtype {arr.dtype}, expected float32")
        if arr.shape != (length, width):
            problems.append(f"{key}: shape {arr.shape}, expected ({length}, {width})")
        elif not np.isfinite(arr).all():
            problems.append(f"{key}: non-finite values")

    quat = np.asarray(clip["root_quat_w"], dtype=np.float64)
    if quat.shape == (length, 4) and np.isfinite(quat).all():
        norm_err = np.abs(np.linalg.norm(quat, axis=1) - 1.0).max(initial=0.0)
        if norm_err > 1e-3:
            problems.append(f"root_quat_w not unit (max |norm-1| = {norm_err:.2e})")
        if (quat[:, 0] < -1e-6).any():
            problems.append("root_quat_w must be wxyz with w >= 0")
    if problems:
        raise ClipError("; ".join(problems))
    return length


def make_clip(
    joint_names: Sequence[str],
    joint_pos, joint_vel, root_pos_w, root_quat_w, root_lin_vel_w, root_ang_vel_w,
    fps: float = CLIP_FPS,
) -> dict[str, np.ndarray]:
    f32 = np.float32
    return {
        "fps": np.array([fps], dtype=f32),
        "joint_names": np.array(list(joint_names)),
        "joint_pos": np.asarray(joint_pos, f32),
        "joint_vel": np.asarray(joint_vel, f32),
        "root_pos_w": np.asarray(root_pos_w, f32),
        "root_quat_w": np.asarray(root_quat_w, f32),
        "root_lin_vel_w": np.asarray(root_lin_vel_w, f32),
        "root_ang_vel_w": np.asarray(root_ang_vel_w, f32),
    }


def save_clip(path: Path, clip: Mapping[str, np.ndarray], joint_names: Sequence[str]) -> Path:
    validate_clip(clip, joint_names)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **clip)
    tmp.replace(path)
    return path


def load_clip(path: Path, joint_names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        clip = {k: data[k] for k in data.files}
    if joint_names is not None:
        validate_clip(clip, joint_names)
    return clip
