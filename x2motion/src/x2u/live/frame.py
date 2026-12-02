"""Reference frame (docs/contracts/reference_frame.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ReferenceFrame:
    stamp_ns: int
    seq: int
    valid: bool
    joint_names: tuple[str, ...]
    joint_pos: np.ndarray  # (29,)
    joint_vel: np.ndarray  # (29,)
    root_pos_w: np.ndarray  # (3,)
    root_quat_w: np.ndarray  # (4,) wxyz
    root_lin_vel_w: np.ndarray  # (3,)
    root_ang_vel_w: np.ndarray  # (3,)
    contact: np.ndarray | None = None  # (2,) left/right foot planted in the image (M2), when estimated
    heading_epoch: int = 0  # rezero_heading calls before the pose's image (changes with the heading)
