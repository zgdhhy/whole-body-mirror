"""Shared camera geometry for live perception."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

# Camera (x right, y down, z away) -> Z-up body frame (x toward the camera, y camera-right, z up).
CAMERA_TO_Z_UP = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]], dtype=float)


def camera_to_world(pitch_down_deg: float, roll_deg: float = 0.0) -> Rotation:
    """Camera-frame vectors -> gravity-aligned Z-up. A camera tilted down by theta sees the
    world up as (sin theta, 0, cos theta) after CAMERA_TO_Z_UP; R_y(-theta) undoes it.
    ``roll_deg``: the camera turned about its optical axis after the pitch, + = its right side down
    (the picture's content turns counter-clockwise); R_x(-phi) undoes it."""
    level = Rotation.from_matrix(CAMERA_TO_Z_UP)
    return Rotation.from_euler("y", -np.deg2rad(pitch_down_deg)) * Rotation.from_euler("x", -np.deg2rad(roll_deg)) * level


class Heading:
    """Heading reference of the reference frames.

    ``start`` (default, contract): zero the person's heading at the first accepted frame (and on
    rezero); afterwards only heading changes are expressed.
    ``camera``: a person facing the camera faces the robot's +x. Better for recorded videos,
    which often start with the person turned away.
    """

    def __init__(self, mode: str = "start"):
        if mode not in ("start", "camera"):
            raise ValueError(f"heading mode {mode!r}: start | camera")
        self.mode = mode
        self.offset: Rotation | None = Rotation.identity() if mode == "camera" else None

    def rezero(self) -> None:
        self.offset = Rotation.identity() if self.mode == "camera" else None

    def apply(self, frame: dict, pelvis_link_rot: Rotation) -> dict:
        if self.offset is None:
            forward = pelvis_link_rot.apply([1.0, 0.0, 0.0])
            self.offset = Rotation.from_euler("z", -np.arctan2(forward[1], forward[0]))
        h = self.offset
        return {k: (h.apply(p), (h * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True))
                for k, (p, q) in frame.items()}
