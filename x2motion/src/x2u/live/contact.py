"""M2: per-foot contact from the image (plan doc, M2).

A monocular pose is weakest in depth: a foot that stays put on the floor wanders by centimetres, and in a deep squat
or a lean it rises off the floor in 3D. Its position in the image is far more stable. Each foot's image point (the
ankle-foot midpoint of PEAR's joints, projected) is tracked in metres (pixels scaled by the person's height over the
person box), low-passed, and a foot whose image speed stays low is *planted*; it is released when its image speed
rises (a step, a lift: both move the foot in the image). A held raised foot is planted here too: whether a planted
foot is on the floor is for the consumer to decide (the arena's foot lock also asks the reference foot to be low).

Output per accepted camera frame: (left, right) as 1.0 planted / 0.0 moving.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .camera_calib import Pinhole

ANKLES, FEET = (7, 8), (10, 11)  # SMPL joints, left then right


class ImageFootContact:
    def __init__(self, camera, *, person_height: float = 1.65, pos_tau_s: float = 0.05,
                 speed_tau_s: float = 0.1, plant_mps: float = 0.25, move_mps: float = 0.5, plant_s: float = 0.1,
                 scale_window: int = 90):
        # ``camera``: the perception's camera model (camera_calib), or an assumed horizontal field of view (deg).
        self.camera = None if isinstance(camera, (int, float, Pinhole)) else camera
        self.hfov_deg = None if self.camera is not None else float(getattr(camera, "hfov_deg", camera))
        self.person_height = person_height
        self.pos_tau_s, self.speed_tau_s = pos_tau_s, speed_tau_s
        self.plant_mps, self.move_mps, self.plant_s = plant_mps, move_mps, plant_s
        self.heights: deque[float] = deque(maxlen=scale_window)  # person box heights (px): the scale's median
        self.reset()

    def reset(self) -> None:
        self.pos: np.ndarray | None = None  # filtered image points (m), (2 feet, 2)
        self.speed = np.zeros(2)
        self.slow_s = np.zeros(2)  # how long each foot has been slow
        self.planted = np.zeros(2)

    def update(self, joints_cam: np.ndarray, root_cam, bbox, image_wh, dt: float) -> np.ndarray:
        """The planted flags after one camera frame (``joints_cam`` relative to the pelvis ``root_cam``)."""
        if root_cam is None or bbox is None:
            return self.planted.copy()
        p = np.asarray(joints_cam, float) + np.asarray(root_cam, float)
        if self.camera is not None:
            uv = self.camera.project(p, image_wh)
        else:
            w, h = image_wh
            f = (w / 2) / math.tan(math.radians(self.hfov_deg) / 2)
            uv = np.stack([f * p[:, 0] / p[:, 2] + w / 2, f * p[:, 1] / p[:, 2] + h / 2], -1)
        self.heights.append(float(bbox[3] - bbox[1]))
        m_per_px = self.person_height / max(float(np.median(self.heights)), 1.0)
        foot = (uv[list(ANKLES)] + uv[list(FEET)]) / 2 * m_per_px
        if self.pos is None:
            self.pos = foot
            return self.planted.copy()
        prev = self.pos
        self.pos = prev + (1 - math.exp(-dt / self.pos_tau_s)) * (foot - prev)
        v = np.linalg.norm(self.pos - prev, axis=1) / dt
        self.speed += (1 - math.exp(-dt / self.speed_tau_s)) * (v - self.speed)
        self.slow_s = np.where(self.speed < self.plant_mps, self.slow_s + dt, 0.0)
        self.planted = np.where(self.speed > self.move_mps, 0.0,
                                np.where(self.slow_s >= self.plant_s, 1.0, self.planted))
        return self.planted.copy()
