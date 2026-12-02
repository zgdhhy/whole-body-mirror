"""M6: the play zone (plan doc, M6), the night's simplified version.

The robot follows only while the person stands in a size_m x size_m square with at least one foot on the floor.
Without a mat calibration the square is centred where the person's feet stood over their first ``calib_s`` with both
feet planted (M2's contact, when estimated) after the session start (or a re-zero), in the camera's ground plane: lateral x and depth z of the feet's midpoint (PEAR's
camera-frame joints plus its root, low-passed over ``pos_tau_s``: monocular depth spikes by 20-30 cm). The person is
*out* once the midpoint stays outside the square for ``exit_s``, or both feet stay unplanted in the image (M2's
contact, when estimated) for ``airborne_s``; *in* again once it stays ``margin_m`` inside the square for
``enter_s``. The pipeline marks its frames invalid while the person is out; the
arena then blends the robot back to its stand and re-enters when the frames are valid again.

Leaving the camera's view needs nothing here: perception finds no one, the frames go stale and invalid.
"""

from __future__ import annotations

import math

import numpy as np

ANKLES, FEET = (7, 8), (10, 11)  # SMPL joints, left then right


class ZoneGuard:
    def __init__(self, *, size_m: float = 1.0, calib_s: float = 2.0, exit_s: float = 0.5, enter_s: float = 1.0,
                 airborne_s: float = 1.5, margin_m: float = 0.1, pos_tau_s: float = 0.2):
        self.size_m, self.calib_s, self.margin_m = size_m, calib_s, margin_m
        self.exit_s, self.enter_s, self.airborne_s = exit_s, enter_s, airborne_s
        self.pos_tau_s = pos_tau_s
        self.reset()

    def reset(self) -> None:
        self.centre: np.ndarray | None = None  # (x, z) in the camera frame
        self.calib: list[np.ndarray] = []
        self.calib_t = 0.0
        self.mid: np.ndarray | None = None  # the low-passed midpoint
        self.inside = True
        self.offset = np.zeros(2)  # the feet's midpoint from the centre, last update
        self.out_t = self.in_t = self.air_t = 0.0

    def update(self, joints_cam, root_cam, contact, dt: float) -> bool:
        """Whether the person is in the zone after one camera frame (``joints_cam`` relative to ``root_cam``)."""
        if root_cam is None:
            return self.inside
        p = np.asarray(joints_cam, float)[list(ANKLES + FEET)] + np.asarray(root_cam, float)
        raw = p.mean(axis=0)[[0, 2]]
        self.mid = raw if self.mid is None else self.mid + (1 - math.exp(-dt / self.pos_tau_s)) * (raw - self.mid)
        mid = self.mid
        if self.centre is None:
            if contact is None or float(np.min(contact)) > 0.5:  # standing, not walking in
                self.calib.append(mid)
                self.calib_t += dt
            if self.calib_t >= self.calib_s:
                self.centre = np.median(self.calib, axis=0)
            return self.inside
        self.offset = mid - self.centre
        far = float(np.abs(self.offset).max())
        half = self.size_m / 2
        air = contact is not None and float(np.max(contact)) < 0.5
        self.air_t = self.air_t + dt if air else 0.0
        if self.inside:
            self.out_t = self.out_t + dt if far > half or self.air_t > self.airborne_s else 0.0
            if self.out_t >= self.exit_s:
                self.inside, self.in_t = False, 0.0
        else:
            self.in_t = self.in_t + dt if far < half - self.margin_m and not air else 0.0
            if self.in_t >= self.enter_s:
                self.inside, self.out_t = True, 0.0
        return self.inside
