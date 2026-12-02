"""M1: floor height from the image (plan doc, M1 / M3 "root height").

Without it the live retargeting sets the pelvis height every frame so that the lowest ankle sits on
the floor (``X2Retargeter._rebuild``): the reference can never leave the ground, a jump is drawn as a
crouch on the spot. Here the floor is the image line the feet stand on: M2's contact module tracks
each foot's image point in metres (pixels scaled by the person's height over the person box); while a
foot is planted, its image height is the floor line (low-passed, so it follows the person moving
slowly in depth). The reference may leave the ground only when

* both feet are moving in the image (M2: neither planted), and
* the lower foot is above the floor line by more than ``hover_m``;

then the pelvis rises by that lift (minus ``hover_m``, so it starts continuously; scaled to the
robot like the rest of the root; at most ``max_rise_m``), and drops back as soon as a foot is
planted again. Otherwise the ankle rule is kept: a foot that stands is never lifted.

The first version took the perceived 3D pelvis height (camera-frame root, turned by gravity) against
the calibrated one; on a real recording the leg geometry and the monocular root disagreed by up to
40 cm in fast moves with both feet moving, a false 40 cm "jump". The image foot line is the direct
measurement of the feet leaving the ground.
"""

from __future__ import annotations

import math

import numpy as np


class FloorHeight:
    def __init__(self, scale: float, *, calib_frames: int = 15, base_tau_s: float = 0.3, hover_m: float = 0.05,
                 max_rise_m: float = 0.4, rise_tau_s: float = 0.05):
        self.scale = float(scale)
        self.calib_frames, self.base_tau_s, self.hover_m = calib_frames, base_tau_s, hover_m
        self.max_rise_m, self.rise_tau_s = max_rise_m, rise_tau_s
        self.reset()

    def reset(self) -> None:
        self.base: float | None = None  # the floor line: image height (m, down) of the planted feet
        self.planted_frames = 0
        self.lift = 0.0  # the lower foot above the floor line (m, person), this frame
        self.airborne = False
        self.rise = 0.0  # low-passed pelvis lift above the rule (m, robot)
        self.last_rule: float | None = None
        self.last_height: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.planted_frames >= self.calib_frames

    def observe(self, feet_img, contact, dt: float) -> None:
        """Before the IK: the feet's image points (2 feet x (u, v), metres, v down) and M2's planted flags."""
        if feet_img is None or contact is None:
            self.airborne = False
            return
        v = np.asarray(feet_img, float)[:, 1]
        planted = np.asarray(contact, float) > 0.5
        if planted.any():
            line = float(v[planted].max())
            self.base = line if self.base is None else self.base + (1 - math.exp(-dt / self.base_tau_s)) * (line - self.base)
            self.planted_frames += 1
        self.lift = 0.0 if self.base is None else self.base - float(v.max())  # the lower foot (largest v)
        self.airborne = self.calibrated and not planted.any() and self.lift > self.hover_m

    def pelvis_height(self, rule: float, dt: float = 1 / 30) -> float:
        """Inside the IK's target rebuild: the pelvis height to use given the ankle rule's."""
        self.last_rule = rule
        target = min(self.scale * (self.lift - self.hover_m), self.max_rise_m) if self.airborne else 0.0
        a = 1 - math.exp(-dt / self.rise_tau_s)
        self.rise = target if target < self.rise else self.rise + a * (target - self.rise)  # drops at once on landing
        self.last_height = rule + self.rise
        return self.last_height

    def status(self) -> dict:
        return {"state": "done" if self.calibrated else "calibrating", "progress": min(self.planted_frames, self.calib_frames),
                "frames": self.calib_frames, "rise_cm": round(self.rise * 100, 1)}
