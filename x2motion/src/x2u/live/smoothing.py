"""Speed-adaptive low-pass on canonical keypoint frames (positions and orientations).

Same scheme as the MediaPipe landmark filter ported from AgibotX2-Retargeter: a low cutoff at
rest suppresses jitter, the cutoff rises with speed so intentional motion keeps its timing.
PEAR regresses every frame independently and has no temporal filter of its own, so its
targets jitter ~2x MediaPipe's; this stage brings it in line.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def _alpha(cutoff_hz, dt):
    return -np.expm1(-2 * np.pi * cutoff_hz * dt)


class KeypointSmoother:
    # Tuned on a 15 s PEAR dance video: joint jitter 3.09 -> 1.37 deg (MediaPipe path: 1.38),
    # ~17 ms lag against a zero-phase reference.
    ARMS = ("shoulder", "elbow", "wrist", "hand")  # keypoints ``arm_min_cutoff`` applies to

    def __init__(self, min_cutoff=1.0, max_cutoff=9.0, beta_pos=1.0, beta_rot=0.3,
                 speed_cutoff=2.0, arm_min_cutoff=None):
        self.min_cutoff, self.max_cutoff = min_cutoff, max_cutoff
        # A higher cutoff at rest for the arms only: small quick gestures pass; the legs (the stance, the foot lock)
        # keep the full filtering (lighter there, a standing robot steps 3x more on real recordings).
        self.arm_min_cutoff = arm_min_cutoff
        self._cutoffs = None
        self.beta_pos, self.beta_rot = beta_pos, beta_rot  # Hz per m/s, Hz per rad/s
        self.speed_cutoff = speed_cutoff
        self.reset()

    def reset(self):
        self.pos = self.raw_pos = self.vel = None
        self.rot = self.raw_rot = None
        self.ang_speed = None

    def __call__(self, frame: dict, dt: float) -> dict:
        names = list(frame)
        p = np.array([frame[k][0] for k in names], float)
        r = Rotation.from_quat(np.array([frame[k][1] for k in names], float), scalar_first=True)
        if self.pos is None or dt <= 0:
            self.pos, self.raw_pos, self.vel = p.copy(), p.copy(), np.zeros_like(p)
            self.rot, self.raw_rot = r, r
            self.ang_speed = np.zeros(len(names))
            return frame
        if self._cutoffs is None or len(self._cutoffs) != len(names):
            arm = self.arm_min_cutoff if self.arm_min_cutoff is not None else self.min_cutoff
            self._cutoffs = np.array([arm if any(k in n for k in self.ARMS) else self.min_cutoff for n in names])
        a_speed = _alpha(self.speed_cutoff, dt)
        self.vel += a_speed * ((p - self.raw_pos) / dt - self.vel)
        cutoff = np.minimum(self.max_cutoff, self._cutoffs + self.beta_pos * np.linalg.norm(self.vel, axis=1))
        self.pos += _alpha(cutoff, dt)[:, None] * (p - self.pos)
        self.raw_pos = p

        w = (r * self.raw_rot.inv()).magnitude() / dt
        self.ang_speed += a_speed * (w - self.ang_speed)
        alpha = _alpha(np.minimum(self.max_cutoff, self._cutoffs + self.beta_rot * self.ang_speed), dt)
        self.rot = Rotation.concatenate([
            Slerp([0.0, 1.0], Rotation.concatenate([self.rot[i], r[i]]))([alpha[i]])
            for i in range(len(names))
        ])
        self.raw_rot = r
        q = self.rot.as_quat(scalar_first=True)
        return {k: (self.pos[i].copy(), q[i]) for i, k in enumerate(names)}
