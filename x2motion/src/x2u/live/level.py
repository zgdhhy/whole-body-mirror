"""M1: gravity levelling of the perceived body (plan doc, M1).

A monocular pose is expressed in the camera frame: a camera pitched down (or PEAR's own lean)
shows a straight person leaning, ~12 deg forward on the first test video. The retargeted robot
then has its centre of mass ~17 cm ahead of its ankles and the tracking policy walks forward to
keep its balance. The camera pitch is not known reliably, so the tilt is calibrated on the
result instead: while the person stands at the session start (both feet down), the perceived
frame is turned about horizontal axes until the retargeted robot's centre of mass sits over its
feet where it does in the robot's stand (a few cm ahead of the ankles, centred sideways).

The correction is a rotation of the perception output (before the heading zero), so a heading
re-zero keeps it; ``reset`` (rezero) calibrates again from the current value.

Only frames where the person stands still count (``StillDetector``: the body keypoints barely move
relative to the pelvis and, with M2's image contact, both feet are planted): a person who starts
the session moving (a dance already under way, arms swinging) leans and shifts their weight, and
calibrating on that would lock a wrong tilt until the next re-zero.

Tracking (``track_tau_s``): after the calibration the same correction keeps running on still frames, slowly (time
constant ``track_tau_s`` of still time). The monocular lean is not one camera constant: on a real recording the
reference COM of later still stances sat 2.6-7.9 cm ahead of where the start calibration had put it (the lean depends
on the person's pose and place in the image). Moving frames never update it (a moving person's COM leaves the feet).

``max_deg`` bounds the whole correction. With a measured camera tilt (``--camera-pitch-deg`` / ``--camera-roll-deg``)
the levelling only has the model's and the retargeting's residual left, and a small bound (~8 deg) keeps a person who
stands crooked at the start from being "levelled" by much.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from x2u.core.robot import X2Robot

Z = np.array([0.0, 0.0, 1.0])


class StillDetector:
    """Whether the person stands still: every keypoint (relative to the pelvis, low-passed over
    ``pos_tau_s``) moves slower than ``still_mps`` for ``still_s``, and both feet are planted in
    the image when M2's contact is given. Measured on a real 640x512 PEAR recording: standing
    still the fastest keypoint moves 0.03 / 0.11 / 0.40 m/s (10 / 50 / 90 %), arms moving or
    stepping 0.5-2 m/s."""

    def __init__(self, *, still_mps: float = 0.35, still_s: float = 0.3, pos_tau_s: float = 0.1):
        self.still_mps, self.still_s, self.pos_tau_s = still_mps, still_s, pos_tau_s
        self.reset()

    def reset(self) -> None:
        self.pos: np.ndarray | None = None
        self.speed = math.inf
        self.still_t = 0.0
        self.still = False

    def update(self, frame: dict, root_key: str, contact, dt: float) -> bool:
        root = np.asarray(frame[root_key][0], float)
        p = np.stack([np.asarray(v[0], float) - root for k, v in frame.items() if k != root_key])
        if self.pos is None or self.pos.shape != p.shape:
            self.pos, self.speed = p, math.inf
        else:
            prev = self.pos
            self.pos = prev + (1 - math.exp(-dt / self.pos_tau_s)) * (p - prev)
            self.speed = float(np.linalg.norm(self.pos - prev, axis=1).max()) / dt
        planted = contact is None or float(np.min(contact)) > 0.5
        self.still_t = self.still_t + dt if self.speed < self.still_mps and planted else 0.0
        self.still = self.still_t >= self.still_s
        return self.still


class GravityLevel:
    def __init__(self, robot: X2Robot, *, com_fwd: float = 0.031, frames: int = 60, gain: float = 0.1,
                 max_deg: float = 30.0, feet_level: float = 0.03, track_tau_s: float | None = None):
        self.robot = robot
        self.model = robot.model
        self.data = robot.new_data()
        self.feet = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in
                     ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.root = 1  # the floating base (pelvis)
        self.com_fwd, self.frames, self.gain = com_fwd, frames, gain
        self.max_rad = np.deg2rad(max_deg)
        self.feet_level = feet_level
        self.track_tau_s = track_tau_s  # None: calibrate once (``frames``), then hold
        self.rot = Rotation.identity()
        self.count = 0
        self.last_offset: np.ndarray | None = None  # COM - target over the feet (m, world xy), last update
        self.waiting = False  # the last frame was refused (the person not still, or the feet not both down)
        self.heading: Rotation | None = None

    @property
    def calibrating(self) -> bool:
        return self.count < self.frames

    def reset(self) -> None:
        self.count = 0
        self.last_offset = None

    def status(self) -> dict:
        """For the page: the calibration's progress and the correction in degrees: pitch (+: the
        person was seen leaning forward, the correction turns them back) and roll (about the
        robot's forward axis)."""
        w = self.rot.as_rotvec()
        if self.heading is not None:
            w = self.heading.apply(w)  # perception frame -> heading-zeroed world (x forward, y left)
        state = "done" if not self.calibrating else "waiting" if self.waiting else "calibrating"
        if state == "done" and self.track_tau_s:
            state = "tracking"
        off = None if self.last_offset is None else [round(float(v) * 100, 1) for v in self.last_offset]
        return {"state": state, "progress": min(self.count, self.frames), "frames": self.frames,
                "pitch_deg": round(-math.degrees(float(w[1])), 1), "roll_deg": round(math.degrees(float(w[0])), 1),
                "com_offset_cm": off}

    def apply(self, frame: dict) -> dict:
        r = self.rot
        return {k: (r.apply(p), (r * Rotation.from_quat(q, scalar_first=True)).as_quat(scalar_first=True))
                for k, (p, q) in frame.items()}

    def com_offset(self, qpos: np.ndarray):
        """(COM minus its stand place over the feet in world xy, COM height above the feet); None when the feet
        are not both down."""
        d = self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        feet = d.xpos[self.feet]
        if abs(feet[0, 2] - feet[1, 2]) > self.feet_level:
            return None
        w, x, y, z = qpos[3:7]
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        target = feet[:, :2].mean(0) + self.com_fwd * np.array([np.cos(yaw), np.sin(yaw)])
        com = d.subtree_com[self.root]
        return com[:2] - target, float(com[2] - feet[:, 2].mean())

    def update(self, qpos: np.ndarray, heading: Rotation | None, still: bool = True, dt: float = 1 / 30) -> None:
        """One calibration step on an IK result (heading-zeroed world frame); ``still``: the person
        stands still (frames that are not are skipped). After the calibration, with ``track_tau_s``,
        a slow step with time constant ``track_tau_s`` (of still time)."""
        self.heading = heading
        tracking = not self.calibrating
        if tracking and not self.track_tau_s:
            self.waiting = False
            return
        got = self.com_offset(qpos) if still else None
        self.waiting = got is None
        if got is None:
            return
        off, h = got
        self.last_offset = off
        # A small turn w about the feet moves the COM by w x (h z): w = z x (-off) / h brings it to the target.
        w = np.cross(Z, np.array([-off[0], -off[1], 0.0])) / max(h, 0.2)
        if heading is not None:
            w = heading.inv().apply(w)  # into the perception frame the rotation is applied in
        gain = 1 - math.exp(-dt / self.track_tau_s) if tracking else self.gain
        rot = Rotation.from_rotvec(gain * w) * self.rot
        tilt = rot.as_rotvec()
        n = np.linalg.norm(tilt)
        self.rot = rot if n <= self.max_rad else Rotation.from_rotvec(tilt * self.max_rad / n)
        self.count = min(self.count + 1, self.frames)
