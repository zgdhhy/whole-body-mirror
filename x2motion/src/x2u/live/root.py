"""Root translation follow for the live line (``--root-translation``).

Perception reports the person's pelvis in the camera frame (OpenCV: x right, y down, z away),
in metres: PEAR from its perspective camera head (``camera_raw``), MediaPipe from PnP between
its world and image landmarks. Both are monocular, so depth is the weak axis. Measured on a
static-camera dance video against each other (see docs/contracts/reference_frame.md): lateral
agrees to ~2.4 cm RMS, depth to ~15 cm RMS with ~2 cm/frame raw jitter. The tracker therefore
filters depth harder than the lateral axis.

Output: the robot's horizontal root displacement since the session start, in the
heading-zeroed world frame, scaled by GMR's root scale (same mapping as the offline line).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


class RootTracker:
    def __init__(self, to_world: Rotation, scale: float, *, tau_lateral: float = 0.10,
                 tau_depth: float = 0.30, max_speed: float = 3.0, jump_margin: float = 0.15,
                 rebase_after_s: float = 0.5):
        """``to_world``: camera frame -> gravity-aligned Z-up world (the perception's own).
        A pelvis step faster than ``max_speed`` m/s (+ ``jump_margin`` m) is an outlier (wrong
        person, a bad frame) and is held; if it persists for ``rebase_after_s`` the person
        really is elsewhere and tracking continues from there without moving the robot."""
        self.to_world = to_world
        self.scale = float(scale)
        self.tau = np.array([tau_lateral, tau_lateral, tau_depth])
        self.max_speed = max_speed
        self.jump_margin = jump_margin
        self.rebase_after_s = rebase_after_s
        self.reset()

    def reset(self) -> None:
        self.origin = self.filtered = self.last_raw = None
        self.last_stamp = self.reject_since = None
        self.xy = np.zeros(2)
        self.rejected = self.rebased = 0

    def update(self, p_cam, stamp_s: float, heading: Rotation | None) -> np.ndarray:
        """Robot root xy (2,). ``p_cam`` None (no estimate this frame) holds the last value."""
        if p_cam is None or not np.all(np.isfinite(p_cam)) or p_cam[2] <= 0:
            return self.xy.copy()
        p = np.asarray(p_cam, float)
        if self.filtered is None:
            self.origin, self.filtered, self.last_raw = p.copy(), p.copy(), p.copy()
        else:
            elapsed = max(stamp_s - self.last_stamp, 1e-3)
            step = np.linalg.norm((p - self.last_raw)[[0, 2]])
            if step > self.max_speed * elapsed + self.jump_margin:
                self.rejected += 1
                if self.reject_since is None:
                    self.reject_since = stamp_s
                if stamp_s - self.reject_since < self.rebase_after_s:
                    return self.xy.copy()
                # Persistent: continue from the new place, keeping the robot where it is.
                self.origin = self.origin + (p - self.filtered)
                self.filtered = p.copy()
                self.rebased += 1
            else:
                alpha = -np.expm1(-elapsed / self.tau)
                self.filtered += alpha * (p - self.filtered)
            self.last_raw = p.copy()
        self.reject_since = None
        self.last_stamp = stamp_s
        d = self.to_world.apply(self.filtered - self.origin)
        d[2] = 0.0
        if heading is not None:
            d = heading.apply(d)
        self.xy = self.scale * d[:2]
        return self.xy.copy()


def focal_from_hfov(width: int, hfov_deg: float) -> float:
    """Pinhole focal length in pixels from the horizontal field of view."""
    return (width / 2) / np.tan(np.radians(hfov_deg) / 2)
