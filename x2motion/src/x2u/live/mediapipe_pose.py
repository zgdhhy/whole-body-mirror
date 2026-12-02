"""MediaPipe Pose 3D world landmarks -> canonical keypoint frame (adapters/mediapipe.json).

Ported from AgibotX2-Retargeter retarget/camera_pose.py. Orientations are built directly in
X2 link convention (x forward, y left, z up; limbs hang along -z). The leg rebuild and
pelvis-height logic of the original moved to the shared LimbRebuild.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .camera_calib import Pinhole

UP = np.array([0.0, 0.0, 1.0])
CORE = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # shoulders..ankles
OPTIONAL = [17, 18, 19, 20, 29, 30, 31, 32]  # pinky/index, heel/foot index


def _unit(v):
    n = np.linalg.norm(v)
    if n < 1e-6:
        raise ValueError("degenerate landmark geometry")
    return v / n


def _orientation(up, left):
    z = _unit(up)
    x = _unit(np.cross(left, z))
    return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))


def _limb_orientation(direction, reference):
    """Aim local -Z down the bone; the shortest rotation from the parent supplies the twist
    two landmarks lack."""
    z = -_unit(direction)
    forward, up = reference.apply(np.eye(3)[[0, 2]])
    axis = np.cross(up, z)
    sine = np.linalg.norm(axis)
    cosine = np.dot(up, z)
    if sine < 1e-6:
        rotvec = forward * np.pi if cosine < 0 else np.zeros(3)
    else:
        rotvec = axis * (np.arctan2(sine, cosine) / sine)
    return Rotation.from_rotvec(rotvec) * reference


class MediaPipePose:
    name = "mediapipe"

    def __init__(self, model_path: Path, *, min_visibility: float = 0.4, pitch_down_deg: float = 0.0,
                 hfov_deg: float = 70.0, camera=None, roll_deg: float = 0.0):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

        self.mp = mp
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
        )
        self.landmarker = PoseLandmarker.create_from_options(options)
        self.min_visibility = min_visibility
        # The camera model (camera_calib.load_camera); None: the assumed pinhole of hfov_deg / pitch_down_deg /
        # roll_deg.
        self.camera = camera if camera is not None else Pinhole(hfov_deg, pitch_down_deg, roll_deg)
        self.to_world = self.camera.to_world
        self.root_cam: np.ndarray | None = None  # hip centre in the camera frame, last frame
        self._pnp_guess = None
        self.filtered = self.previous_raw = self.velocity = self.previous_valid = None
        self._last_ms = -1

    def _visible(self, lm) -> bool:
        v = lm.visibility
        return v is not None and np.isfinite(v) and v >= self.min_visibility

    def __call__(self, image_bgr: np.ndarray, stamp_s: float, dt: float):
        """Canonical keypoint frame {name: (pos, wxyz)} or None when the body is unreliable."""
        self.root_cam = None
        rgb = image_bgr[:, :, ::-1].copy()
        ms = max(int(stamp_s * 1000), self._last_ms + 1)  # VIDEO mode needs increasing stamps
        self._last_ms = ms
        result = self.landmarker.detect_for_video(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        if not result.pose_world_landmarks:
            return None
        lms = result.pose_world_landmarks[0]
        if len(lms) != 33 or not all(self._visible(lms[i]) for i in CORE):
            return None
        points = self.to_world.apply(np.array([(p.x, p.y, p.z) for p in lms]))
        valid = np.zeros(33, bool)
        valid[CORE] = True
        for i in OPTIONAL:
            valid[i] = self._visible(lms[i]) and np.isfinite(points[i]).all()
        points -= points[[23, 24]].mean(axis=0)
        points = self._filter(points, valid, dt)
        try:
            out = self._keypoints(points, valid)
        except ValueError:
            return None
        if result.pose_landmarks:
            self.root_cam = self._hip_centre_camera(lms, result.pose_landmarks[0], image_bgr.shape)
        return out

    def _hip_centre_camera(self, world, image, shape):
        """PnP between the world landmarks (metres, origin at the hip centre) and the image
        landmarks: the translation is the hip centre in the camera frame (OpenCV)."""
        import cv2

        idx = [i for i in range(11, 33) if self._visible(world[i]) and self._visible(image[i])]
        if len(idx) < 8:
            return None
        h, w = shape[:2]
        K = self.camera.K_for((w, h))
        dist = getattr(self.camera, "dist", None)
        obj = np.array([(world[i].x, world[i].y, world[i].z) for i in idx], np.float64)
        img = np.array([(image[i].x * w, image[i].y * h) for i in idx], np.float64)
        if self._pnp_guess is None:
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_EPNP)
            if not ok:
                return None
        else:
            rvec, tvec = (v.copy() for v in self._pnp_guess)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, rvec, tvec, True, cv2.SOLVEPNP_ITERATIVE)
        if not ok or not np.isfinite(tvec).all() or tvec[2, 0] <= 0:
            self._pnp_guess = None
            return None
        self._pnp_guess = (rvec, tvec)
        return tvec[:, 0].copy()

    def _filter(self, points, valid, dt):
        """Speed-adaptive low-pass: suppress jitter at rest, raise the cutoff in motion."""
        if self.filtered is None:
            self.filtered, self.previous_raw = points.copy(), points.copy()
            self.velocity = np.zeros_like(points)
            self.previous_valid = valid.copy()
            return self.filtered.copy()
        dt = max(dt, 1e-3)
        stable = valid & self.previous_valid
        restored = valid & ~self.previous_valid
        speed_alpha = -np.expm1(-2 * np.pi * 2 * dt)
        derivative = (points[stable] - self.previous_raw[stable]) / dt
        self.velocity[stable] += speed_alpha * (derivative - self.velocity[stable])
        speed = np.linalg.norm(self.velocity[stable], axis=1)
        cutoff = np.minimum(9.0, 1.5 + 3.0 * speed)
        alpha = -np.expm1(-2 * np.pi * cutoff * dt)[:, None]
        self.filtered[stable] += alpha * (points[stable] - self.filtered[stable])
        self.filtered[restored] = points[restored]
        self.velocity[~stable] = 0
        self.previous_raw[valid] = points[valid]
        self.previous_valid = valid.copy()
        return self.filtered.copy()

    def _keypoints(self, points, valid):
        hips = points[[23, 24]].mean(axis=0)
        shoulders = points[[11, 12]].mean(axis=0)
        pelvis_left = _unit(points[23] - points[24])
        torso = _orientation(shoulders - hips, points[11] - points[12])
        pelvis = _orientation(UP - np.dot(UP, pelvis_left) * pelvis_left, pelvis_left)
        level_left = _unit(pelvis_left - np.dot(pelvis_left, UP) * UP)
        level_pelvis = _orientation(UP, level_left)
        out = {"pelvis": (hips, pelvis), "spine3": (shoulders, torso)}
        for side, i in (("left", 0), ("right", 1)):
            shoulder, elbow, wrist = points[[11 + i, 13 + i, 15 + i]]
            hip, knee, ankle, heel, toe = points[[23 + i, 25 + i, 27 + i, 29 + i, 31 + i]]
            upper_arm = _limb_orientation(elbow - shoulder, torso)
            forearm = _limb_orientation(wrist - elbow, upper_arm)
            thigh = _limb_orientation(knee - hip, pelvis)
            shin = _limb_orientation(ankle - knee, thigh)
            foot = level_pelvis
            if valid[29 + i] and valid[31 + i]:
                d = level_pelvis.inv().apply(toe - heel)
                if d[0] > 0.04:  # bound yaw/pitch inferred from noisy toe/heel depth
                    yaw = np.clip(np.arctan2(d[1], d[0]), -0.4, 0.4)
                    pitch = np.clip(np.arctan2(-d[2], np.linalg.norm(d[:2])), -0.25, 0.25)
                    foot = level_pelvis * Rotation.from_euler("ZY", [yaw, pitch])
            hand = forearm
            fingers = [17 + i, 19 + i]
            if valid[fingers].all():
                palm = points[fingers].mean(axis=0) - wrist
                if np.linalg.norm(palm) >= 1e-6:
                    hand = _limb_orientation(palm, forearm)
            out.update({
                f"{side}_shoulder": (shoulder, upper_arm), f"{side}_elbow": (elbow, forearm),
                f"{side}_wrist": (wrist, hand), f"{side}_hip": (hip, thigh),
                f"{side}_knee": (knee, shin), f"{side}_ankle": (ankle, foot),
            })
        return {k: (p, r.as_quat(scalar_first=True)) for k, (p, r) in out.items()}

    def close(self):
        self.landmarker.close()
