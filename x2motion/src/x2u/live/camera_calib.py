"""The camera calibration file (``calibration/camera/camera.yaml``, F2): camera -> world, once per site.

Written by ``x2u.calib.ground`` (intrinsics from ``x2u.calib.intrinsics``), read by the runtime. Format (YAML):

    version: 1
    created: ISO time
    image_wh: [1280, 1024]       # the resolution K is for (the full frame); other images: see Framing
    K: 3x3                       # pinhole intrinsics (OpenCV)
    dist: [k1, k2, p1, p2, k3]   # OpenCV distortion
    R: 3x3                       # camera (OpenCV: x right, y down, z out) -> world rotation
    t: [x, y, z]                 # metres: X_world = R @ X_cam + t; t is the camera centre, t[2] its height
    camera_height_m: float       # = t[2]
    pitch_down_deg, roll_deg     # diagnostics of R
    origin_px: [u, v] | null     # full-res pixel of the world origin (null: the centre station's feet)
    scale: {source: marker | assumed_height, ...}
    fit: {...}                   # how the ground was fitted (diagnostics)

World: z up (against gravity), the ground is z = 0, the origin is the clicked point on the ground, x points
horizontally toward the camera (as geometry.CAMERA_TO_Z_UP), y = z x x.

The perceptions take a camera model, ``CameraCalib`` or, without a calibration, ``Pinhole`` (a centred pinhole of
an assumed horizontal field of view, pitched by an assumed angle: the behaviour before F2). Both give ``to_world``,
``K_for(image_wh)``, ``normalise`` (pixels -> undistorted unit-depth coordinates) and ``project`` (camera-frame
points -> pixels). ``load_camera`` picks one from a ``--camera-calib`` value.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from x2u.core.config import CALIB_DIR

from .geometry import camera_to_world
from .root import focal_from_hfov

CAMERA_FILE = CALIB_DIR / "camera" / "camera.yaml"


@dataclass(frozen=True)
class Framing:
    """How an image relates to the calibrated full frame (``CameraCalib.image_wh``), as the source knows it.

    ``full``: the whole frame, scaled (f and the principal point scale); ``crop``: a centre crop of ``native_wh``
    full-frame pixels (the camera's smaller modes), then scaled (f kept, the principal point shifted);
    ``unknown``: the source cannot tell (``why``), so ``K_for`` refuses any size but the calibrated one."""

    kind: str = "full"
    native_wh: tuple[int, int] | None = None
    why: str = ""


FULL = Framing("full")


@dataclass
class CameraCalib:
    image_wh: tuple[int, int]
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray
    t: np.ndarray
    raw: dict = field(default_factory=dict)
    path: Path | None = None
    # Set by the live source (LivePipeline.process). Default: the whole frame scaled (video files, the calibration
    # tools' full-resolution frames).
    framing: Framing = FULL

    @classmethod
    def load(cls, path: str | Path = CAMERA_FILE) -> CameraCalib:
        path = Path(path)
        raw = yaml.safe_load(path.read_text())
        if raw.get("version") != 1:
            raise ValueError(f"{path}: unknown camera calibration version {raw.get('version')!r}")
        return cls(tuple(raw["image_wh"]), np.asarray(raw["K"], float), np.asarray(raw["dist"], float),
                   np.asarray(raw["R"], float), np.asarray(raw["t"], float), raw, path)

    @property
    def to_world(self) -> Rotation:
        return Rotation.from_matrix(self.R)

    @property
    def height(self) -> float:
        return float(self.t[2])

    def K_for(self, image_wh) -> np.ndarray:
        """K for an image of ``image_wh`` framed as ``self.framing`` says (scaled full frame or scaled centre crop)."""
        w, h = image_wh
        W, H = self.image_wh
        fr = self.framing
        K = self.K.copy()
        if fr.kind == "crop":
            cw, ch = fr.native_wh
            if cw > W or ch > H:
                raise ValueError(f"a {cw}x{ch} crop does not fit the calibrated {W}x{H} frame")
            K[0, 2] -= (W - cw) / 2
            K[1, 2] -= (H - ch) / 2
            W, H = cw, ch
        elif fr.kind != "full" and (w, h) != (W, H):
            raise ValueError(f"image {w}x{h}: unknown whether it is the calibrated {W}x{H} frame scaled or a crop of "
                             f"it ({fr.why or 'the source does not say'}); capture the full {W}x{H} frame")
        sx, sy = w / W, h / H
        if abs(sx - sy) > 0.01:
            raise ValueError(f"image {w}x{h} is not a scaled {W}x{H} frame")
        K[0] *= sx
        K[1] *= sy
        return K

    def normalise(self, uv, image_wh=None) -> np.ndarray:
        """Undistorted unit-depth camera coordinates (N, 2) of pixels ``uv`` (N, 2)."""
        import cv2

        K = self.K_for(image_wh or self.image_wh)
        pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, K, self.dist).reshape(-1, 2)

    def rays(self, uv, image_wh=None) -> np.ndarray:
        """Unit-z camera-frame rays (N, 3) through pixels ``uv`` (N, 2), undistorted."""
        n = self.normalise(uv, image_wh)
        return np.column_stack([n, np.ones(len(n))])

    def project(self, points_cam, image_wh=None) -> np.ndarray:
        """Pixels (N, 2) of camera-frame points (N, 3) in front of the camera, distorted as the image is."""
        import cv2

        K = self.K_for(image_wh or self.image_wh)
        p = np.asarray(points_cam, np.float64).reshape(-1, 1, 3)
        uv, _ = cv2.projectPoints(p, np.zeros(3), np.zeros(3), K, self.dist)
        return uv.reshape(-1, 2)

    def pixel_to_ground(self, uv, image_wh=None) -> np.ndarray:
        """World xy (N, 2) where the pixels' rays meet the ground; NaN for rays at or above the horizon."""
        d = self.rays(uv, image_wh) @ self.R.T  # world directions
        with np.errstate(divide="ignore", invalid="ignore"):
            s = -self.t[2] / d[:, 2]
        s[~(s > 0)] = np.nan
        return self.t[:2] + s[:, None] * d[:, :2]

    def ground_to_pixel(self, xy, image_wh=None) -> np.ndarray:
        """Pixels (N, 2) of ground points ``xy`` (N, 2); NaN behind the camera."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        return self.world_to_pixel(np.column_stack([xy, np.zeros(len(xy))]), image_wh)

    def world_to_pixel(self, points_world, image_wh=None) -> np.ndarray:
        """Pixels (N, 2) of world points (N, 3); NaN behind the camera."""
        import cv2

        pw = np.asarray(points_world, float).reshape(-1, 3)
        pc = (pw - self.t) @ self.R  # R.T @ (p - t)
        out = np.full((len(pw), 2), np.nan)
        front = pc[:, 2] > 1e-6
        if front.any():
            K = self.K_for(image_wh or self.image_wh)
            uv, _ = cv2.projectPoints(pc[front].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, self.dist)
            out[front] = uv.reshape(-1, 2)
        return out


@dataclass
class Pinhole:
    """No calibration: a pinhole of ``hfov_deg`` with the principal point at the image centre, no distortion,
    pitched down by ``pitch_down_deg``, then turned about its optical axis by ``roll_deg`` (+ = right side down)."""

    hfov_deg: float = 70.0
    pitch_down_deg: float = 0.0
    roll_deg: float = 0.0

    def __post_init__(self):
        self.to_world = camera_to_world(self.pitch_down_deg, self.roll_deg)

    def K_for(self, image_wh) -> np.ndarray:
        w, h = image_wh
        f = focal_from_hfov(w, self.hfov_deg)
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])

    def normalise(self, uv, image_wh) -> np.ndarray:
        w, h = image_wh
        f = focal_from_hfov(w, self.hfov_deg)
        return (np.asarray(uv, float).reshape(-1, 2) - (w / 2, h / 2)) / f

    def project(self, points_cam, image_wh) -> np.ndarray:
        w, h = image_wh
        f = focal_from_hfov(w, self.hfov_deg)
        p = np.asarray(points_cam, float).reshape(-1, 3)
        return np.stack([f * p[:, 0] / p[:, 2] + w / 2, f * p[:, 1] / p[:, 2] + h / 2], -1)


def load_camera(spec: str | Path | None = "auto", *, pitch_down_deg: float = 0.0,
                hfov_deg: float = 70.0, roll_deg: float = 0.0) -> CameraCalib | Pinhole:
    """The camera model for a ``--camera-calib`` value: ``off`` (or None) the assumed ``Pinhole``; ``auto``
    ``calibration/camera/camera.yaml`` when it exists, else the Pinhole; a path that file (which must exist). With a
    calibration the assumed pitch, roll and field of view are ignored."""
    if spec is None or str(spec) == "off":
        return Pinhole(hfov_deg, pitch_down_deg, roll_deg)
    if str(spec) == "auto":
        if not CAMERA_FILE.is_file():
            return Pinhole(hfov_deg, pitch_down_deg, roll_deg)
        spec = CAMERA_FILE
    return CameraCalib.load(spec)


def describe(camera) -> str:
    """One line for the logs."""
    if isinstance(camera, Pinhole):
        return (f"camera: no calibration (assumed hfov {camera.hfov_deg:g} deg, pitch {camera.pitch_down_deg:g} deg, "
                f"roll {camera.roll_deg:g} deg)")
    p, r = pitch_roll_deg(camera.R)
    hfov = np.degrees(2 * np.arctan(camera.image_wh[0] / 2 / camera.K[0, 0]))
    return (f"camera: {camera.path} (hfov {hfov:.1f} deg, pitch {p:.1f} deg, roll {r:.1f} deg, "
            f"height {camera.height:.2f} m, scale {camera.raw.get('scale', {}).get('source', '?')})")


def pitch_roll_deg(R: np.ndarray) -> tuple[float, float]:
    """Camera pitch down and roll (deg) of a camera -> world rotation: the optical axis' angle below the
    horizon, and the image x axis' angle (clockwise in the image) to the horizon."""
    z = R @ np.array([0.0, 0.0, 1.0])
    x = R @ np.array([1.0, 0.0, 0.0])
    return float(np.degrees(np.arcsin(-z[2]))), float(np.degrees(np.arcsin(-x[2])))


def world_from_up(up_cam: np.ndarray) -> np.ndarray:
    """Camera -> world rotation with world z = ``up_cam`` (the up direction in camera coordinates) and world
    x the horizontal direction toward the camera. Equals geometry.CAMERA_TO_Z_UP for a level camera."""
    z = np.asarray(up_cam, float) / np.linalg.norm(up_cam)
    back = np.array([0.0, 0.0, -1.0])
    x = back - back.dot(z) * z
    x /= np.linalg.norm(x)
    return np.vstack([x, np.cross(z, x), z])


def _plain(v):
    """numpy scalars/arrays -> Python types (safe_dump writes only those)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, np.generic):
        return v.item()
    return v


def save(data: dict, path: str | Path = CAMERA_FILE) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary file: two writers (the calibration page, the CLI) never share one.
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(yaml.safe_dump(_plain(data), sort_keys=False))
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)  # atomic: the runtime reloads on mtime
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
