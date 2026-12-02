"""Ground plane from people's feet (F2, layer 1 of the upright body): camera -> world once per site.

Input: a snap dir of F1's calibration page (``~/x2u_calib/snap-<time>/``): full-resolution photos and
``meta.json``::

    {"source": str, "created": str, "origin_px": [u, v] | absent,
     "scale_marker": {"corners_px": [[u, v] x 4], "size_m": 0.14, "corner_heights_m": [h x 4] | absent} | absent,
     "origin": "marker" | absent,
     "images": [{"file": "snap_000.jpg", "position": "empty" | "near_left" | ... | "centre", "image_wh": [w, h],
                 "t": ...}, ...]}

Model. MediaPipe gives, in every photo with the person, the feet (heels and toe tips), the hips, the shoulders
and the ears in the image. The camera is at height 1 (unit; the scale comes later) above the plane of the foot
points, with an unknown up direction; the person stands upright at an unknown spot G_i of that plane, with the
hips, shoulders and ears straight above the feet at heights shared by all photos. A least-squares fit of the
reprojection error over all photos gives the up direction (camera pitch and roll), the spots and the heights.
What fixes the tilt is perspective: the same person looks smaller farther away, and where along the image the
feet land tells how far that is; the stations of F1's flow (near/far, left/right, centre) spread both.

Scale: one camera cannot measure metres. The person's own body heights (``person_<name>.yaml`` next to camera.yaml,
measured once under a known ground with ``measure_person``, e.g. a chessboard's) give it: the hips and shoulders
seen in every photo, so it averages over all of them. The same person calibrates the site, standing upright, in the
same shoes. Without a person file a flat marker of known size on the floor (``scale_marker``: its four corners
clicked, any order; ``corner_heights_m``: per corner, how far above the floor it was seen, e.g. a thick marker's top
face; default 0) gives it; without one, an assumed person height does (``ASSUMED_HEIGHT_M``). With the person scale
the marker only checks it (a warning past ``MARKER_TOLERANCE``) and gives the origin.
The scale changes no angle: the upright body does not depend on it, only metres (camera height, origin).

Origin: the clicked ``origin_px`` projected on the ground; else with ``"origin": "marker"`` (or the person scale) the
marker's centre on the floor; else the person's feet at the ``centre`` station.

``fit_ground`` writes ``calibration/camera/camera.yaml`` (format: x2u.live.camera_calib). ``set_origin`` and
``set_scale`` redo only their part on an existing file (no photos needed).

    python -m x2u.calib.ground fit SNAP_DIR [--person auto|off|PATH] [--person-pitch off|on|hip,shoulder]
    python -m x2u.calib.ground person SNAP_DIR --calib KNOWN_CAMERA_YAML --name NAME [--posture ..] [--shoes ..]
    python -m x2u.calib.ground board [IMAGE]      # lab check: a chessboard lying on the floor (no IMAGE: live, SPACE)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from x2u.calib.files import write_atomic
from x2u.calib.intrinsics import INTRINSICS_FILE
from x2u.live.camera_calib import CAMERA_FILE, CameraCalib, pitch_roll_deg, save, world_from_up

ASSUMED_HEIGHT_M = 1.70
SHOULDER_OVER_HEIGHT = 0.818  # shoulder (acromion) height / stature, adult average
FOOT_POINT_M = 0.03  # MediaPipe's heel and toe-tip points sit about this far above the floor
MIN_VIS = 0.5
FEET, HIPS, SHOULDERS, EARS = (29, 30, 31, 32), (23, 24), (11, 12), (7, 8)
BODY_LEVELS = ("hip", "shoulder", "ear")
PERSON_DIR = CAMERA_FILE.parent  # person_<name>.yaml: a person's body heights (measure_person)
PERSON_LEVELS = ("hip", "shoulder")  # the person scale's levels (the ears move with the head)
PERSON_AGREE = 0.03  # the levels' scales further apart than this: a warning (posture or shoes not as measured)
MARKER_TOLERANCE = 0.08  # with the person scale, the marker's side further off its size than this: a warning


class CalibError(RuntimeError):
    """A calibration step failed; the message is short and bilingual (shown on the page as is)."""


@dataclass
class PersonObs:
    """One photo's person, full-resolution pixels."""
    name: str
    position: str
    feet: np.ndarray  # (4, 2) heels, toe tips
    body: dict  # level -> (2,) pixel midpoint (only the visible ones)


# ---------------------------------------------------------------- detection

def detect_people(snap_dir: Path, images: list[dict], model_path: Path | None = None) -> list[PersonObs]:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    if model_path is None:
        from x2u.core.config import load_config

        model_path = load_config().path("mediapipe.pose_model")
    opts = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                 running_mode=RunningMode.IMAGE, num_poses=2)
    out = []
    with PoseLandmarker.create_from_options(opts) as lm:
        for im in images:
            bgr = cv2.imread(str(snap_dir / im["file"]))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=bgr[:, :, ::-1].copy()))
            if not res.pose_landmarks:
                continue
            # The largest person (a bystander far behind is smaller).
            people = sorted(res.pose_landmarks, key=lambda p: -(max(q.y for q in p) - min(q.y for q in p)))
            p = people[0]
            px = np.array([(q.x * w, q.y * h) for q in p])
            vis = np.array([q.visibility if q.visibility is not None else 0.0 for q in p])
            if (vis[list(FEET)] < MIN_VIS).any() or (vis[list(HIPS)] < MIN_VIS).any():
                continue
            body = {"hip": px[list(HIPS)].mean(0)}
            for level, idx in (("shoulder", SHOULDERS), ("ear", EARS)):
                if (vis[list(idx)] >= MIN_VIS).all():
                    body[level] = px[list(idx)].mean(0)
            out.append(PersonObs(im["file"], im.get("position", ""), px[list(FEET)], body))
    return out


# ---------------------------------------------------------------- geometry

def up_from_angles(pitch: float, roll: float) -> np.ndarray:
    """World up in camera coordinates for a camera pitched down by ``pitch`` and rolled by ``roll`` (rad)."""
    return Rotation.from_euler("zx", [-roll, pitch]).apply([0.0, -1.0, 0.0])


def _normalised(K, dist, uv):
    import cv2

    return cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)


def _project(R, pts_world, centre):
    pc = (pts_world - centre) @ R  # R.T @ (p - c)
    return pc[:, :2] / pc[:, 2:3], pc[:, 2]


def _ground_hit(R, centre, ray_n):
    """Where camera rays (normalised coords) meet z = 0 (world xy); None for rays not going down."""
    d = np.column_stack([ray_n, np.ones(len(ray_n))]) @ R.T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -centre[2] / d[:, 2]
    ok = s > 0
    return np.where(ok[:, None], centre[:2] + s[:, None] * d[:, :2], np.nan), ok


def angles_from_up(up_cam) -> tuple[float, float]:
    """(pitch, roll) rad of ``up_from_angles``'s inverse."""
    u = np.asarray(up_cam, float) / np.linalg.norm(up_cam)
    return float(np.arctan2(-u[2], -u[1])), float(np.arcsin(-u[0]))


def fit_points(obs: list[PersonObs], K: np.ndarray, dist: np.ndarray, *, robust_px: float = 3.0,
               up_cam=None, known_m: dict | None = None) -> dict:
    """Fit the up direction (camera unit height over the foot-point plane), the spots and the body heights;
    with ``up_cam`` (a known ground) only the spots and the heights. With ``known_m`` ({level: metres over the
    foot-point plane}, two or more) those levels are not free: one more unknown, the scale ``s`` (metres per unit),
    makes them ``known_m / s``, so their ratio constrains the tilt too.

    Returns {up_cam, pitch_deg, roll_deg, levels: {name: height (unit)}, spots (N, 2), rms_px, residual_px (N,),
    pitch_std_deg, roll_std_deg} (with ``known_m`` also ``scale_m``)."""
    f = float(K[0, 0])
    levels = [lv for lv in BODY_LEVELS if sum(lv in o.body for o in obs) >= 3]
    known = {lv: float(m) for lv, m in (known_m or {}).items() if lv in levels}
    free = [lv for lv in levels if lv not in known]
    feet_n = np.stack([_normalised(K, dist, o.feet).mean(0) for o in obs])
    body_n = {lv: [(i, _normalised(K, dist, o.body[lv])[0]) for i, o in enumerate(obs) if lv in o.body]
              for lv in levels}
    n = len(obs)
    centre = np.array([0.0, 0.0, 1.0])
    init_h = {"hip": 0.6, "shoulder": 0.93, "ear": 1.05}
    fixed = None if up_cam is None else np.array(angles_from_up(up_cam))

    ns = 1 if known else 0  # log s, after the angles

    def unpack(x):
        if fixed is not None:
            x = np.concatenate([fixed, x])
        hs = dict(zip(free, x[2 + ns:2 + ns + len(free)]))
        if known:
            hs |= {lv: m / np.exp(np.clip(x[2], -20, 20)) for lv, m in known.items()}
        return x[0], x[1], {lv: hs[lv] for lv in levels}, x[2 + ns + len(free):].reshape(n, 2)

    def residuals(x):
        pitch, roll, hs, spots = unpack(x)
        R = world_from_up(up_from_angles(pitch, roll))
        g = np.column_stack([spots, np.zeros(n)])
        uv, z = _project(R, g, centre)
        res = [(uv - feet_n).ravel()]
        for lv in levels:
            idx = np.array([i for i, _ in body_n[lv]])
            obs_n = np.stack([p for _, p in body_n[lv]])
            uvb, zb = _project(R, g[idx] + [0, 0, hs[lv]], centre)
            res.append((uvb - obs_n).ravel())
        r = np.concatenate(res) * f
        return np.where(np.isfinite(r), r, 1e3)

    best = None
    for p0 in np.deg2rad([-10, 0, 10, 20, 30, 45]) if fixed is None else fixed[:1]:
        r0 = 0.0 if fixed is None else fixed[1]
        R0 = world_from_up(up_from_angles(p0, r0))
        spots0, ok = _ground_hit(R0, centre, feet_n)
        if not ok.all():
            # Rays above this horizon: start those spots 3 units out along the ray.
            d = np.column_stack([feet_n, np.ones(n)]) @ R0.T
            far = d[:, :2] / np.maximum(np.linalg.norm(d[:, :2], axis=1, keepdims=True), 1e-9) * 3.0
            spots0 = np.where(ok[:, None], spots0, far)
        s0 = [np.log(np.mean([m / init_h[lv] for lv, m in known.items()]))] if known else []
        x0 = np.concatenate([[p0, r0], s0, [init_h[lv] for lv in free], spots0.ravel()])
        if fixed is not None:
            x0 = x0[2:]
        sol = least_squares(residuals, x0, loss="soft_l1", f_scale=robust_px, x_scale="jac", max_nfev=2000)
        pitch, roll, hs, spots = unpack(sol.x)
        if any(v <= 0 for v in hs.values()) or not np.isfinite(sol.cost):
            continue
        R = world_from_up(up_from_angles(pitch, roll))
        if (_project(R, np.column_stack([spots, np.zeros(n)]), centre)[1] <= 0).any():
            continue  # a spot behind the camera
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise CalibError("地面拟合失败 / ground fit failed")
    pitch, roll, hs, spots = unpack(best.x)
    r = residuals(best.x)
    per_frame = np.linalg.norm(r[:2 * n].reshape(n, 2), axis=1)
    # Angle uncertainty from the Jacobian, with the residual spread as the pixel noise.
    sigma2 = float(np.median(r ** 2)) / 0.455 if len(r) else 1.0  # robust variance (median of chi2_1 = 0.455)
    J = best.jac
    try:
        cov = np.linalg.pinv(J.T @ J) * sigma2
        std = np.degrees(np.sqrt(np.maximum(np.diag(cov)[:2], 0))) if fixed is None else np.zeros(2)
    except np.linalg.LinAlgError:
        std = np.array([np.nan, np.nan])
    up = up_from_angles(pitch, roll)
    p_deg, r_deg = pitch_roll_deg(world_from_up(up))
    out = {"up_cam": up, "pitch_deg": p_deg, "roll_deg": r_deg, "levels": hs, "spots": spots,
           "rms_px": float(np.sqrt(np.mean(r ** 2))), "residual_px": per_frame,
           "pitch_std_deg": float(std[0]), "roll_std_deg": float(std[1])}
    if known:
        out["scale_m"] = float(np.exp(best.x[2 if fixed is None else 0]))
    return out


def _marker_floor(R, cam_h, K, dist, corners_px, heights=None) -> np.ndarray:
    """Floor xy (4, 2), camera above (0, 0) at ``cam_h``, of marker corners seen ``heights`` (m) above the floor."""
    heights = np.zeros(len(corners_px)) if heights is None else np.asarray(heights, float)
    rays = _normalised(K, dist, corners_px)
    g = np.stack([_ground_hit(R, np.array([0.0, 0.0, cam_h - hi]), r[None])[0][0] for r, hi in zip(rays, heights)])
    if not np.isfinite(g).all():
        raise CalibError("标尺角点不在地面上 / scale marker corners are not on the ground")
    return g


def _marker_side(g) -> tuple[float, float]:
    """Mean side of a square marker (sides and diagonals / sqrt 2) from its corners' floor points, max/min side."""
    c = g.mean(0)
    g = g[np.argsort(np.arctan2(*(g - c).T[::-1]))]  # any click order -> around the square
    sides = np.linalg.norm(g - np.roll(g, -1, 0), axis=1)
    diags = np.linalg.norm(g[:2] - g[2:], axis=1) / np.sqrt(2)
    return float(np.concatenate([sides, diags]).mean()), float(sides.max() / sides.min())


def _marker_height(R, cam_h, K, dist, corners_px, size_m, heights=None) -> tuple[float, float]:
    """The camera height at which the marker's side is ``size_m`` (fixed point: exact in one step for corners on the
    floor, a few for raised ones), and the marker's aspect."""
    for _ in range(8):
        side, aspect = _marker_side(_marker_floor(R, cam_h, K, dist, corners_px, heights))
        cam_h *= size_m / side
    return cam_h, aspect


# ---------------------------------------------------------------- the person's body heights (scale)

def _fit_robust(obs: list[PersonObs], K, dist, **kw) -> tuple[dict, list[PersonObs], list[str]]:
    """fit_points, then once more without the photos whose feet are far off the fit (a bad detection)."""
    fit = fit_points(obs, K, dist, **kw)
    bad = fit["residual_px"] > max(4 * np.median(fit["residual_px"]), 8.0)
    dropped = [o.name for o, b in zip(obs, bad) if b]
    if bad.any() and (~bad).sum() >= 6:
        obs = [o for o, b in zip(obs, bad) if not b]
        fit = fit_points(obs, K, dist, **kw)
    return fit, obs, dropped


def person_heights(obs: list[PersonObs], calib: CameraCalib) -> dict:
    """The person's body heights over the floor (m) under a known ground (``calib``: its up and camera height).

    Returns {heights_m: {level: m}, spread_m: {level: robust std over the photos}, photos_used, dropped, rms_px}."""
    if len(obs) < 6:
        raise CalibError(f"只在 {len(obs)} 张照片里看清了人和脚 / person and feet seen in only {len(obs)} photos (need 6)")
    up = calib.R.T @ np.array([0.0, 0.0, 1.0])
    fit, obs, dropped = _fit_robust(obs, calib.K, calib.dist, up_cam=up)
    s = calib.height - FOOT_POINT_M  # metres per unit (the unit: the camera over the foot-point plane)
    R, centre = calib.R, np.array([0.0, 0.0, s])
    spread = {}
    for lv in fit["levels"]:
        # Each photo's own height: where its pixel's ray passes closest to the vertical line at its spot.
        hs = []
        for o, g in zip(obs, fit["spots"] * s):
            if lv in o.body:
                d = R @ np.append(_normalised(calib.K, calib.dist, [o.body[lv]])[0], 1.0)
                hs.append(centre[2] + d[2] * float(g @ d[:2]) / float(d[:2] @ d[:2]) + FOOT_POINT_M)
        q1, q3 = np.percentile(hs, [25, 75])
        spread[lv] = round(float(q3 - q1) / 1.349, 4)
    return {"heights_m": {lv: round(float(v * s + FOOT_POINT_M), 4) for lv, v in fit["levels"].items()},
            "spread_m": spread, "photos_used": len(obs), "dropped": dropped, "rms_px": round(float(fit["rms_px"]), 3)}


def measure_person(snap_dir, calib, *, name: str, posture: str = "", shoes: str = "", note: str = "",
                   out=None) -> Path:
    """Measure a person's body heights from a snap dir of them under a known ground (``calib``, e.g. a chessboard's)
    and write ``person_<name>.yaml`` (default: next to camera.yaml), the person scale of ``fit_ground``."""
    snap_dir = Path(snap_dir).expanduser()
    meta = json.loads((snap_dir / "meta.json").read_text())
    cal = CameraCalib.load(calib)
    images = [im for im in meta.get("images", []) if im.get("position") != "empty"]
    m = person_heights(detect_people(snap_dir, images), cal)
    data = {"version": 1, "name": name, "created": dt.datetime.now().isoformat(timespec="seconds"),
            "heights_m": m["heights_m"], "spread_m": m["spread_m"],
            "measured": {"snap_dir": str(snap_dir), "source": meta.get("source"), "calib": str(calib),
                         "calib_scale": (cal.raw.get("scale") or {}).get("source"),
                         "camera_height_m": round(float(cal.height), 4), "photos_used": m["photos_used"],
                         "dropped": m["dropped"], "rms_px": m["rms_px"], "posture": posture, "shoes": shoes},
            "note": note}
    path = Path(out or PERSON_DIR / f"person_{name}.yaml")
    return write_atomic(path, yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def load_person(person, meta: dict | None = None) -> tuple[dict | None, str | None]:
    """The person file for ``person``: None / "off" (none), a path, or "auto" (meta.json's ``"person": NAME`` ->
    PERSON_DIR/person_NAME.yaml, else the only person_*.yaml there). Returns (profile with its "path", a warning)."""
    if person in (None, "off", ""):
        return None, None
    if person == "auto":
        name = (meta or {}).get("person")
        if name:
            path = PERSON_DIR / f"person_{name}.yaml"
        else:
            found = sorted(PERSON_DIR.glob("person_*.yaml"))
            if len(found) != 1:
                return None, None if not found else (
                    f"有 {len(found)} 个人的身高档案，没选（meta.json 写 person）/ {len(found)} person files, none chosen")
            path = found[0]
    else:
        path = Path(person).expanduser()
    if not path.is_file():
        raise CalibError(f"没有身高档案 / no person file: {path}")
    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or not isinstance(d.get("heights_m"), dict):
        raise CalibError(f"身高档案格式不对 / bad person file: {path}")
    return d | {"path": str(path)}, None


def _marker_check(R, cam_h, K, dist, marker: dict) -> dict:
    size = float(marker.get("size_m", 0.14))
    side, aspect = _marker_side(_marker_floor(R, cam_h, K, dist, marker["corners_px"], marker.get("corner_heights_m")))
    return {"side_m": round(side, 4), "ratio": round(side / size, 3), "aspect": round(aspect, 3)}


def _marker_warning(check: dict, size_m: float) -> str | None:
    if abs(check["ratio"] - 1) <= MARKER_TOLERANCE:
        return None
    return (f"标尺量出来 {check['side_m'] * 100:.1f} cm，不是 {size_m * 100:.0f} cm（差 {(check['ratio'] - 1) * 100:+.0f}%）："
            f"尺度没改，查一下标尺的角点、身高档案和鞋 / the marker measures {check['side_m'] * 100:.1f} cm, not "
            f"{size_m * 100:.0f} cm: the scale is kept; check its corners, the person file and the shoes")


# ---------------------------------------------------------------- the calibration file

def _load_intrinsics(path: Path | None) -> dict:
    path = Path(path or INTRINSICS_FILE)
    if not path.is_file():
        raise CalibError(f"没有内参文件 / no intrinsics file: {path}")
    d = yaml.safe_load(path.read_text())
    d["path"] = str(path)
    return d


def fit_ground(snap_dir, *, intrinsics=None, out=None, person="auto", person_pitch="off") -> Path:
    """Fit camera -> world from a snap dir and write the calibration file; returns its path. Raises CalibError.

    ``person``: the scale from that person's body heights (``load_person``; "auto": the site's person file when
    there is one; "off": the marker's, else the assumed height). ``person_pitch`` (experimental, default "off"):
    "on" (PERSON_LEVELS) or levels "hip,shoulder[,ear]": the person file's heights of those levels also fix the
    tilt with the feet (``fit_points(known_m=)``); one level alone adds nothing to the tilt."""
    snap_dir = Path(snap_dir).expanduser()
    try:
        meta = json.loads((snap_dir / "meta.json").read_text())
    except (OSError, ValueError) as e:
        raise CalibError(f"读不了 meta.json / cannot read meta.json: {e}") from e
    intr = _load_intrinsics(intrinsics)
    W, H = intr["image_wh"]
    images = [im for im in meta.get("images", []) if im.get("position") != "empty"]
    for im in images:
        if tuple(im.get("image_wh", (W, H))) != (W, H):
            raise CalibError(f"照片尺寸 {im['image_wh']} 和内参 {W}x{H} 不一致 / photo size differs from the intrinsics")
    profile, warning = load_person(person, meta)
    obs = detect_people(snap_dir, images)
    return fit_observations(obs, intr, meta, out=out, snap_dir=snap_dir, person=profile,
                            warnings={"person": warning} if warning else None, person_pitch=person_pitch)


def _pitch_levels(person_pitch) -> tuple[str, ...]:
    if person_pitch in (None, False, "off", ""):
        return ()
    if person_pitch in (True, "on"):
        return PERSON_LEVELS
    lv = tuple(person_pitch.split(",")) if isinstance(person_pitch, str) else tuple(person_pitch)
    if not set(lv) <= set(BODY_LEVELS):
        raise CalibError(f"person_pitch: {person_pitch!r} (off | on | {','.join(BODY_LEVELS)})")
    return lv


def fit_observations(obs: list[PersonObs], intr: dict, meta: dict, *, out=None, snap_dir=None,
                     person: dict | None = None, warnings: dict | None = None, person_pitch="off") -> Path:
    K, dist = np.asarray(intr["K"], float), np.asarray(intr["dist"], float)
    W, H = intr["image_wh"]
    warnings = dict(warnings or {})
    if len(obs) < 6:
        raise CalibError(f"只在 {len(obs)} 张照片里看清了人和脚 / person and feet seen in only {len(obs)} photos (need 6)")
    positions = {o.position for o in obs}
    feet_y = np.array([o.feet[:, 1].mean() for o in obs])
    if len(positions) < 3 or np.ptp(feet_y) < 0.08 * H:
        raise CalibError("站位不够分散（要有远有近）/ stations not spread enough (need near and far)")
    pitch_lv = _pitch_levels(person_pitch) if person is not None else ()
    obs_all = obs
    fit, obs, dropped = _fit_robust(obs, K, dist)
    R = world_from_up(fit["up_cam"])

    # Scale: metres per unit of the foot-point plane's distance (true floor FOOT_POINT_M below it).
    scale_info: dict
    marker = meta.get("scale_marker")
    if not (marker and len(marker.get("corners_px", [])) == 4):
        marker = None
    if person is not None:
        # The person's measured body heights (person_<name>.yaml): least squares over the levels, s * unit = metres.
        lv = [k for k in PERSON_LEVELS if k in fit["levels"] and k in person["heights_m"]]
        if not lv:
            raise CalibError("看不清髋和肩，用不了身高档案 / no hips or shoulders seen for the person scale")
        unit = np.array([fit["levels"][k] for k in lv])
        metres = np.array([float(person["heights_m"][k]) for k in lv]) - FOOT_POINT_M
        s = float(unit @ metres / (unit @ unit))
        by_level = metres / unit + FOOT_POINT_M  # the camera height each level alone gives
        scale_info = {"source": "person", "person": person.get("name"), "person_file": person.get("path"),
                      "levels": lv, "camera_height_by_level_m": {k: round(float(v), 4) for k, v in zip(lv, by_level)}}
        if np.ptp(by_level) > PERSON_AGREE * by_level.mean():
            warnings["person"] = (f"{'和'.join(lv)}给出的尺度差 {np.ptp(by_level) / by_level.mean() * 100:.0f}%：姿态或鞋和建档时"
                                  f"不一样？/ the levels' scales differ by {np.ptp(by_level) / by_level.mean() * 100:.0f}%: "
                                  "posture or shoes not as measured?")
        known = {k: float(person["heights_m"][k]) - FOOT_POINT_M for k in pitch_lv if k in person["heights_m"]}
        if len(known) >= 2:
            # Experimental: the person's heights fix the tilt with the feet (their ratio), and the scale with it.
            feet_only = {"pitch_down_deg": round(fit["pitch_deg"], 3), "roll_deg": round(fit["roll_deg"], 3),
                         "camera_height_m": round(s + FOOT_POINT_M, 4)}
            fit, obs, dropped = _fit_robust(obs_all, K, dist, known_m=known)
            R = world_from_up(fit["up_cam"])
            s = fit["scale_m"]
            scale_info |= {"pitch_from_levels": list(known), "feet_only": feet_only}
    elif marker is not None:
        # The marker lies on the floor, the camera s + c above it (c = FOOT_POINT_M); corners seen on its top
        # face are corner_heights_m above the floor.
        size = float(marker.get("size_m", 0.14))
        heights = marker.get("corner_heights_m")
        cam_h, aspect = _marker_height(R, 1.0, K, dist, marker["corners_px"], size, heights)
        s = cam_h - FOOT_POINT_M
        scale_info = {"source": "marker", "marker_size_m": size, "marker_px": np.asarray(marker["corners_px"]).tolist(),
                      "marker_aspect": round(aspect, 3)}
        if heights is not None:
            scale_info["marker_corner_heights_m"] = [float(v) for v in heights]
    else:
        if "shoulder" not in fit["levels"]:
            raise CalibError("看不清肩膀，也没有标尺 / no shoulders seen and no scale marker")
        s = (SHOULDER_OVER_HEIGHT * ASSUMED_HEIGHT_M - FOOT_POINT_M) / fit["levels"]["shoulder"]
        scale_info = {"source": "assumed_height", "person_height_m": ASSUMED_HEIGHT_M}
    if not np.isfinite(s) or s <= 0:
        raise CalibError("尺度无效 / invalid scale")
    cam_h = s + FOOT_POINT_M
    if "shoulder" in fit["levels"]:
        scale_info["person_height_est_m"] = round((fit["levels"]["shoulder"] * s + FOOT_POINT_M) / SHOULDER_OVER_HEIGHT, 3)
    if person is not None and marker is not None:
        # The marker only checks the person scale (and gives the origin).
        check = _marker_check(R, cam_h, K, dist, marker)
        scale_info["marker_check"] = check | {"marker_px": np.asarray(marker["corners_px"]).tolist()}
        if (w := _marker_warning(check, float(marker.get("size_m", 0.14)))) is not None:
            warnings["marker"] = w

    # Origin on the floor, in the frame with the camera above (0, 0).
    centre = np.array([0.0, 0.0, cam_h])
    origin_px = meta.get("origin_px")
    marker_origin = marker is not None and (meta.get("origin") == "marker" and scale_info["source"] == "marker"
                                            or person is not None)
    if origin_px is not None:
        o, ok = _ground_hit(R, centre, _normalised(K, dist, [origin_px]))
        if not ok.all():
            raise CalibError("原点不在地面上 / the origin is not on the ground")
        origin = o[0]
    elif marker_origin:
        origin = _marker_floor(R, cam_h, K, dist, marker["corners_px"], marker.get("corner_heights_m")).mean(0)
    else:
        spots = fit["spots"] * s  # unit spots on the foot-point plane -> metres (the floor right below them)
        mid = [i for i, ob in enumerate(obs) if ob.position == "centre"] or list(range(len(obs)))
        origin = spots[mid].mean(0)
    t = np.array([-origin[0], -origin[1], cam_h])
    data = {
        "version": 1,
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "image_wh": [int(W), int(H)],
        "K": np.asarray(K).tolist(),
        "dist": np.asarray(dist).ravel().tolist(),
        "R": R.tolist(),
        "t": t.tolist(),
        "camera_height_m": round(float(cam_h), 4),
        "pitch_down_deg": round(fit["pitch_deg"], 3),
        "roll_deg": round(fit["roll_deg"], 3),
        "origin_px": None if origin_px is None else [float(v) for v in origin_px],
        "origin": "clicked" if origin_px is not None else "marker" if marker_origin else "centre feet",
        "scale": scale_info,
        "fit": {
            "method": "feet",
            "snap_dir": None if snap_dir is None else str(snap_dir),
            "source": meta.get("source"),
            "intrinsics": {"path": intr.get("path"), "created": intr.get("created"), "rms_px": intr.get("rms_px")},
            "photos_used": len(obs),
            "dropped": dropped,
            "positions": sorted({o.position for o in obs}),
            "rms_px": round(fit["rms_px"], 3),
            "pitch_std_deg": round(fit["pitch_std_deg"], 3),
            "roll_std_deg": round(fit["roll_std_deg"], 3),
            "body_heights_m": {k: round(v * s + FOOT_POINT_M, 3) for k, v in fit["levels"].items()},
        },
    }
    if warnings:
        data["warnings"] = warnings  # kind -> bilingual message (the page shows them)
    return save(data, out or CAMERA_FILE)


def _load_raw(calib) -> tuple[Path, dict]:
    path = Path(calib or CAMERA_FILE)
    if not path.is_file():
        raise CalibError(f"还没有标定文件 / no calibration file yet: {path}")
    return path, yaml.safe_load(path.read_text())


def _full_px(cal: CameraCalib, px, image_wh) -> np.ndarray:
    """Pixels of an image of ``image_wh`` (None: the calibration's own resolution) -> the calibration's resolution,
    as ``CameraCalib.K_for`` scales (the same frame scaled, no crop; ValueError otherwise)."""
    px = np.asarray(px, float)
    if image_wh is None:
        return px
    w, h = (int(v) for v in image_wh)
    if w <= 0 or h <= 0:
        raise ValueError(f"image_wh: {image_wh!r}")
    cal.K_for((w, h))  # the aspect check
    W, H = cal.image_wh
    return px * [W / w, H / h]


def set_origin(origin_px, *, image_wh=None, calib=None) -> Path:
    """Move the world origin to the floor under the pixel ``origin_px`` of an image of ``image_wh`` (None: the
    calibration's full resolution)."""
    path, raw = _load_raw(calib)
    cal = CameraCalib.load(path)
    origin_px = _full_px(cal, origin_px, image_wh).reshape(2)
    o = cal.pixel_to_ground([origin_px])[0]
    if not np.isfinite(o).all():
        raise CalibError("原点不在地面上 / the origin is not on the ground")
    raw["t"] = (cal.t - [o[0], o[1], 0.0]).tolist()
    raw["origin_px"] = [float(v) for v in origin_px]
    return save(raw, path)


def set_scale(corners_px, size_m: float = 0.14, *, image_wh=None, heights=None, calib=None,
              force: bool = False) -> Path:
    """Rescale metres from a square marker of side ``size_m`` lying on the floor (four corners, pixels of an image
    of ``image_wh`` (None: the calibration's full resolution), seen ``heights`` (m, per corner; default 0) above the
    floor). A file with the person scale is only checked against the marker (``force``: rescaled all the same)."""
    path, raw = _load_raw(calib)
    cal = CameraCalib.load(path)
    corners_px = _full_px(cal, corners_px, image_wh).reshape(4, 2)
    sc = raw.get("scale", {})
    if sc.get("source") == "person" and not force:
        marker = {"corners_px": corners_px, "size_m": size_m, "corner_heights_m": heights}
        check = _marker_check(cal.R, cal.height, cal.K, cal.dist, marker)
        sc["marker_check"] = check | {"marker_px": np.asarray(corners_px, float).tolist()}
        warnings = {k: v for k, v in (raw.get("warnings") or {}).items() if k != "marker"}
        if (w := _marker_warning(check, size_m)) is not None:
            warnings["marker"] = w
        raw["warnings"] = warnings
        if not warnings:
            raw.pop("warnings")
        return save(raw, path)
    cam_h, aspect = _marker_height(cal.R, cal.height, cal.K, cal.dist, corners_px, size_m, heights)
    k = cam_h / cal.height  # every length scales with the camera height; the origin pixel stays put
    raw["t"] = (cal.t * k).tolist()
    raw["camera_height_m"] = round(cal.height * k, 4)
    if "person_height_est_m" in sc:
        sc["person_height_est_m"] = round(sc["person_height_est_m"] * k, 3)
    sc.update({"source": "marker", "marker_size_m": size_m, "marker_px": np.asarray(corners_px, float).tolist(),
               "marker_aspect": round(aspect, 3)})
    if heights is not None:
        sc["marker_corner_heights_m"] = [float(v) for v in heights]
    sc.pop("person_height_m", None)
    for key in ("person", "person_file", "levels", "camera_height_by_level_m", "marker_check"):
        sc.pop(key, None)
    raw.pop("warnings", None)  # the person scale's
    raw["scale"] = sc
    return save(raw, path)


def pixel_to_ground(uv, calib=None, image_wh=None) -> np.ndarray:
    """World xy (N, 2), metres, of the floor under pixels ``uv`` (NaN above the horizon)."""
    return CameraCalib.load(calib or CAMERA_FILE).pixel_to_ground(uv, image_wh)


def ground_to_pixel(xy, calib=None, image_wh=None) -> np.ndarray:
    """Pixels (N, 2) of world floor points ``xy`` (N, 2)."""
    return CameraCalib.load(calib or CAMERA_FILE).ground_to_pixel(xy, image_wh)


# ---------------------------------------------------------------- lab check: a chessboard on the floor

def board_ground(image_path, *, intrinsics=None, pattern=None, square_m=None, thickness_m: float = 0.0) -> dict:
    """Up direction and camera height from a chessboard lying flat on the floor (exact; lab only)."""
    import cv2

    from x2u.calib.intrinsics import PATTERN, SQUARE_M, board_points, find_corners

    intr = _load_intrinsics(intrinsics)
    K, dist = np.asarray(intr["K"], float), np.asarray(intr["dist"], float)
    pattern, square_m = pattern or PATTERN, square_m or SQUARE_M
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    c = find_corners(gray, pattern, scale=1.0)
    if c is None:
        raise CalibError("找不到棋盘格 / chessboard not found")
    ok, rvec, tvec = cv2.solvePnP(board_points(pattern, square_m), c, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    Rb = cv2.Rodrigues(rvec)[0]
    n = Rb[:, 2]  # board normal in the camera frame
    d = float(n @ tvec.ravel())  # signed distance camera -> board plane along n
    up = -n * np.sign(d)  # the normal pointing from the board toward the camera side is up
    p, r = pitch_roll_deg(world_from_up(up))
    return {"up_cam": up, "pitch_deg": p, "roll_deg": r, "camera_height_m": abs(d) + thickness_m}


def snap_board(device: str, out_dir: Path) -> Path | None:
    """Live view at full resolution with the detected chessboard; SPACE saves the frame (only with the board found),
    Q quits. Returns the saved image."""
    import cv2

    from x2u.calib.intrinsics import PATTERN, find_corners, open_camera

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = open_camera(device)
    win = "board on the floor: SPACE save, Q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 768)
    saved = None
    try:
        while saved is None:
            ok, frame = cap.read()
            if not ok:
                continue
            c = find_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), PATTERN, scale=1.0)
            show = frame.copy()
            if c is not None:
                cv2.drawChessboardCorners(show, PATTERN, c.reshape(-1, 1, 2), True)
            cv2.putText(show, "board OK - SPACE" if c is not None else "no board", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
            cv2.imshow(win, show)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and c is not None:
                saved = out_dir / f"board-{dt.datetime.now():%m%d-%H%M%S}.png"
                cv2.imwrite(str(saved), frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return saved


def compare(a_up, b_up) -> float:
    """Angle (deg) between two up directions."""
    return float(np.degrees(np.arccos(np.clip(np.dot(a_up, b_up) / np.linalg.norm(a_up) / np.linalg.norm(b_up), -1, 1))))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m x2u.calib.ground")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("snap_dir", type=Path)
    f.add_argument("--out", type=Path)
    f.add_argument("--person", default="auto", help="the scale's person file: auto | off | PATH (default: auto)")
    f.add_argument("--person-pitch", default="off",
                   help="experimental: the person file's heights also fix the tilt: off | on | hip,shoulder[,ear]")
    pp = sub.add_parser("person", help="measure a person's body heights under a known ground (person_NAME.yaml)")
    pp.add_argument("snap_dir", type=Path)
    pp.add_argument("--calib", type=Path, required=True, help="the known ground, e.g. a chessboard's camera.yaml")
    pp.add_argument("--name", required=True)
    pp.add_argument("--posture", default="")
    pp.add_argument("--shoes", default="")
    pp.add_argument("--note", default="")
    pp.add_argument("--out", type=Path)
    b = sub.add_parser("board")
    b.add_argument("image", type=Path, nargs="?", help="omit: take it now from the camera (live view, SPACE)")
    b.add_argument("--thickness-m", type=float, default=0.0)
    b.add_argument("--device", default="/dev/video0")
    b.add_argument("--out-dir", type=Path, default=Path.home() / "x2u_calib")
    for p in (f, b):
        p.add_argument("--intrinsics", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "person":
        path = measure_person(args.snap_dir, args.calib, name=args.name, posture=args.posture, shoes=args.shoes,
                              note=args.note, out=args.out)
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        print(f"{path}: " + ", ".join(f"{k} {v:.3f} m (+-{raw['spread_m'][k]:.3f})" for k, v in raw["heights_m"].items())
              + f" over {raw['measured']['photos_used']} photos")
        return
    if args.cmd == "fit":
        path = fit_ground(args.snap_dir, intrinsics=args.intrinsics, out=args.out, person=args.person,
                          person_pitch=args.person_pitch)
        raw = yaml.safe_load(path.read_text())
        print(f"{path}: pitch {raw['pitch_down_deg']:.2f} deg (+-{raw['fit']['pitch_std_deg']:.2f}), roll "
              f"{raw['roll_deg']:.2f} (+-{raw['fit']['roll_std_deg']:.2f}), height {raw['camera_height_m']:.3f} m "
              f"({raw['scale']['source']}), rms {raw['fit']['rms_px']:.1f} px over {raw['fit']['photos_used']} photos")
        for w in (raw.get("warnings") or {}).values():
            print("  ! " + w)
        return
    if args.image is None:
        args.image = snap_board(args.device, args.out_dir)
        if args.image is None:
            return
        print(f"saved {args.image}")
    g = board_ground(args.image, intrinsics=args.intrinsics, thickness_m=args.thickness_m)
    line = f"board: pitch {g['pitch_deg']:.2f} deg, roll {g['roll_deg']:.2f}, height {g['camera_height_m']:.3f} m"
    if CAMERA_FILE.is_file():
        cal = CameraCalib.load(CAMERA_FILE)
        up = cal.R.T @ np.array([0.0, 0.0, 1.0])
        line += f"; camera.yaml differs by {compare(up, g['up_cam']):.2f} deg, height {cal.height - g['camera_height_m']:+.3f} m"
    print(line)


if __name__ == "__main__":
    main()
