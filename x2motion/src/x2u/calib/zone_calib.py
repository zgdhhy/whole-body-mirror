"""The standing zone's calibration (F1-c): photos -> composite -> clicks -> ``actor_zone.yaml``; the page and the
command line are ``x2u.calib.app`` (``x2u-calib``).

The method is 1113's field kit (IB_Robot 1113_agi ``scripts/x2_actor_zone``: snap.py, zone_composite.py,
zone_click.py, zone_common.py, field_calib.sh):

1. photos, one every 3 s: 5 of the empty floor (the 14 cm H-shaped scale marker lying on it, near the camera), then
   4 with a person standing at each of the zone's corners and at its centre (``plan``; 25 in all, full resolution,
   the camera's own MJPG bytes);
2. the composite (``composite``): the empty photos' median is the background, each other photo's difference from it
   is the person, drawn half transparent, and the lowest part of it their feet;
3. on it: the left and right lines (crop_x, only x), the floor corners near_left, near_right, far_right, far_left,
   then for F2 the scale marker's four corners and the world origin (both optional);
4. ``save_zone``: the official check (``x2u.zone.actor_zone_config.load_zone``), the old file kept as
   ``actor_zone.yaml.bak-<YYYYMMDD-HHMMSS>``, the new one in its place; the runtime (``x2u.zone.tracker``) reloads it
   (the same bytes again: nothing written, no reload).

A snap dir (``~/x2u_calib/snap-<MMDD-HHMMSS>/``; never in git, the photos show faces: delete it when done) is also
F2's input (``x2u.calib.ground.fit_ground``). ``meta.json`` v1 (agreed with F2, 2026-11-23)::

    {"version": 1, "source": str, "created": local ISO 8601,
     "origin_px": [u, v],                                         # absent until clicked
     "scale_marker": {"corners_px": [[u, v] x 4], "size_m": 0.14},  # absent until clicked
     "images": [{"file": "snap_000.jpg", "position": "empty" | "near_left" | "near_right" | "far_right" |
                 "far_left" | "centre", "image_wh": [1280, 1024], "t": unix s}, ...]}

All pixels are the full-resolution photo's.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np

from x2u.calib.files import commit, stage, write_atomic
from x2u.zone.actor_zone_config import (DEFAULT_NEAR_EDGE_MARGIN_PX, MIN_NEAR_EDGE_MARGIN_PX, QUAD_CORNERS,
                                        ZoneConfigError, load_zone)
from x2u.zone.tracker import DEFAULT_ZONE

CALIB_ROOT = Path("~/x2u_calib").expanduser()
POSITIONS = ("empty", "near_left", "near_right", "far_right", "far_left", "centre")
EMPTY_PHOTOS, HOLD_PHOTOS = 5, 4
EVERY_S = 3.0  # between two photos at the same position (1113)
MOVE_S = 6.0  # before the first photo of a position: time to walk there (and, first, to leave the picture)
MARKER_SIZE_M = 0.14
STALE_S = 1.0  # a camera image older than this is no image
# zone_composite.py's defaults
DIFF_THRESHOLD = 45
MIN_PERSON_PX = 3000
FOOT_BAND_PX = 30


def stamp() -> str:
    return time.strftime("%m%d-%H%M%S")


BACKUP_NAME = re.compile(r"\.bak-(?:(\d{8})|\d{4})-(\d{6})(?:-(\d+))?$")  # bak-YYYYMMDD-HHMMSS[-n]; old: bak-MMDD-..


def plan(empty: int = EMPTY_PHOTOS, hold: int = HOLD_PHOTOS) -> list[str]:
    """The position of every photo, in order."""
    return ["empty"] * empty + [p for p in POSITIONS[1:] for _ in range(hold)]


# ---------------------------------------------------------------- photos

def read_meta(snap_dir: Path) -> dict:
    return json.loads((Path(snap_dir) / "meta.json").read_text(encoding="utf-8"))


def write_meta(snap_dir: Path, meta: dict) -> None:
    write_atomic(Path(snap_dir) / "meta.json", json.dumps(meta, ensure_ascii=False, indent=1))


class SnapSession:
    """Takes a snap dir's photos in a thread. ``grab()`` -> (MJPG bytes | None, BGR image, age in s) of the
    camera's newest full frame, or None."""

    def __init__(self, grab: Callable, root: Path = CALIB_ROOT, *, source: str = "", empty: int = EMPTY_PHOTOS,
                 hold: int = HOLD_PHOTOS, every_s: float = EVERY_S, move_s: float = MOVE_S):
        self.grab, self.source = grab, source
        self.plan = plan(empty, hold)
        self.every_s, self.move_s = every_s, move_s
        root.mkdir(parents=True, exist_ok=True)
        name = "snap-" + stamp()
        while (root / name).exists():
            time.sleep(0.2)
            name = "snap-" + stamp()
        self.dir = root / name
        self.dir.mkdir()
        self.meta = {"version": 1, "source": source, "created": dt.datetime.now().isoformat(timespec="seconds"),
                     "images": []}
        write_meta(self.dir, self.meta)
        self.state = "running"  # running | done | cancelled | error
        self.error: str | None = None
        self.taken = 0
        self.due = time.monotonic() + move_s
        self._cancel = threading.Event()
        self.thread = threading.Thread(target=self._run, name="x2u-calib-snap", daemon=True)
        self.thread.start()

    def cancel(self) -> None:
        self._cancel.set()

    def status(self) -> dict:
        i = self.taken
        pos = self.plan[i] if i < len(self.plan) else None
        return {"name": self.dir.name, "state": self.state, "error": self.error, "taken": i, "count": len(self.plan),
                "position": pos, "first_of_position": pos is not None and (i == 0 or self.plan[i - 1] != pos),
                "due_in_s": max(0.0, self.due - time.monotonic()) if self.state == "running" else None}

    def _run(self) -> None:
        try:
            for i, pos in enumerate(self.plan):
                if i:
                    self.due = time.monotonic() + (self.every_s if pos == self.plan[i - 1] else self.move_s)
                if self._cancel.wait(max(0.0, self.due - time.monotonic())):
                    self.state = "cancelled"
                    return
                frame = self.grab()
                if frame is None or frame[2] > STALE_S:
                    raise RuntimeError("没有相机画面 / no camera image")
                jpeg, image, _ = frame
                self._save(i, pos, jpeg, image)
                self.taken = i + 1
            self.state = "done"
        except Exception as e:  # shown on the page
            self.error, self.state = str(e), "error"

    def _save(self, i: int, pos: str, jpeg: bytes | None, image: np.ndarray) -> None:
        import cv2

        name = f"snap_{i:03d}.jpg"
        if jpeg is None:  # a source without the camera's bytes: re-encode (quality 95, as agreed with F2)
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        (self.dir / name).write_bytes(jpeg)
        h, w = image.shape[:2]
        self.meta["images"].append({"file": name, "position": pos, "image_wh": [int(w), int(h)],
                                    "t": round(time.time(), 3)})
        write_meta(self.dir, self.meta)


def composite(snap_dir: Path, *, threshold: int = DIFF_THRESHOLD, min_px: int = MIN_PERSON_PX) -> dict:
    """1113's zone_composite on a snap dir: writes ``empty.jpg`` (the background) and ``composite.jpg`` (the people
    on it, half transparent); returns {"image_wh", "feet": [{"file", "position", "foot": [x, y] | None, "pixels"}]}
    (also ``feet.json``). Raises ValueError when there is nothing to compose."""
    import cv2

    snap_dir = Path(snap_dir)
    images = read_meta(snap_dir).get("images", [])
    photos = [(im, cv2.imread(str(snap_dir / im["file"]))) for im in images]
    photos = [(im, img) for im, img in photos if img is not None]
    empty = [img for im, img in photos if im.get("position") == "empty"]
    if not empty:
        raise ValueError("没有空场照片 / no photo of the empty floor")
    if len({img.shape for _, img in photos}) != 1:
        raise ValueError("照片尺寸不一样 / the photos differ in size")
    background = np.median(np.stack(empty), axis=0).astype(np.uint8)
    out = background.copy()
    kernel = np.ones((5, 5), np.uint8)
    feet = []
    for im, img in photos:
        if im.get("position") == "empty":
            continue
        diff = cv2.absdiff(img, background).max(axis=2) > threshold
        mask = cv2.morphologyEx(diff.astype(np.uint8), cv2.MORPH_OPEN, kernel).astype(bool)
        pixels = int(mask.sum())
        foot = None
        if pixels >= min_px:
            ys, xs = np.nonzero(mask)
            foot_y = float(np.percentile(ys, 99.5))
            foot = [int(round(float(np.median(xs[ys > foot_y - FOOT_BAND_PX])))), int(round(foot_y))]
            out[mask] = (0.5 * out[mask] + 0.5 * img[mask]).astype(np.uint8)
        feet.append({"file": im["file"], "position": im.get("position", ""), "foot": foot, "pixels": pixels})
    cv2.imwrite(str(snap_dir / "empty.jpg"), background, [cv2.IMWRITE_JPEG_QUALITY, 92])
    cv2.imwrite(str(snap_dir / "composite.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
    h, w = background.shape[:2]
    result = {"image_wh": [int(w), int(h)], "feet": feet}
    (snap_dir / "feet.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


def set_meta_points(snap_dir: Path, *, origin_px=None, marker_px=None, marker_size_m: float = MARKER_SIZE_M) -> None:
    """The clicked origin and scale marker into ``meta.json`` (F2's fit_ground reads them); None leaves a key out.
    Points as they were stay as they were, with any more keys F2 put next to them (``corner_heights_m``)."""
    meta = read_meta(snap_dir)
    same = lambda a, b: a is not None and b is not None and np.shape(a) == np.shape(b) and np.allclose(a, b, atol=0.01)  # noqa: E731
    if not same(meta.get("origin_px"), origin_px):
        meta.pop("origin_px", None)
        if origin_px is not None:
            meta["origin_px"] = [float(v) for v in origin_px]
    if not same((meta.get("scale_marker") or {}).get("corners_px"), marker_px):
        meta.pop("scale_marker", None)
        if marker_px is not None:
            meta["scale_marker"] = {"corners_px": [[float(u), float(v)] for u, v in marker_px],
                                    "size_m": marker_size_m}
    write_meta(snap_dir, meta)


def list_snaps(root: Path = CALIB_ROOT) -> list[dict]:
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.glob("snap-*"), reverse=True):
        if d.is_dir():
            out.append({"name": d.name, "photos": len(list(d.glob("snap_*.jpg"))),
                        "composite": (d / "composite.jpg").is_file()})
    return out


def image_size(image_wh) -> tuple[int, int]:
    """``[w, h]`` from the page: two positive whole numbers, else ValueError."""
    try:
        w, h = image_wh
        wh = int(w), int(h)
    except (TypeError, ValueError):
        raise ValueError(f"image_wh: [w, h] 两个正整数 / two positive integers, not {image_wh!r}") from None
    if min(wh) <= 0 or wh != (w, h):
        raise ValueError(f"image_wh: [w, h] 两个正整数 / two positive integers, not {image_wh!r}")
    return wh


def snap_dir(name: str, root: Path = CALIB_ROOT) -> Path:
    """The snap dir ``name`` under ``root``; ValueError for anything else (the page sends names)."""
    d = (root / name).resolve()
    if d.parent != root.resolve() or not d.name.startswith("snap-") or not d.is_dir():
        raise ValueError(f"没有这个照片目录 / no such snap dir: {name}")
    return d


def delete_snap(name: str, root: Path = CALIB_ROOT) -> None:
    shutil.rmtree(snap_dir(name, root))


# ---------------------------------------------------------------- the zone file

def zone_yaml(w: int, h: int, crop_x, quad, margin: int = DEFAULT_NEAR_EDGE_MARGIN_PX, note: str = "") -> str:
    """1113's zone_common.zone_yaml: the design's key order and comments."""
    left, right = crop_x
    q = [[int(round(x)), int(round(y))] for x, y in quad]
    return (
        "version: 1\n"
        "# 画区域时用的图像尺寸。运行时帧尺寸不同，就按比例缩放，并 warn 一次。\n"
        f"image_size: [{int(w)}, {int(h)}]\n"
        "# 画面带：框整个落在这个区间外面的人，完全不管。\n"
        f"crop_x: [{int(round(left))}, {int(round(right))}]\n"
        "# 地面区域：图上 4 个脚的位置，顺序固定。\n"
        "#   近左、近右、远右、远左（近 = 靠机器人 = 图上偏下）\n"
        "floor_quad:\n"
        + "".join(f"  - [{x}, {y}]   # {name}\n" for name, (x, y) in zip(QUAD_CORNERS, q, strict=True))
        + "# 可选，默认 30，最小 16。近边两个点离画面底至少这么多 px。\n"
        f"near_edge_margin_px: {int(margin)}\n"
        "# 谁、什么时候、对着哪张图画的\n"
        f"note: {json.dumps(note, ensure_ascii=False)}\n"
    )


def zone_dict(path: Path = DEFAULT_ZONE) -> dict | None:
    """The zone file for the page: None when there is none, {"error"} when it does not pass the check."""
    if not Path(path).is_file():
        return None
    try:
        z = load_zone(path)
    except ZoneConfigError as e:
        return {"error": str(e)}
    return {"image_size": list(z.image_size), "crop_x": list(z.crop_x), "floor_quad": [list(p) for p in z.floor_quad],
            "near_edge_margin_px": z.near_edge_margin_px, "note": z.note, "sha256": z.sha256,
            "mtime": Path(path).stat().st_mtime}


def _install(text: str, path: Path, check: Callable = load_zone) -> dict:
    """Check ``text`` with the runtime's own loader, back the old file up, put the new one in place (atomic). The
    same bytes as the file there: nothing written, no backup (``changed`` False; its mtime stays, no reload)."""
    path = Path(path)
    data = text.encode("utf-8")
    out = {"path": str(path), "backup": None, "sha256": hashlib.sha256(data).hexdigest(), "changed": False}
    if path.is_file() and path.read_bytes() == data:
        return out
    tmp = stage(path, data)
    try:
        check(tmp)
    except Exception as e:
        tmp.unlink()
        if isinstance(e, ZoneConfigError):
            raise ZoneConfigError(str(e).replace(str(tmp), path.name)) from None
        raise ValueError(f"{path.name}: {e}") from e
    out["backup"] = backup_file(path)
    commit(tmp, path)
    return out | {"changed": True}


def backup_file(path: Path) -> str | None:
    """Copy ``path`` to ``<name>.bak-<YYYYMMDD-HHMMSS>`` next to it; the copy's name (None: nothing to copy)."""
    path = Path(path)
    if not path.is_file():
        return None
    at = time.strftime("%Y%m%d-%H%M%S")
    backup, n = path.with_name(f"{path.name}.bak-{at}"), 2
    while backup.exists():  # two saves within a second
        backup, n = path.with_name(f"{path.name}.bak-{at}-{n}"), n + 1
    shutil.copy2(path, backup)
    return backup.name


def _backup_key(p: Path) -> tuple:
    """Oldest first: the dated names by their date; the old ones (bak-MMDD-HHMMSS, no year) before them, by mtime
    (copy2 keeps the backed-up version's own, so they still sort over a new year)."""
    m = BACKUP_NAME.search(p.name)
    n = int(m.group(3) or 1) if m else 0
    if m and m.group(1):
        return 1, m.group(1) + m.group(2), n, p.name
    return 0, p.stat().st_mtime_ns, n, p.name


def existing_margin(path: Path, image_wh) -> int:
    """The zone file's ``near_edge_margin_px`` (scaled to an image of ``image_wh`` when it was drawn on another
    size), the default without a readable one."""
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        margin = float(raw["near_edge_margin_px"])
        old_h = float(raw["image_size"][1])
    except (OSError, ValueError, TypeError, KeyError, IndexError, yaml.YAMLError):
        return DEFAULT_NEAR_EDGE_MARGIN_PX
    if old_h > 0 and int(image_wh[1]) != old_h:
        margin = max(MIN_NEAR_EDGE_MARGIN_PX, margin * int(image_wh[1]) / old_h)
    return int(round(margin))


def save_zone(image_wh, crop_x, quad, *, margin: int | None = None, note: str = "", path: Path = DEFAULT_ZONE) -> dict:
    """Write the clicked zone (full-resolution pixels; the lines in either order). ``margin`` None: the existing
    file's (``existing_margin``). Raises ZoneConfigError (the field) and leaves the old file alone when the check
    fails."""
    left, right = sorted(float(x) for x in crop_x)
    if margin is None:
        margin = existing_margin(path, image_wh)
    text = zone_yaml(image_wh[0], image_wh[1], (left, right), quad, margin, note)
    return _install(text, path)


def backups(path: Path = DEFAULT_ZONE) -> list[str]:
    """The file's backups, newest first."""
    path = Path(path)
    return [p.name for p in sorted(path.parent.glob(f"{path.name}.bak-*"), key=_backup_key, reverse=True)]


def rollback(name: str | None = None, path: Path = DEFAULT_ZONE, check: Callable = load_zone) -> dict:
    """Put a backup (default: the newest) back; the current file becomes a backup itself."""
    path = Path(path)
    names = backups(path)
    if not names:
        raise ValueError("没有备份 / no backup")
    name = name or names[0]
    if name not in names:
        raise ValueError(f"没有这个备份 / no such backup: {name}")
    return _install((path.parent / name).read_text(encoding="utf-8"), path, check) | {"restored": name}


# ---------------------------------------------------------------- the ground (F2's file), for checking by eye

def load_calib(path: Path):
    """F2's CameraCalib; ValueError for a file that cannot be read as one (bad YAML, keys missing)."""
    import yaml

    from x2u.live.camera_calib import CameraCalib

    try:
        return CameraCalib.load(path)
    except (yaml.YAMLError, KeyError, TypeError, IndexError, AttributeError) as e:
        raise ValueError(f"{Path(path).name} 读不了 / cannot be read: {type(e).__name__}: {e}") from e


def ground_summary(calib=None) -> dict | None:
    """The numbers of F2's camera.yaml for the page; None without one."""
    from x2u.live.camera_calib import CAMERA_FILE

    path = Path(calib or CAMERA_FILE)
    if not path.is_file():
        return None
    raw = load_calib(path).raw
    fit = raw.get("fit") or {}
    return {"created": raw.get("created"), "pitch_down_deg": raw.get("pitch_down_deg"),
            "roll_deg": raw.get("roll_deg"), "camera_height_m": raw.get("camera_height_m"),
            "scale": (raw.get("scale") or {}).get("source"), "person": (raw.get("scale") or {}).get("person"),
            "warnings": list((raw.get("warnings") or {}).values()), "rms_px": fit.get("rms_px"),
            "photos_used": fit.get("photos_used"), "mtime": path.stat().st_mtime}


def world_to_pixel(cal, points, image_wh=None) -> np.ndarray:
    """Pixels (N, 2) of world points (N, 3) through F2's CameraCalib (its R, t, distortion); NaN behind the camera."""
    pw = np.asarray(points, float).reshape(-1, 3)
    pc = (pw - cal.t) @ cal.R  # R.T @ (p - t), as CameraCalib.ground_to_pixel
    out = np.full((len(pw), 2), np.nan)
    front = pc[:, 2] > 1e-6
    if front.any():
        out[front] = cal.project(pc[front], image_wh)
    return out


def _polyline(uv, wh) -> list:
    """Pixels for the page: None where a point is behind the camera or far off the image."""
    w, h = wh
    ok = np.isfinite(uv).all(1) & (uv[:, 0] > -w) & (uv[:, 0] < 2 * w) & (uv[:, 1] > -h) & (uv[:, 1] < 2 * h)
    return [[round(float(u), 1), round(float(v), 1)] if k else None for (u, v), k in zip(uv, ok)]


def ground_grid(calib=None, extent_m: float = 3.0, step_m: float = 0.5, sample_m: float = 0.1,
                axis_m: float = 0.5) -> dict | None:
    """F2's camera.yaml drawn back on the image: a ``step_m`` grid around the origin (polylines of pixels, None
    where a point is behind the camera or far off the image), the origin's pixel and ``axis_m`` of the world's +x,
    +y and +z; None without a calibration file."""
    from x2u.live.camera_calib import CAMERA_FILE

    path = Path(calib or CAMERA_FILE)
    if not path.is_file():
        return None
    cal = load_calib(path)
    wh = cal.image_wh
    ticks = np.arange(-extent_m, extent_m + 1e-9, step_m)
    run = np.arange(-extent_m, extent_m + 1e-9, sample_m)
    axis = np.linspace(0.0, axis_m, 6)

    def polyline(xy):
        return _polyline(cal.ground_to_pixel(xy), wh)

    lines = [polyline(np.column_stack([np.full_like(run, t), run])) for t in ticks]
    lines += [polyline(np.column_stack([run, np.full_like(run, t)])) for t in ticks]
    origin = cal.ground_to_pixel([[0.0, 0.0]])[0]
    zero = np.zeros_like(axis)
    return {"image_wh": [int(wh[0]), int(wh[1])], "step_m": step_m, "lines": lines,
            "origin_px": [float(v) for v in origin] if np.isfinite(origin).all() else None,
            "x_axis_px": polyline(np.column_stack([axis, zero])), "y_axis_px": polyline(np.column_stack([zero, axis])),
            "z_axis_px": _polyline(world_to_pixel(cal, np.column_stack([zero, zero, axis])), wh)}


def ground_poles(feet_px, image_wh, calib=None, height_m: float = 1.7, samples: int = 9) -> dict | None:
    """For checking the ground by eye: a vertical pole of ``height_m`` standing where each foot pixel (an image of
    ``image_wh``) meets the ground, drawn back on that image; a person standing there should fill it from their feet
    to their head when the ground (pitch, roll, height) is right. None without a calibration file; a foot above the
    horizon gets ``line`` None."""
    from x2u.live.camera_calib import CAMERA_FILE

    path = Path(calib or CAMERA_FILE)
    if not path.is_file():
        return None
    cal = load_calib(path)
    wh = image_size(image_wh)
    feet = np.asarray(feet_px, float).reshape(-1, 2)
    xy = cal.pixel_to_ground(feet, wh) if len(feet) else np.zeros((0, 2))
    z = np.linspace(0.0, height_m, samples)
    poles = []
    for foot, g in zip(feet, xy):
        ok = np.isfinite(g).all()
        line = _polyline(world_to_pixel(cal, np.column_stack([np.full_like(z, g[0]), np.full_like(z, g[1]), z]), wh),
                         wh) if ok else None
        poles.append({"foot_px": [float(v) for v in foot], "ground_xy": [round(float(v), 3) for v in g] if ok else None,
                      "line": line})
    return {"image_wh": list(wh), "height_m": height_m, "poles": poles}
