"""Camera intrinsics (Zhang's method, OpenCV) at the camera's full resolution, once per camera.

``capture`` opens the camera at full resolution (MJPG 1280x1024) and shows the live view with the
detected chessboard. A view is kept automatically when the board is found, held still and posed
unlike the views kept so far; SPACE keeps one by hand, Q finishes. ``solve`` calibrates on the
kept views, drops views whose reprojection error is far above the rest and writes
``calibration/camera/intrinsics.yaml``. The runtime scales K to its own (downscaled) image size.

    python -m x2u.calib.intrinsics capture [--device /dev/video0] [--out DIR]
    python -m x2u.calib.intrinsics solve DIR [--intrinsics calibration/camera/intrinsics.yaml]

The default board is <person>'s: 12 x 9 squares of 80 mm, i.e. 11 x 8 inner corners.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import time
from pathlib import Path

import numpy as np
import yaml

from x2u.calib.files import write_atomic
from x2u.core.config import CALIB_DIR

PATTERN = (11, 8)  # inner corners (columns, rows)
SQUARE_M = 0.080
CAPTURE_WH = (1280, 1024)
INTRINSICS_FILE = CALIB_DIR / "camera" / "intrinsics.yaml"


def find_corners(gray: np.ndarray, pattern=PATTERN, scale: float = 0.5):
    """Sub-pixel chessboard corners (N, 2) in ``gray``'s pixels, or None. Detected on a downscaled
    copy (fast enough for a live view), then refined at full resolution."""
    import cv2

    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCorners(small, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH
                                      | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    c = (c / scale).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), crit)
    return c.reshape(-1, 2)


def board_points(pattern=PATTERN, square_m: float = SQUARE_M) -> np.ndarray:
    cols, rows = pattern
    g = np.zeros((rows * cols, 3), np.float32)
    g[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    return g


def _pose_key(c: np.ndarray, wh) -> np.ndarray:
    """Where the board is, how big and how foreshortened: centre, the four outer corners (normalised)."""
    cols, rows = PATTERN
    quad = c[[0, cols - 1, -1, -cols]] / np.asarray(wh, float)
    return np.concatenate([quad.mean(0), (quad - quad.mean(0)).ravel()])


def open_camera(device: str, wh=CAPTURE_WH):
    import cv2

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, wh[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, wh[1])
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {device}")
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != tuple(wh):
        cap.release()
        raise RuntimeError(f"{device} opened at {got}, not {wh}")
    return cap


def next_view(out: Path) -> int:
    """The index of the next view in ``out``: after the highest one there (views deleted by hand leave gaps)."""
    found = [int(m.group(1)) for p in out.glob("view_*") if (m := re.match(r"view_(\d+)(?:_corners\.npy|\.png)$", p.name))]
    return max(found, default=-1) + 1


def capture(device: str, out: Path, target: int = 30, still_px: float = 1.5, novel: float = 0.06) -> Path:
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    cap = open_camera(device)
    keys: list[np.ndarray] = []
    cover = np.zeros((8, 10), np.int32)  # corner coverage of the image, for the operator

    def add(c, w, h):
        keys.append(_pose_key(c, (w, h)))
        gx = np.clip((c[:, 0] / w * cover.shape[1]).astype(int), 0, cover.shape[1] - 1)
        gy = np.clip((c[:, 1] / h * cover.shape[0]).astype(int), 0, cover.shape[0] - 1)
        np.add.at(cover, (gy, gx), 1)

    for p in sorted(out.glob("view_*_corners.npy")):  # an existing directory: add views to it
        add(np.load(p), *CAPTURE_WH)
    target += len(keys)
    last = None
    flash = 0.0
    win = "intrinsics: SPACE keep, Q finish"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 768)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            c = find_corners(gray)
            still = c is not None and last is not None and len(last) == len(c) and \
                float(np.abs(c - last).max()) < still_px
            last = c
            key = cv2.waitKey(1) & 0xFF
            far = c is not None and (not keys or min(np.abs(_pose_key(c, (w, h)) - k).max() for k in keys) > novel)
            if c is not None and ((still and far) or key == ord(" ")):
                i = next_view(out)
                cv2.imwrite(str(out / f"view_{i:03d}.png"), frame)
                np.save(out / f"view_{i:03d}_corners.npy", c)
                add(c, w, h)
                flash = time.monotonic()
                print(f"kept view {len(keys)}/{target}", flush=True)
            show = frame.copy()
            ch, cw = h / cover.shape[0], w / cover.shape[1]
            for (gy, gx), n in np.ndenumerate(cover):  # uncovered cells red, covered green
                col = (0, 160, 0) if n else (0, 0, 200)
                cv2.rectangle(show, (int(gx * cw), int(gy * ch)), (int((gx + 1) * cw) - 1, int((gy + 1) * ch) - 1), col, 1)
            if c is not None:
                cv2.drawChessboardCorners(show, PATTERN, c.reshape(-1, 1, 2), True)
            if time.monotonic() - flash < 0.3:
                show[:] = 255 - show
            msg = f"{len(keys)}/{target}  " + ("board OK" if c is not None else "no board") + \
                ("  hold still" if c is not None and not still else "") + ("  move/tilt to a new pose" if c is not None and still and not far else "")
            cv2.putText(show, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
            cv2.imshow(win, show)
            if key == ord("q") or len(keys) >= target:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    (out / "capture.json").write_text(json.dumps({"device": device, "image_wh": [w, h], "pattern": PATTERN,
                                                  "square_m": SQUARE_M, "views": len(keys)}, indent=2))
    return out


def solve(views_dir: Path, out: Path = INTRINSICS_FILE, max_ratio: float = 3.0) -> dict:
    """Calibrate on the kept views; iteratively drop views above ``max_ratio`` x the median error."""
    import cv2

    meta = json.loads((views_dir / "capture.json").read_text())
    wh = tuple(meta["image_wh"])
    pattern, square = tuple(meta["pattern"]), float(meta["square_m"])
    names = sorted(p.name[:-len("_corners.npy")] for p in views_dir.glob("view_*_corners.npy"))
    corners = {n: np.load(views_dir / f"{n}_corners.npy").astype(np.float32).reshape(-1, 1, 2) for n in names}
    obj = board_points(pattern, square)
    keep, dropped = list(names), []
    while True:
        if len(keep) < 8:
            raise RuntimeError(f"only {len(keep)} usable views; need >= 8")
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera([obj] * len(keep), [corners[n] for n in keep], wh, None, None)
        err = []
        for n, r, t in zip(keep, rvecs, tvecs):
            proj, _ = cv2.projectPoints(obj, r, t, K, dist)
            err.append(float(np.sqrt(np.mean(np.sum((proj - corners[n]) ** 2, -1)))))
        err = np.array(err)
        worst = int(np.argmax(err))
        if err[worst] <= max_ratio * np.median(err):
            break
        dropped.append(keep.pop(worst))
    fx, fy = K[0, 0], K[1, 1]
    result = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "image_wh": list(wh),
        "K": K.tolist(),
        "dist": dist.ravel().tolist(),  # OpenCV k1 k2 p1 p2 k3
        "rms_px": float(rms),
        "hfov_deg": float(np.degrees(2 * np.arctan(wh[0] / 2 / fx))),
        "vfov_deg": float(np.degrees(2 * np.arctan(wh[1] / 2 / fy))),
        "views": len(keep), "dropped": dropped,
        "pattern": list(pattern), "square_m": square, "source": str(views_dir),
    }
    write_atomic(out, yaml.safe_dump(result, sort_keys=False))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="python -m x2u.calib.intrinsics")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--device", default="/dev/video0")
    c.add_argument("--out", type=Path)
    c.add_argument("--target", type=int, default=30)
    c.add_argument("--no-solve", action="store_true")
    s = sub.add_parser("solve")
    s.add_argument("dir", type=Path)
    for p in (c, s):
        p.add_argument("--intrinsics", type=Path, default=INTRINSICS_FILE)
    args = ap.parse_args(argv)
    if args.cmd == "capture":
        out = args.out or Path.home() / "x2u_calib" / f"intrinsics-{dt.datetime.now():%m%d-%H%M%S}"
        views = capture(args.device, out, args.target)
        if args.no_solve:
            return
    else:
        views = args.dir
    r = solve(views, args.intrinsics)
    print(f"rms {r['rms_px']:.3f} px over {r['views']} views (dropped {r['dropped']}); "
          f"f {r['K'][0][0]:.1f}/{r['K'][1][1]:.1f}, c {r['K'][0][2]:.1f}/{r['K'][1][2]:.1f}, "
          f"hfov {r['hfov_deg']:.1f} deg; dist {np.round(r['dist'], 4).tolist()} -> {args.intrinsics}")


if __name__ == "__main__":
    main()
