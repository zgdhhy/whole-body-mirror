"""``x2u-calib``: the site calibration's page and command line (F1-c; the steps are in ``x2u.calib.zone_calib``).

    x2u-calib [serve] [--source ros|webcam:N|video:PATH|none] [--port 8091] [--show http://127.0.0.1:8080]
    x2u-calib serve --deliver ros                # the page on another machine than the camera (F3-c)
    x2u-calib serve --snap DIR [--calib CAMERA_YAML]   # check a snap dir made elsewhere, no camera
    x2u-calib snap [--source ...]                # the 25 photos and the composite, prompts in the terminal
    x2u-calib pick SNAP_OR_IMAGE [--points ...]  # click the zone in a window (or give the numbers), check, write
    x2u-calib check [FILE]                       # the official check of a zone file

A process of its own: it reads the camera like the show does (with ``ros`` both run at once) and only writes files
(``calibration/actor_zone/actor_zone.yaml``, which the running show reads again by itself; through F2's
``x2u.calib.ground`` also ``calibration/camera/camera.yaml``, read when the show's bridge starts). ``--show``: its page's
zone state, for checking a lock on the live image. ``--snap DIR``: open that snap dir (from anywhere, e.g. one cut
from a video) as the page's ``opened`` snap; the page is never asked to delete it. ``--calib``: another camera.yaml
(read, fitted and rolled back in place of ``calibration/camera/camera.yaml``). The check on the composite: F2's ground as
a 0.5 m grid with the world axes, and a ``--pole-m`` pole standing at each person's feet (0: no poles).

``--deliver ros`` (F3-c): the page runs on another machine than the camera (``--source ros`` over DDS; no camera node
is started here). The files are still written here first (the page's state, backups and rollback are this
machine's); after each save, ground update and rollback the file also goes over ROS2 to ``x2u.calib.receiver`` on
the camera's machine (``ros2 launch x2u_show device.launch.py``), which writes it into the calibration dir its
compute end reads and answers with its sha256. No answer: the page says so, the files there stay as they were (``/api/deliver``
sends both again). ``--deliver off`` (the default): only the files here.

The page has no login and shows the camera: it listens on 127.0.0.1 unless told otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import sys
import threading
import time
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

from x2u.calib import zone_calib as zc
from x2u.zone.actor_zone_config import QUAD_CORNERS, ZoneConfigError, load_zone
from x2u.zone.tracker import DEFAULT_ZONE

STATIC = Path(__file__).resolve().parent / "static"
STATIC_TYPES = {"calib.html": "text/html; charset=utf-8", "calib.css": "text/css; charset=utf-8",
                "calib.js": "text/javascript; charset=utf-8"}
PORT = 8091  # the show page's link
SHOW_TIMEOUT_S = 0.5
MAX_BODY = 1 << 16
LOOPBACK = ("127.0.0.1", "localhost", "::1")
SNAP_IMAGES = ("composite.jpg", "empty.jpg")
OPENED = "opened"  # the snap name of --snap's dir
POLE_M = 1.7
DELIVER_SERVICE = "/x2u/calib/files"  # x2u.calib.receiver.SERVICE
DELIVER_FIND_S = 2.0  # the receiver not discovered in this time: it is not there
DELIVER_TIMEOUT_S = 10.0


class Camera:
    """The newest full-resolution frame of a source, reopened when it ends (a video: from its start)."""

    RETRY_S = 2.0

    def __init__(self, spec: str, capture: str = "1280x1024", autostart: bool = True):
        self.spec, self.capture, self.autostart = spec, capture, autostart
        self.frame = None  # x2u.live.sources.VideoFrame
        self.source = None  # the open one
        self.error: str | None = None
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="x2u-calib-camera", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        from x2u.live.sources import parse_source

        while not self._stop.is_set():
            source = self.source = None
            try:
                source = self.source = parse_source(self.spec, realtime=True, capture=self.capture, width=0,
                                                    autostart=self.autostart)
                if self._stop.is_set():  # closed while it opened
                    break
                for frame in source.frames():
                    self.frame, self.error = frame, None
                    if self._stop.is_set():
                        break
                else:
                    if not self.spec.startswith("video:"):
                        self.error = "相机没有画面了 / the camera stopped giving images"
            except Exception as e:  # no camera, taken by another process, no ROS ...: shown on the page
                self.error = f"打不开相机 / cannot open the camera: {e}"
            finally:
                if source is not None:
                    source.close()
            self._stop.wait(0.0 if self.error is None else self.RETRY_S)

    def grab(self):
        """(MJPG bytes | None, BGR image, age s) of the newest frame, or None."""
        f = self.frame
        return None if f is None else (f.jpeg, f.image_bgr, time.monotonic() - f.stamp_s)

    def jpeg(self) -> bytes | None:
        """The newest frame as JPEG; None when there is none newer than ``STALE_S``."""
        got = self.grab()
        if got is None or got[2] > zc.STALE_S:
            return None
        if got[0] is not None:
            return got[0]
        import cv2

        return cv2.imencode(".jpg", got[1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

    def status(self) -> dict:
        got = self.grab()
        if got is None:
            return {"source": self.spec, "ok": False, "error": self.error, "image_wh": None}
        h, w = got[1].shape[:2]
        return {"source": self.spec, "ok": got[2] <= zc.STALE_S, "error": self.error, "image_wh": [w, h]}

    def close(self) -> None:
        self._stop.set()
        if hasattr(self.source, "interrupt"):  # ros: not waiting for an image that may never come
            self.source.interrupt()
        self.thread.join(timeout=5.0)


class NoCamera:
    """``--source none``: only snap dirs."""

    spec = "none"

    def grab(self):
        return None

    def jpeg(self) -> None:
        return None

    def status(self) -> dict:
        return {"source": self.spec, "ok": False, "error": None, "image_wh": None}

    def close(self) -> None:
        pass


def open_camera(spec: str, capture: str = "1280x1024", autostart: bool = True):
    return NoCamera() if spec == "none" else Camera(spec, capture, autostart)


class RosDelivery:
    """``--deliver ros``: the files to x2u.calib.receiver (x2u_msgs/srv/CalibFiles) on the camera's machine."""

    def __init__(self, service: str = DELIVER_SERVICE, timeout_s: float = DELIVER_TIMEOUT_S):
        from x2u.camera.ros_env import import_rclpy

        rclpy = import_rclpy()
        from rclpy.executors import SingleThreadedExecutor
        from x2u_msgs.srv import CalibFiles

        self.to, self.timeout_s, self.CalibFiles = service, timeout_s, CalibFiles
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node("x2u_calib_deliver", context=self.context)
        self.client = self.node.create_client(CalibFiles, service)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, name="x2u-calib-deliver", daemon=True)
        self.thread.start()

    def _spin(self) -> None:
        try:
            self.executor.spin()
        except Exception:  # the context was shut down
            pass

    def send(self, texts: dict[str, str]) -> dict:
        """{name: text} -> the receiver's answer {ok, error, host, files: [{name, path, sha256, backup, changed}],
        applied}; ok False when it is not there or did not answer in time (then it wrote nothing)."""
        if not self.client.wait_for_service(timeout_sec=DELIVER_FIND_S):
            return {"ok": False, "error": f"没有接收端（相机那台机器上的 device.launch.py 开着吗？）/ no receiver ({self.to}): "
                                          "is device.launch.py running on the camera's machine?"}
        done = threading.Event()
        future = self.client.call_async(self.CalibFiles.Request(names=list(texts), texts=list(texts.values()),
                                                                sender=socket.gethostname()))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(self.timeout_s):
            future.cancel()
            return {"ok": False, "error": f"接收端 {self.timeout_s:g} s 没回答 / the receiver did not answer ({self.to})"}
        res = future.result()
        if not res.ok:
            return {"ok": False, "host": res.host, "error": res.error}
        files = [{"name": n, "path": p, "sha256": h, "backup": b or None, "changed": bool(c)}
                 for n, p, h, b, c in zip(texts, res.paths, res.sha256, res.backups, res.changed)]
        return {"ok": True, "host": res.host, "files": files, "applied": res.applied}

    def close(self) -> None:
        self.executor.shutdown(timeout_sec=1.0)
        self.thread.join(timeout=2.0)  # a spin thread still in rcl at exit aborts the process
        self.node.destroy_node()
        self.context.try_shutdown()


def snap_wh(d: Path) -> tuple[int, int] | None:
    """The size of a snap dir's photos (meta.json), None when it does not say."""
    for im in zc.read_meta(d).get("images", []):
        if im.get("image_wh"):
            return zc.image_size(im["image_wh"])
    return None


def scaled(points, wh, to):
    """Pixels ([u, v] or a list of them) of an image of ``wh`` -> of ``to``, the same picture scaled; None stays."""
    if points is None or tuple(wh) == tuple(to):
        return points
    sx, sy = to[0] / wh[0], to[1] / wh[1]
    if abs(sx - sy) > 0.01 * max(sx, sy):
        raise ValueError(f"图 {wh[0]}x{wh[1]} 不是 {to[0]}x{to[1]} 缩放来的 / not a scaled {to[0]}x{to[1]} image")
    return (np.asarray(points, float) * [sx, sy]).tolist()


class CalibApp:
    """What the page's requests do; every method returns JSON-able data or raises (the message is shown as is)."""

    def __init__(self, camera, *, root: Path = zc.CALIB_ROOT, zone_file: Path = DEFAULT_ZONE, calib_file=None,
                 show: str = "", fit=None, opened: Path | None = None, pole_m: float = POLE_M, deliver=None):
        from x2u.live.camera_calib import CAMERA_FILE

        self.camera, self.root, self.zone_file, self.show = camera, Path(root), Path(zone_file), show.rstrip("/")
        self.calib_file = Path(calib_file or CAMERA_FILE)
        self.opened = None if opened is None else Path(opened).expanduser().resolve()
        if self.opened is not None and not (self.opened / "meta.json").is_file():
            raise ValueError(f"不是照片目录（没有 meta.json）/ not a snap dir (no meta.json): {self.opened}")
        self.pole_m = pole_m
        self.fit = fit  # fit_ground (tests: a stand-in); None: F2's, imported when used (MediaPipe)
        self.deliver = deliver  # RosDelivery (tests: a stand-in); None: --deliver off
        self.delivered: dict | None = None  # the last delivery's answer
        self.session: zc.SnapSession | None = None
        self.lock = threading.Lock()  # one write (session, files, photos) at a time

    # ------------------------------------------------------------ state

    def state(self) -> dict:
        s = self.session
        return {"camera": self.camera.status(), "snap": None if s is None else s.status(),
                "plan": {"positions": list(zc.POSITIONS), "empty": zc.EMPTY_PHOTOS, "hold": zc.HOLD_PHOTOS,
                         "every_s": zc.EVERY_S, "move_s": zc.MOVE_S},
                "zone": zc.zone_dict(self.zone_file), "backups": zc.backups(self.zone_file),
                "ground_backups": zc.backups(self.calib_file), "ground": self.ground_state(),
                "snaps": self.snaps(), "root": str(self.root), "zone_file": str(self.zone_file),
                "calib_file": str(self.calib_file), "show": self.show,
                "opened": None if self.opened is None else OPENED, "pole_m": self.pole_m,
                "deliver": None if self.deliver is None else {"to": self.deliver.to, "last": self.delivered}}

    def snaps(self) -> list[dict]:
        out = zc.list_snaps(self.root)
        for s in out:
            s["deletable"] = True
        if self.opened is not None and self.opened.is_dir():
            out.insert(0, {"name": OPENED, "label": str(self.opened), "deletable": False,
                           "photos": len(list(self.opened.glob("snap_*.jpg"))),
                           "composite": (self.opened / "composite.jpg").is_file()})
        return out

    def snap_path(self, name: str) -> Path:
        """A snap name from the page: ``opened`` (--snap) or a snap dir under the root."""
        if name == OPENED and self.opened is not None:
            if not self.opened.is_dir():
                raise ValueError(f"照片目录不在了 / the snap dir is gone: {self.opened}")
            return self.opened
        return zc.snap_dir(name, self.root)

    def ground_state(self) -> dict | None:
        """camera.yaml's summary (None: no file), {"error"} when it cannot be read."""
        try:
            return zc.ground_summary(self.calib_file)
        except Exception as e:
            return {"error": str(e)}

    def zone_lock(self) -> dict:
        """The running show's zone state (its bridge's, see ZoneTracker.snapshot)."""
        if not self.show:
            return {"ok": False, "error": "没有给 --show / no --show"}
        try:
            with urllib.request.urlopen(self.show + "/api/state", timeout=SHOW_TIMEOUT_S) as r:
                zone = (json.load(r).get("bridge") or {}).get("zone")
        except (OSError, ValueError) as e:
            return {"ok": False, "error": f"show 没开 / the show is not running ({e})"}
        return {"ok": True, "zone": zone}

    # ------------------------------------------------------------ photos

    def snap_start(self) -> dict:
        with self.lock:
            if self.session is not None and self.session.state == "running":
                raise ValueError("正在拍 / already taking photos")
            if not self.camera.status()["ok"]:
                raise ValueError(self.camera.status()["error"] or "没有相机画面 / no camera image")
            self.session = zc.SnapSession(self.camera.grab, self.root, source=self.camera.spec)
            return self.session.status()

    def snap_cancel(self) -> dict:
        if self.session is None:
            raise ValueError("没有在拍 / not taking photos")
        self.session.cancel()
        return self.session.status()

    def compose(self, name: str) -> dict:
        """The snap's composite (made when there is none yet): its feet, image size, clicked points."""
        with self.lock:
            d = self._idle_snap(name)
            if not (d / "feet.json").is_file() or not (d / "composite.jpg").is_file():
                zc.composite(d)
            meta = zc.read_meta(d)
            return json.loads((d / "feet.json").read_text(encoding="utf-8")) | {
                "name": name, "origin_px": meta.get("origin_px"),
                "marker_px": (meta.get("scale_marker") or {}).get("corners_px")}

    def _idle_snap(self, name: str) -> Path:
        s = self.session
        if s is not None and s.state == "running" and s.dir.name == name:
            raise ValueError("还在拍 / still taking its photos")
        return self.snap_path(name)

    def delete(self, name: str) -> dict:
        with self.lock:
            self._idle_snap(name)
            if name == OPENED:
                raise ValueError("--snap 打开的目录不在这里删 / the --snap dir is not deleted here")
            zc.delete_snap(name, self.root)
        return {"deleted": name}

    # ------------------------------------------------------------ files

    def save(self, body: dict) -> dict:
        """The clicked zone -> actor_zone.yaml, then the ground (F2): fitted from the snap's photos, or (no snap) the
        existing camera.yaml's scale and origin moved to the clicked ones. A ground that fails is only reported; the
        zone stays saved. Photos are deleted when both succeeded (``delete_photos``). ``image_wh``: the clicked
        image's size (all points are its pixels); ``near_edge_margin_px`` absent: the zone file's own is kept."""
        name = body.get("snap")
        origin, marker = body.get("origin_px"), body.get("marker_px")
        margin = body.get("near_edge_margin_px")
        with self.lock:
            d = self._idle_snap(name) if name else None
            w, h = zc.image_size(body.get("image_wh"))
            note = f"{time.strftime('%Y-%m-%d %H:%M')} x2u-calib 对着 {name or '实时画面'}（{w}x{h}）画"
            if body.get("note"):
                note += "；" + str(body["note"])
            out = {"zone": zc.save_zone((w, h), body["crop_x"], body["quad"], note=note, path=self.zone_file,
                                        margin=None if margin is None else int(margin)),
                   "ground": None, "deleted": False}
            if d is not None or origin is not None or marker is not None:
                out["ground"] = self._ground(d, origin, marker, (w, h))
            if d is not None and out["ground"]["ok"] and body.get("delete_photos", True) and name != OPENED:
                zc.delete_snap(name, self.root)
                out["deleted"] = True
            return out | self._deliver(["zone"] + ["camera"] * bool(out["ground"] and out["ground"]["ok"]))

    def ground(self, body: dict) -> dict:
        """The ground alone (again): as in ``save``, the zone file untouched; ``image_wh`` needed with points."""
        with self.lock:
            name = body.get("snap")
            origin, marker = body.get("origin_px"), body.get("marker_px")
            wh = None if origin is None and marker is None else zc.image_size(body.get("image_wh"))
            out = self._ground(self._idle_snap(name) if name else None, origin, marker, wh)
            return out | (self._deliver(["camera"]) if out["ok"] else {})

    def _ground(self, d: Path | None, origin, marker, image_wh) -> dict:
        """``origin``, ``marker``: pixels of an image of ``image_wh`` (the snap's photos or the live frame, maybe
        smaller than camera.yaml's resolution): scaled to the snap's photos, or by set_origin / set_scale."""
        backup = zc.backup_file(self.calib_file)
        try:
            if d is not None:
                to = snap_wh(d)
                if image_wh is not None and to is not None:
                    origin, marker = scaled(origin, image_wh, to), scaled(marker, image_wh, to)
                zc.set_meta_points(d, origin_px=origin, marker_px=marker)
                fit = self.fit
                if fit is None:
                    from x2u.calib.ground import fit_ground as fit
                fit(d, out=self.calib_file)
            else:
                from x2u.calib.ground import set_origin, set_scale

                if marker is not None:
                    set_scale(marker, zc.MARKER_SIZE_M, image_wh=image_wh, calib=self.calib_file)
                if origin is not None:
                    set_origin(origin, image_wh=image_wh, calib=self.calib_file)
        except Exception as e:  # CalibError is bilingual already; the zone is saved either way
            if backup is not None:  # nothing half done (the scale without the origin)
                os.replace(self.calib_file.with_name(backup), self.calib_file)
            return {"ok": False, "error": str(e) or type(e).__name__}
        return {"ok": True, "backup": backup, "summary": self.ground_state()}

    def rollback(self, body: dict) -> dict:
        with self.lock:
            if body.get("file") == "ground":
                from x2u.live.camera_calib import CameraCalib

                return zc.rollback(body.get("name"), self.calib_file, CameraCalib.load) | self._deliver(["camera"])
            return zc.rollback(body.get("name"), self.zone_file) | self._deliver(["zone"])

    def deliver_again(self) -> dict:
        """Both files (those there are) to the receiver again, e.g. after it was down."""
        if self.deliver is None:
            raise ValueError("没开 --deliver / --deliver is off")
        with self.lock:
            names = [n for n, p in (("zone", self.zone_file), ("camera", self.calib_file)) if p.is_file()]
            if not names:
                raise ValueError("还没有文件 / no files yet")
            return self._deliver(names)

    def _deliver(self, names: list[str]) -> dict:
        """{"delivery": the receiver's answer, each file also with its sha256 here and whether they ``match``}; {} with
        --deliver off."""
        if self.deliver is None:
            return {}
        data = {n: {"zone": self.zone_file, "camera": self.calib_file}[n].read_bytes() for n in names}
        try:
            got = self.deliver.send({n: b.decode("utf-8") for n, b in data.items()})
        except Exception as e:  # the files here are saved either way
            got = {"ok": False, "error": f"没发出去 / not sent: {e or type(e).__name__}"}
        for f in got.get("files", []):
            f["local_sha256"] = hashlib.sha256(data[f["name"]]).hexdigest()
            f["match"] = f["local_sha256"] == f["sha256"]
        self.delivered = got | {"to": self.deliver.to, "names": names, "at": time.strftime("%H:%M:%S")}
        return {"delivery": self.delivered}

    def grid(self) -> dict | None:
        return zc.ground_grid(self.calib_file)

    def poles(self, body: dict) -> dict | None:
        """The check poles at the given foot pixels (an image of ``image_wh``); None without a ground or poles."""
        if not self.pole_m:
            return None
        feet = body.get("feet") or []
        if len(feet) > 1000:
            raise ValueError("too many feet")
        return zc.ground_poles(feet, zc.image_size(body.get("image_wh")), self.calib_file, self.pole_m)

    def close(self) -> None:
        if self.session is not None:
            self.session.cancel()
        self.camera.close()
        if self.deliver is not None:
            self.deliver.close()


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: CalibServer

    def log_message(self, *args) -> None:
        pass

    def _send(self, body: bytes, kind: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: int = 200) -> None:
        self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _fail(self, status: int, message: str) -> None:
        self.close_connection = True  # a body may be left unread
        self._json({"error": message}, status)

    def _guarded(self, work) -> None:
        try:
            if not self.server.host_allowed(self.headers.get("Host", "")):
                self._fail(HTTPStatus.FORBIDDEN, "unknown host")
                return
            work()
        except (BrokenPipeError, ConnectionResetError):  # the page went away
            self.close_connection = True
        except (ValueError, KeyError, TypeError, IndexError, OSError) as e:  # ZoneConfigError is a ValueError
            self._fail(HTTPStatus.BAD_REQUEST, str(e) if not isinstance(e, KeyError) else f"missing {e}")
        except Exception as e:  # anything else: still an answer, not a dropped connection
            self._fail(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(e).__name__}: {e}")

    def do_GET(self) -> None:
        self._guarded(self._get)

    def do_POST(self) -> None:
        self._guarded(self._post)

    def _get(self) -> None:
        app, path = self.server.app, unquote(urlsplit(self.path).path)
        parts = path.strip("/").split("/")
        if path == "/":
            path = "/calib.html"
        if path[1:] in STATIC_TYPES:
            self._send((STATIC / path[1:]).read_bytes(), STATIC_TYPES[path[1:]])
        elif path == "/api/state":
            self._json(app.state())
        elif path == "/api/frame.jpg":
            jpeg = app.camera.jpeg()
            if jpeg is None:
                self._fail(HTTPStatus.SERVICE_UNAVAILABLE, "没有相机画面 / no camera image")
            else:
                self._send(jpeg, "image/jpeg")
        elif path == "/api/lock":
            self._json(app.zone_lock())
        elif path == "/api/grid":
            self._json(app.grid())
        elif len(parts) == 4 and parts[:2] == ["api", "snap"] and parts[3] in SNAP_IMAGES:
            self._send((app.snap_path(parts[2]) / parts[3]).read_bytes(), "image/jpeg")
        else:
            self._fail(HTTPStatus.NOT_FOUND, "not found")

    def _post(self) -> None:
        # JSON only: a page of another origin cannot send it without asking first (no CORS headers here)
        if self.headers.get_content_type() != "application/json":
            self._fail(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "application/json only")
            return
        if self.headers.get("Content-Length") is None:  # chunked or none: not read (rfile.read(-1) waits for EOF)
            self._fail(HTTPStatus.LENGTH_REQUIRED, "Content-Length needed")
            return
        length = int(self.headers["Content-Length"])
        if length < 0:
            self._fail(HTTPStatus.BAD_REQUEST, "bad Content-Length")
            return
        if length > MAX_BODY:
            self._fail(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "too large")
            return
        body = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(body, dict):
            raise ValueError("an object is needed")
        app, path = self.server.app, urlsplit(self.path).path
        routes = {"/api/snap/start": lambda: app.snap_start(), "/api/snap/cancel": lambda: app.snap_cancel(),
                  "/api/compose": lambda: app.compose(str(body["name"])), "/api/save": lambda: app.save(body),
                  "/api/ground": lambda: app.ground(body), "/api/rollback": lambda: app.rollback(body),
                  "/api/delete": lambda: app.delete(str(body["name"])), "/api/poles": lambda: app.poles(body),
                  "/api/deliver": lambda: app.deliver_again()}
        if path not in routes:
            self._fail(HTTPStatus.NOT_FOUND, "not found")
            return
        self._json(routes[path]())


class CalibServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, app: CalibApp, host: str = "127.0.0.1", port: int = PORT):
        self.app, self.host = app, host
        super().__init__((host, port), Handler)

    def host_allowed(self, host: str) -> bool:
        """On a loopback address only loopback names (no DNS rebinding); elsewhere any."""
        return self.host not in LOOPBACK or host.rsplit(":", 1)[0].strip("[]") in LOOPBACK


def serve(args) -> int:
    source = args.source or ("none" if args.snap else "ros")
    if source.startswith("ros") or args.deliver == "ros":
        from x2u.camera.ros_env import ensure_ros

        ensure_ros()
    deliver = None
    if args.deliver == "ros":
        try:
            deliver = RosDelivery(args.deliver_service, args.deliver_timeout)
        except ImportError as e:
            print(f"[x2u.calib] x2u_msgs not importable ({e}): source ~/.cache/x2u/ros2/install/setup.bash "
                  "(x2motion/ros2/build.sh)", file=sys.stderr)
            return 1
    try:  # delivering: the camera is on the receiver's machine, no camera node is started here
        app = CalibApp(open_camera(source, args.capture, autostart=deliver is None), root=args.root,
                       zone_file=args.zone_file, calib_file=args.calib, show=args.show, opened=args.snap,
                       pole_m=args.pole_m, deliver=deliver)
    except ValueError as e:
        if deliver is not None:
            deliver.close()
        print(f"[x2u.calib] {e}", file=sys.stderr)
        return 1
    try:
        server = CalibServer(app, args.host, args.port)
    except OSError as e:
        app.close()
        print(f"[x2u.calib] 端口 {args.port} 用不了 / cannot listen on it: {e}", file=sys.stderr)
        return 1
    print(f"[x2u.calib] http://{args.host}:{server.server_address[1]}/  (source {source}"
          + (f", snap {app.opened}" if app.opened else "") + (f", deliver to {deliver.to}" if deliver else "") + ")",
          file=sys.stderr, flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # under launch Ctrl-C comes twice (the group, then launch)
        server.server_close()
        app.close()
    return 0


# ---------------------------------------------------------------- command line

PROMPTS = {"empty": "保持空场，把标尺零件平放在地上（靠近镜头）/ keep the floor empty, the marker flat on it",
           "near_left": "站到【近左角】/ stand at NEAR LEFT", "near_right": "站到【近右角】/ stand at NEAR RIGHT",
           "far_right": "站到【远右角】/ stand at FAR RIGHT", "far_left": "站到【远左角】/ stand at FAR LEFT",
           "centre": "站到【中间】/ stand at the CENTRE"}


def snap(args) -> int:
    source = args.source or "ros"
    if source == "none":
        print("拍照要相机 / taking photos needs a camera", file=sys.stderr)
        return 1
    if source.startswith("ros"):
        from x2u.camera.ros_env import ensure_ros

        ensure_ros()
    camera = Camera(source, args.capture)
    try:
        end = time.monotonic() + 20.0
        while not camera.status()["ok"] and time.monotonic() < end:
            time.sleep(0.1)
        if not camera.status()["ok"]:
            print(camera.status()["error"] or "没有相机画面 / no camera image", file=sys.stderr)
            return 1
        session = zc.SnapSession(camera.grab, args.root, source=source, every_s=args.every, move_s=args.move)
        shown = None
        while session.thread.is_alive():
            st = session.status()
            if st["position"] != shown and st["position"] is not None:
                shown = st["position"]
                print(f"\n{PROMPTS[shown]}", flush=True)
            print(f"\r  {st['taken']}/{st['count']}  {st['due_in_s'] or 0:4.1f} s ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n停了，照片留着 / stopped, the photos stay")
        return 1
    finally:
        camera.close()
    print(f"\n{session.dir}")
    if session.state != "done":
        print(session.error or session.state, file=sys.stderr)
        return 1
    for f in zc.composite(session.dir)["feet"]:
        print(f"  {f['file']} {f['position']:>10}  {'没看到人 / nobody' if f['foot'] is None else f['foot']}")
    print(f"下一步 / next: x2u-calib pick {session.dir}")
    return 0


def pick_image(target: Path) -> Path:
    target = target.expanduser()
    return target / "composite.jpg" if target.is_dir() else target


def pick(args) -> int:
    """1113's zone_click: 2 clicks for the lines, 4 for the corners (u undo, r reset, s / Enter save, q quit)."""
    import cv2

    path = pick_image(args.image)
    img = cv2.imread(str(path))
    if img is None:
        print(f"读不了图 / cannot read: {path}", file=sys.stderr)
        return 1
    h, w = img.shape[:2]
    note = f"{time.strftime('%Y-%m-%d %H:%M')} x2u-calib pick 对着 {path.parent.name}/{path.name}（{w}x{h}）画"
    if args.note:
        note += "；" + args.note

    def write(pts) -> bool:
        try:
            got = zc.save_zone((w, h), (pts[0][0], pts[1][0]), pts[2:6], margin=args.margin, note=note, path=args.out)
        except ZoneConfigError as e:
            print(f"校验不过，没写 / check failed, not written: {e}")
            return False
        print(f"已写 / written: {got['path']}" + (f"（备份 / backup {got['backup']}）" if got["backup"] else ""))
        return True

    if args.points:
        v = [float(t) for t in args.points.split(",")]
        if len(v) != 10:
            print(f"--points 要 10 个数 / needs 10 numbers: {len(v)}", file=sys.stderr)
            return 1
        return 0 if write([(v[0], 0), (v[1], 0)] + [(v[i], v[i + 1]) for i in range(2, 10, 2)]) else 1

    steps = ["crop left x", "crop right x", *QUAD_CORNERS]
    s = min(1.0, 1280 / w, 900 / h)
    base = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    pts: list[tuple[float, float]] = []

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 6:
            pts.append((min(max(x / s, 0), w - 1), min(max(y / s, 0), h - 1)))

    win, msg = "x2u-calib pick", ""
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = base.copy()
        for x, _ in pts[:2]:
            cv2.line(view, (round(x * s), 0), (round(x * s), view.shape[0]), (0, 220, 255), 2)
        quad = [(round(x * s), round(y * s)) for x, y in pts[2:6]]
        if len(quad) > 1:
            cv2.polylines(view, [np.array(quad, np.int32)], len(quad) == 4, (0, 255, 0), 2)
        for p in quad:
            cv2.circle(view, p, 5, (0, 0, 255), -1)
        text = [f"next: {steps[len(pts)] if len(pts) < 6 else 'done: s/Enter save'}   u undo  r reset  s save  q quit", msg]
        for i, t in enumerate(text):
            for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
                cv2.putText(view, t, (10, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick, cv2.LINE_AA)
        cv2.imshow(win, view)
        k = cv2.waitKey(30) & 0xFF
        if k in (ord("q"), 27):
            print("退出，没写 / quit, not written")
            return 1
        if k == ord("u") and pts:
            pts.pop()
        elif k == ord("r"):
            pts.clear()
        elif k in (ord("s"), 13, 10):
            if len(pts) < 6:
                msg = f"need 6 clicks, have {len(pts)}"
            elif write(pts):
                cv2.destroyAllWindows()
                return 0
            else:
                msg = "check FAILED, see the terminal"


def check(args) -> int:
    try:
        z = load_zone(args.file)
    except ZoneConfigError as e:
        print(f"不合格 / FAILED: {e}")
        return 1
    print(f"合格 / OK: {args.file}\n  image_size {z.image_size}  crop_x {z.crop_x}\n  floor_quad {z.floor_quad}\n"
          f"  note {z.note}\n  sha256 {z.sha256}")
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "serve")
    parser = argparse.ArgumentParser(prog="x2u-calib", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cam = argparse.ArgumentParser(add_help=False)
    cam.add_argument("--source", default=None,
                     help="ros[:TOPIC] | webcam[:N|:DEVICE] | video:PATH | none (default ros; with --snap none)")
    cam.add_argument("--capture", default="1280x1024", help="webcam: the MJPG mode")
    cam.add_argument("--root", type=Path, default=zc.CALIB_ROOT, help="where the snap dirs go (faces: not in git)")
    p = sub.add_parser("serve", parents=[cam], help="the page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=PORT)
    p.add_argument("--show", default="http://127.0.0.1:8080", help="the show's page, for its zone state ('': none)")
    p.add_argument("--zone-file", type=Path, default=DEFAULT_ZONE)
    p.add_argument("--snap", type=Path, default=None, help="open this snap dir (meta.json v1) on the page")
    p.add_argument("--calib", type=Path, default=None,
                   help="the camera.yaml to check and fit (default: calibration/camera/camera.yaml)")
    p.add_argument("--pole-m", type=float, default=POLE_M, help="the check poles' height on the composite (0: none)")
    p.add_argument("--deliver", choices=("off", "ros"), default="off",
                   help="ros: also send each saved / rolled-back file to x2u.calib.receiver on the camera's machine")
    p.add_argument("--deliver-service", default=DELIVER_SERVICE)
    p.add_argument("--deliver-timeout", type=float, default=DELIVER_TIMEOUT_S, help="seconds")
    p.set_defaults(run=serve)
    p = sub.add_parser("snap", parents=[cam], help="take the photos")
    p.add_argument("--every", type=float, default=zc.EVERY_S)
    p.add_argument("--move", type=float, default=zc.MOVE_S)
    p.set_defaults(run=snap)
    p = sub.add_parser("pick", help="click the zone in a window")
    p.add_argument("image", type=Path, help="a snap dir (its composite.jpg) or an image")
    p.add_argument("--out", type=Path, default=DEFAULT_ZONE)
    p.add_argument("--points", default="", help="L,R,x1,y1,x2,y2,x3,y3,x4,y4 (near left, near right, far right, far left)")
    p.add_argument("--margin", type=int, default=None,
                   help=f"near_edge_margin_px (default: the existing file's, else {zc.DEFAULT_NEAR_EDGE_MARGIN_PX})")
    p.add_argument("--note", default="")
    p.set_defaults(run=pick)
    p = sub.add_parser("check", help="check a zone file")
    p.add_argument("file", type=Path, nargs="?", default=DEFAULT_ZONE)
    p.set_defaults(run=check)
    args = parser.parse_args(argv)
    signal.signal(signal.SIGTERM, _interrupt)  # like Ctrl-C: the camera node started for us ends too
    return args.run(args)


def _interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    sys.exit(main())
