"""The calibration page's parts (F1-c): photos, composite, the zone file, the ground grid, the server."""

import http.client
import json
import os
import shutil
import signal
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

cv2 = pytest.importorskip("cv2")

from x2u.calib import app as calib_app  # noqa: E402
from x2u.calib import zone_calib as zc  # noqa: E402
from x2u.live.camera_calib import save, world_from_up  # noqa: E402
from x2u.zone.actor_zone_config import ZoneConfigError, load_zone  # noqa: E402

W, H = 1280, 1024
CROP = (100, 1180)
QUAD = [(300, 950), (980, 950), (880, 700), (400, 700)]
FEET = {"near_left": (350, 940), "near_right": (930, 940), "far_right": (860, 710), "far_left": (420, 710),
        "centre": (640, 820)}


def floor(rng):
    return np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)


def person(img, foot, height=400):
    x, y = foot
    out = img.copy()
    cv2.rectangle(out, (x - 50, y - height), (x + 50, y), (20, 20, 220), -1)
    return out


def photo(position, rng):
    img = floor(rng)
    return img if position == "empty" else person(img, FEET[position])


def make_snap(root: Path, name="snap-1123-120000") -> Path:
    rng = np.random.default_rng(0)
    d = root / name
    d.mkdir(parents=True)
    images = []
    for i, pos in enumerate(zc.plan(3, 1)):
        cv2.imwrite(str(d / f"snap_{i:03d}.jpg"), photo(pos, rng), [cv2.IMWRITE_JPEG_QUALITY, 95])
        images.append({"file": f"snap_{i:03d}.jpg", "position": pos, "image_wh": [W, H], "t": 0.0})
    zc.write_meta(d, {"version": 1, "source": "test", "created": "2026-11-23T12:00:00", "images": images})
    return d


def make_camera(path: Path) -> Path:
    pitch = np.radians(20.0)
    up = np.array([0.0, -np.cos(pitch), -np.sin(pitch)])  # camera frame: x right, y down, z forward
    K = [[900.0, 0.0, W / 2], [0.0, 900.0, H / 2], [0.0, 0.0, 1.0]]
    data = {"version": 1, "created": "2026-11-23T12:00:00", "image_wh": [W, H], "K": K, "dist": [0.0] * 5,
            "R": world_from_up(up).tolist(), "t": [2.5, 0.0, 1.3], "camera_height_m": 1.3, "pitch_down_deg": 20.0,
            "roll_deg": 0.0, "scale": {"source": "assumed_height"}, "fit": {"rms_px": 1.5}}
    path.parent.mkdir(parents=True, exist_ok=True)
    return save(data, path)


# ---------------------------------------------------------------- photos

def wait(session):
    session.thread.join(10)
    assert not session.thread.is_alive()


def test_composite_finds_the_feet(tmp_path):
    d = make_snap(tmp_path)
    got = zc.composite(d)
    assert got["image_wh"] == [W, H]
    for f in got["feet"]:
        assert np.allclose(f["foot"], FEET[f["position"]], atol=6), f
    empty, comp = cv2.imread(str(d / "empty.jpg")), cv2.imread(str(d / "composite.jpg"))
    x, y = FEET["near_left"]
    assert abs(int(empty[y - 100, x, 2]) - 120) < 12  # nobody in the background
    assert 160 < comp[y - 100, x, 2] < 180  # half the person, half the floor
    assert json.loads((d / "feet.json").read_text()) == got


# ---------------------------------------------------------------- the zone file

def test_save_backup_rollback(tmp_path):
    path = tmp_path / "actor_zone.yaml"
    got = zc.save_zone((W, H), CROP[::-1], QUAD, note='站"点"', path=path)  # lines clicked right to left
    assert got["backup"] is None
    z = load_zone(path)
    assert tuple(z.crop_x) == CROP and [tuple(p) for p in z.floor_quad] == QUAD and z.note == '站"点"'
    assert zc.zone_dict(path)["sha256"] == got["sha256"] == z.sha256
    first = path.read_bytes()
    second = zc.save_zone((W, H), (120, 1100), QUAD, path=path)
    third = zc.save_zone((W, H), (130, 1100), QUAD, path=path)  # the same second: another name
    assert len({second["backup"], third["backup"]}) == 2 and (path.parent / second["backup"]).read_bytes() == first
    got = zc.rollback(second["backup"], path)
    assert path.read_bytes() == first and got["restored"] == second["backup"]
    assert load_zone(path.parent / got["backup"]).crop_x[0] == 130  # the replaced file is kept too
    with pytest.raises(ValueError):
        zc.rollback("actor_zone.yaml", path)


def test_a_bad_zone_leaves_the_file_alone(tmp_path):
    path = tmp_path / "actor_zone.yaml"
    zc.save_zone((W, H), CROP, QUAD, path=path)
    before = path.read_bytes()
    low = [(300, 1020), (980, 1020), *QUAD[2:]]  # the near edge at the image's bottom
    with pytest.raises(ZoneConfigError) as e:
        zc.save_zone((W, H), CROP, low, path=path)
    assert ".new" not in str(e.value)
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["actor_zone.yaml"]


def test_the_yaml_is_1113s(tmp_path):
    text = zc.zone_yaml(W, H, CROP, QUAD, note="n")
    assert list(yaml.safe_load(text)) == ["version", "image_size", "crop_x", "floor_quad", "near_edge_margin_px", "note"]
    assert "  - [300, 950]   # near_left\n" in text


# ---------------------------------------------------------------- the ground

# ---------------------------------------------------------------- the server

class FakeCamera:
    spec = "test"

    def __init__(self):
        self.image = np.full((H, W, 3), 100, np.uint8)

    def grab(self):
        return None, self.image, 0.0

    def jpeg(self):
        return cv2.imencode(".jpg", self.image)[1].tobytes()

    def status(self):
        return {"source": self.spec, "ok": True, "error": None, "image_wh": [W, H]}

    def close(self):
        pass


@pytest.fixture
def served(tmp_path):
    fits = []

    def fit(d, out):
        fits.append(zc.read_meta(d))
        if fit.error:
            raise RuntimeError(fit.error)
        make_camera(out)

    fit.error = ""
    app = calib_app.CalibApp(FakeCamera(), root=tmp_path / "calib", zone_file=tmp_path / "z" / "actor_zone.yaml",
                             calib_file=tmp_path / "c" / "camera.yaml", fit=fit)
    server = calib_app.CalibServer(app, port=0)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    server.fit, server.fits = fit, fits
    yield server
    server.shutdown()
    server.server_close()


def call(server, path, body=None, headers=None):
    url = f"http://127.0.0.1:{server.server_address[1]}{path}"
    data = None if body is None else json.dumps(body).encode()
    h = {"Content-Type": "application/json"} if body is not None else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, h | (headers or {})), timeout=10) as r:
            raw, kind, status = r.read(), r.headers["Content-Type"], r.status
    except urllib.error.HTTPError as e:
        raw, kind, status = e.read(), e.headers["Content-Type"], e.code
    return status, json.loads(raw) if kind.startswith("application/json") else raw


def click(**more):
    return {"image_wh": [W, H], "crop_x": CROP, "quad": QUAD, "marker_px": None, "origin_px": None, **more}


def test_server_save_fits_then_deletes_the_photos(served):
    d = make_snap(served.app.root)
    status, got = call(served, "/api/compose", {"name": d.name})
    assert status == 200 and len(got["feet"]) == 5 and got["origin_px"] is None
    assert call(served, f"/api/snap/{d.name}/composite.jpg")[1][:2] == b"\xff\xd8"
    assert call(served, f"/api/snap/{d.name}/snap_000.jpg")[0] == 404  # only the two pictures
    marker = [[600, 900], [640, 900], [640, 930], [600, 930]]

    served.fit.error = "拟合不了 / cannot fit"  # the zone is saved, the photos stay
    status, got = call(served, "/api/save", click(snap=d.name, marker_px=marker, origin_px=[640, 820]))
    assert status == 200 and got["ground"] == {"ok": False, "error": served.fit.error} and not got["deleted"]
    assert d.is_dir() and load_zone(served.app.zone_file).crop_x[0] == CROP[0]
    assert served.fits[0]["scale_marker"]["corners_px"] == marker and served.fits[0]["origin_px"] == [640, 820]
    assert call(served, "/api/compose", {"name": d.name})[1]["marker_px"] == marker

    served.fit.error = ""
    status, got = call(served, "/api/save", click(snap=d.name, delete_photos=False, note="2"))
    assert got["ground"]["ok"] and not got["deleted"] and d.is_dir() and "scale_marker" not in served.fits[1]
    status, got = call(served, "/api/save", click(snap=d.name, note="3"))
    assert got["deleted"] and not d.exists()
    st = call(served, "/api/state")[1]
    assert d.name in st["zone"]["note"] and st["ground"]["pitch_down_deg"] == 20.0 and len(st["backups"]) == 2
    assert len(st["ground_backups"]) == 1 and len(call(served, "/api/grid")[1]["lines"]) == 26

    assert call(served, "/api/rollback", {"file": "ground", "name": st["ground_backups"][0]})[0] == 200
    assert call(served, "/api/rollback", {"name": st["backups"][0]})[1]["restored"] == st["backups"][0]
    assert call(served, "/api/rollback", {"name": "../camera.yaml"})[0] == 400


@pytest.fixture
def opened(tmp_path):
    """--snap: a snap dir from elsewhere (named as F2's), no camera."""
    d = make_snap(tmp_path / "elsewhere", name="snap")
    app = calib_app.CalibApp(calib_app.NoCamera(), root=tmp_path / "calib", zone_file=tmp_path / "z" / "actor_zone.yaml",
                             calib_file=tmp_path / "c" / "camera.yaml", fit=lambda d, out: make_camera(out), opened=d)
    server = calib_app.CalibServer(app, port=0)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    server.dir = d
    yield server
    server.shutdown()
    server.server_close()


# ---------------------------------------------------------------- command line, page

def test_pick_keeps_the_margin_by_default(tmp_path):
    out, image = tmp_path / "actor_zone.yaml", tmp_path / "composite.jpg"
    cv2.imwrite(str(image), np.zeros((H, W, 3), np.uint8))
    zc.save_zone((W, H), CROP, QUAD, margin=40, path=out)
    pts = ",".join(str(v) for v in [*CROP, *[c for p in QUAD for c in p]])
    term = signal.getsignal(signal.SIGTERM)
    try:
        assert calib_app.main(["pick", str(image), "--points", pts, "--out", str(out), "--note", "again"]) == 0
    finally:
        signal.signal(signal.SIGTERM, term)
    assert load_zone(out).near_edge_margin_px == 40 and load_zone(out).note.endswith("again")


# ---------------------------------------------------------------- the zone file: margin, same bytes, backups

def test_save_keeps_the_files_margin(tmp_path):
    path = tmp_path / "actor_zone.yaml"
    assert load_zone(zc.save_zone((W, H), CROP, QUAD, path=path)["path"]).near_edge_margin_px == 30  # no file: 30
    zc.save_zone((W, H), CROP, QUAD, margin=44, path=path)
    zc.save_zone((W, H), (120, 1100), QUAD, path=path)  # not given: kept
    assert load_zone(path).near_edge_margin_px == 44 and load_zone(path).crop_x[0] == 120
    half = [(x / 2, y / 2) for x, y in QUAD]
    zc.save_zone((W // 2, H // 2), (60, 550), half, path=path)  # drawn on a half-size image: scaled with it
    assert load_zone(path).near_edge_margin_px == 22
    zc.save_zone((W, H), CROP, QUAD, margin=50, path=path)  # given: used
    assert load_zone(path).near_edge_margin_px == 50


def test_server_save_keeps_the_margin(served):
    zc.save_zone((W, H), CROP, QUAD, margin=44, path=served.app.zone_file)
    assert call(served, "/api/save", click(note="a"))[0] == 200
    assert load_zone(served.app.zone_file).near_edge_margin_px == 44
    assert call(served, "/api/save", click(note="b", near_edge_margin_px=36))[0] == 200
    assert load_zone(served.app.zone_file).near_edge_margin_px == 36


def test_the_same_zone_is_not_written_again(tmp_path):
    path = tmp_path / "actor_zone.yaml"
    zc.save_zone((W, H), CROP, QUAD, note="n", path=path)
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))  # the tracker reloads on any mtime change
    got = zc.save_zone((W, H), CROP, QUAD, note="n", path=path)
    assert got["backup"] is None and not got["changed"] and got["sha256"] == load_zone(path).sha256
    assert path.stat().st_mtime_ns == 1_000_000_000 and [p.name for p in tmp_path.iterdir()] == ["actor_zone.yaml"]
    assert zc.save_zone((W, H), CROP, QUAD, note="m", path=path)["changed"]


def test_backups_newest_first_over_a_new_year(tmp_path):
    path = tmp_path / "actor_zone.yaml"
    zc.save_zone((W, H), CROP, QUAD, path=path)

    def old(name, when, crop):  # x2u-calib before the year was in the name: bak-MMDD-HHMMSS, copy2's mtime
        zc.save_zone((W, H), crop, QUAD, path=tmp_path / "v.yaml")
        shutil.move(tmp_path / "v.yaml", tmp_path / name)
        t = time.mktime(time.strptime(when, "%Y-%m-%d %H:%M:%S"))
        os.utime(tmp_path / name, (t, t))

    old("actor_zone.yaml.bak-1230-235959", "2025-12-30 23:59:00", (110, 1100))
    old("actor_zone.yaml.bak-0102-000001", "2026-01-02 00:00:00", (111, 1100))
    old("actor_zone.yaml.bak-0102-000001-2", "2026-01-02 00:00:01", (112, 1100))
    assert zc.backups(path) == ["actor_zone.yaml.bak-0102-000001-2", "actor_zone.yaml.bak-0102-000001",
                                "actor_zone.yaml.bak-1230-235959"]
    # new ones carry the year: after every old one, by their date, over a new year too
    for name in ("actor_zone.yaml.bak-20261231-235959", "actor_zone.yaml.bak-20270101-000000",
                 "actor_zone.yaml.bak-20270101-000000-2"):
        shutil.copy(tmp_path / "actor_zone.yaml.bak-1230-235959", tmp_path / name)
    assert zc.backups(path)[:4] == ["actor_zone.yaml.bak-20270101-000000-2", "actor_zone.yaml.bak-20270101-000000",
                                    "actor_zone.yaml.bak-20261231-235959", "actor_zone.yaml.bak-0102-000001-2"]
    for name in zc.backups(path)[:3]:
        os.remove(tmp_path / name)
    assert zc.rollback(None, path)["restored"] == "actor_zone.yaml.bak-0102-000001-2"
    assert load_zone(path).crop_x[0] == 112
    made = zc.save_zone((W, H), CROP, QUAD, path=path)["backup"]
    assert made.startswith("actor_zone.yaml.bak-" + time.strftime("%Y%m%d-")) and zc.backups(path)[0] == made


def test_atomic_write_keeps_the_mode_and_leaves_no_temp(tmp_path):
    from x2u.calib.files import write_atomic

    path = tmp_path / "f.yaml"
    write_atomic(path, "a: 1\n")
    assert path.stat().st_mode & 0o777 == 0o644
    path.chmod(0o640)
    write_atomic(path, b"a: 2\n")
    assert path.read_text() == "a: 2\n" and path.stat().st_mode & 0o777 == 0o640
    assert [p.name for p in tmp_path.iterdir()] == ["f.yaml"]


# ---------------------------------------------------------------- the ground on a frame of another size

def ground_px(xy, calib):
    from x2u.live.camera_calib import CameraCalib

    return CameraCalib.load(calib).ground_to_pixel(xy)


def test_set_origin_and_scale_on_a_half_size_frame(tmp_path):
    from x2u.calib.ground import set_origin, set_scale

    full, half = make_camera(tmp_path / "full" / "camera.yaml"), make_camera(tmp_path / "half" / "camera.yaml")
    marker = ground_px([[0.9, 0.4], [1.1, 0.4], [1.1, 0.6], [0.9, 0.6]], full)  # 0.2 m, the scale 0.14 m: x 0.7
    origin = ground_px([[1.0, 0.5]], full)[0]
    a = yaml.safe_load(set_origin(origin, calib=set_scale(marker, 0.14, calib=full)).read_text())
    b = yaml.safe_load(set_origin(origin / 2, image_wh=(W // 2, H // 2),
                                  calib=set_scale(marker / 2, 0.14, image_wh=[W // 2, H // 2], calib=half)).read_text())
    assert a["camera_height_m"] == pytest.approx(1.3 * 0.7, abs=1e-3)
    assert np.allclose(a["t"], b["t"], atol=1e-6) and a["camera_height_m"] == b["camera_height_m"]
    assert np.allclose(a["origin_px"], origin) and np.allclose(b["origin_px"], origin)  # stored at full resolution
    assert np.allclose(ground_px([[0.0, 0.0]], full)[0], origin, atol=1e-6)
    with pytest.raises(ValueError):
        set_origin(origin / 2, image_wh=(W // 2, H // 3), calib=half)  # not a scaled frame


def test_server_ground_on_a_frozen_half_size_frame(served):
    calib = make_camera(served.app.calib_file)
    want = make_camera(served.app.root / "want.yaml")
    origin = ground_px([[1.0, 0.5]], want)[0]
    from x2u.calib.ground import set_origin

    set_origin(origin, calib=want)
    before = calib.read_bytes()
    for bad in (None, [], [640], [0, 512], ["640", "512"], [640.5, 512]):
        body = {"origin_px": (origin / 2).tolist()} | ({} if bad is None else {"image_wh": bad})
        status, got = call(served, "/api/ground", body)
        assert status == 400 and "image_wh" in got["error"]
    assert calib.read_bytes() == before and not list(calib.parent.glob("*.bak-*"))
    status, got = call(served, "/api/ground", {"origin_px": (origin / 2).tolist(), "image_wh": [W // 2, H // 2]})
    assert status == 200 and got["ok"]
    assert np.allclose(yaml.safe_load(calib.read_text())["t"], yaml.safe_load(want.read_text())["t"], atol=1e-6)
    # the zone with the ground: the same size for both
    status, got = call(served, "/api/save", {"image_wh": [W // 2, H // 2], "crop_x": [c / 2 for c in CROP],
                                            "quad": [[x / 2, y / 2] for x, y in QUAD], "origin_px": [320, 410]})
    assert status == 200 and got["ground"]["ok"]
    assert np.allclose(yaml.safe_load(calib.read_text())["origin_px"], [640, 820])


def test_server_ground_scales_clicks_to_the_snaps_photos(served):
    d = make_snap(served.app.root)
    status, got = call(served, "/api/ground", {"snap": d.name, "origin_px": [320, 410], "image_wh": [W // 2, H // 2]})
    assert status == 200 and got["ok"] and zc.read_meta(d)["origin_px"] == [640, 820]


# ---------------------------------------------------------------- bad requests: an answer, never a dropped connection

def raw_post(server, path, headers, body=b""):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=5)
    try:
        conn.putrequest("POST", path)
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders(body or None)
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    finally:
        conn.close()


def test_server_bad_input_is_a_400(served):
    for wh in ([], [640], "640x512", None, [-1, 2]):
        status, got = call(served, "/api/poles", {"feet": [[1, 2]], "image_wh": wh})
        assert status == 400 and "image_wh" in got["error"]
    calib = served.app.calib_file
    calib.parent.mkdir(parents=True, exist_ok=True)
    calib.write_text("K: [1, 2\n  ::: not yaml")
    status, got = call(served, "/api/grid")
    assert status == 400 and "camera.yaml" in got["error"]
    assert call(served, "/api/poles", {"feet": [[1, 2]], "image_wh": [W, H]})[0] == 400
    assert call(served, "/api/state")[1]["ground"]["error"]
    json_ = {"Content-Type": "application/json"}
    assert raw_post(served, "/api/poles", json_ | {"Content-Length": "-1"})[0] == 400
    assert raw_post(served, "/api/poles", json_)[0] == 411
    assert raw_post(served, "/api/poles", json_ | {"Transfer-Encoding": "chunked"}, b"0\r\n\r\n")[0] == 411
    assert call(served, "/api/state")[0] == 200  # still serving

