"""F3-c: x2u-calib --deliver ros -> x2u.calib.receiver (the files to the camera's machine)."""

import hashlib
import json
import os
import random
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("cv2")

from test_calib_zone import CROP, QUAD, FakeCamera, H, W, make_camera  # noqa: E402

from x2u.calib import app as calib_app  # noqa: E402
from x2u.calib import receiver  # noqa: E402
from x2u.calib import zone_calib as zc  # noqa: E402
from x2u.zone.actor_zone_config import load_zone  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def texts(tmp_path, crop=CROP):
    zone = tmp_path / "src" / "actor_zone.yaml"
    zc.save_zone((W, H), crop, QUAD, note="test", path=zone)
    return {"zone": zone.read_text(), "camera": make_camera(tmp_path / "src" / "camera.yaml").read_text()}


# ---------------------------------------------------------------- the receiver's files

def test_install_writes_backs_up_and_skips_the_same(tmp_path):
    root, files = tmp_path / "calibration", texts(tmp_path)
    got = receiver.install(root, files)
    assert [g["name"] for g in got] == ["zone", "camera"] and all(g["changed"] and g["backup"] is None for g in got)
    for g in got:
        assert Path(g["path"]).read_bytes() == files[g["name"]].encode() and g["sha256"] == sha(files[g["name"]].encode())
    assert Path(got[0]["path"]) == root / "actor_zone" / "actor_zone.yaml"
    assert Path(got[1]["path"]) == root / "camera" / "camera.yaml"

    again = receiver.install(root, files)
    assert not any(g["changed"] for g in again) and [g["sha256"] for g in again] == [g["sha256"] for g in got]

    other = texts(tmp_path, crop=(120, 1160))["zone"]
    moved = receiver.install(root, {"zone": other})
    assert moved[0]["changed"] and moved[0]["backup"] and (root / "actor_zone" / moved[0]["backup"]).read_text() == files["zone"]
    assert load_zone(root / "actor_zone" / "actor_zone.yaml").crop_x[0] == 120
    assert not list(root.rglob(".*"))  # no temp file left
    st = (root / "camera" / "camera.yaml").stat().st_mtime_ns
    receiver.install(root, {"camera": files["camera"]})
    assert (root / "camera" / "camera.yaml").stat().st_mtime_ns == st  # the same bytes: not touched


@pytest.mark.parametrize("bad", [{"camera": "K: [1, 2]\n"}, {"camera": "::: not yaml"}, {"zone": "crop_x: [5, 5]\n"},
                                 {"nothing": "x"}, {}])
def test_install_one_bad_file_writes_nothing(tmp_path, bad):
    root, files = tmp_path / "calibration", texts(tmp_path)
    receiver.install(root, files)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    other = texts(tmp_path, crop=(120, 1160))["zone"]
    with pytest.raises(ValueError):
        receiver.install(root, {"zone": other} | bad if bad else {})
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before  # no backup, no temp file either


# ---------------------------------------------------------------- the bridge restart, tried again until it succeeded

class FakeFuture:
    def __init__(self, answer):
        self.answer, self.cancelled = answer, False

    def add_done_callback(self, cb):
        if self.answer is not None:  # None: the show never answers
            cb(self)

    def cancel(self):
        self.cancelled = True

    def result(self):
        return self.answer


class FakeShowPage:
    """x2u_msgs/srv/ShowPage's client: each request answered by the next of ``answers`` ("ok", "refused", None)."""

    class Request:
        def __init__(self, request):
            self.request = request

    def __init__(self, answers):
        self.answers, self.asked = list(answers), []

    def wait_for_service(self, timeout_sec):
        return True

    def call_async(self, req):
        self.asked.append(json.loads(req.request))
        a = self.answers.pop(0)
        return FakeFuture(None if a is None else type("Res", (), {"ok": a == "ok", "error": "busy"})())


def fake_receiver(root, answers):
    r = receiver.Receiver.__new__(receiver.Receiver)  # no ROS: the service's handler only
    r.node, r.root, r.apply, r.pending, r.host, r.logged = None, root, "bridge", None, "compute", []
    r.log, r.page = r.logged.append, FakeShowPage(answers)
    r.ShowPage = r.page
    return r


def deliver(r, files):
    res = type("Res", (), {})()
    r._on_request(type("Req", (), {"names": list(files), "texts": list(files.values()), "sender": "page"})(), res)
    assert res.ok
    return res


def test_a_failed_bridge_restart_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(receiver, "PAGE_TIMEOUT_S", 0.05)
    files = texts(tmp_path)
    other = files["camera"].replace("2026-11-23T12:00:00", "2026-11-24T12:00:00")
    r = fake_receiver(tmp_path / "calibration", [None, "ok", "refused", "ok"])

    first = deliver(r, files)  # written; the show does not answer in time
    assert all(first.changed) and len(r.page.asked) == 1 and "may still have reached" in first.applied
    assert r.pending == first.sha256[1]
    again = deliver(r, files)  # unchanged, but its restart is still due
    assert not any(again.changed) and len(r.page.asked) == 2 and "retried" in again.applied and r.pending is None
    assert deliver(r, files).applied.startswith("文件没变") and len(r.page.asked) == 2  # done: not again

    assert "not restarted" in deliver(r, {"camera": other}).applied and r.pending  # refused
    assert deliver(r, {"zone": files["zone"]}).applied.startswith("文件没变") and len(r.page.asked) == 3
    assert "retried" in deliver(r, {"zone": files["zone"], "camera": other}).applied and len(r.page.asked) == 4
    assert r.pending is None and r.page.asked == [{"command": "bridge"}] * 4


# ---------------------------------------------------------------- the page's side

class FakeDelivery:
    to = "/x2u/calib/files"

    def __init__(self, root):
        self.root, self.sent, self.answer, self.closed = root, [], None, False

    def send(self, files):
        self.sent.append(dict(files))
        if self.answer is not None:
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer
        got = receiver.install(self.root, files)
        return {"ok": True, "host": "compute", "files": got, "applied": "ok"}

    def close(self):
        self.closed = True


@pytest.fixture
def app(tmp_path):
    a = calib_app.CalibApp(FakeCamera(), root=tmp_path / "calib", zone_file=tmp_path / "z" / "actor_zone.yaml",
                           calib_file=tmp_path / "c" / "camera.yaml", fit=lambda d, out: make_camera(out),
                           deliver=FakeDelivery(tmp_path / "there"))
    yield a
    a.close()


def click(**more):
    return {"image_wh": [W, H], "crop_x": CROP, "quad": QUAD, "marker_px": None, "origin_px": None, **more}


# ---------------------------------------------------------------- over ROS (receiver, a fake show, RosDelivery)

ROS_SETUP = Path("/opt/ros/humble/setup.bash")
OVERLAY = Path.home() / ".cache" / "x2u" / "ros2" / "install" / "setup.bash"

CLIENT = r'''
import json, sys, threading, time
sys.path[:0] = [p for p in __import__("os").environ["PYTHONPATH"].split(":") if p]
import rclpy
from rclpy.executors import SingleThreadedExecutor
from x2u_msgs.srv import ShowPage
from x2u.calib.app import RosDelivery

ns, service, files = sys.argv[1], sys.argv[2], json.loads(open(sys.argv[3]).read())
asked = []
if ns:
    ctx = rclpy.Context(); rclpy.init(context=ctx)
    node = rclpy.create_node("fake_show", context=ctx)
    def page(req, res):
        asked.append(json.loads(req.request)); res.ok = True; res.response = "{}"; return res
    node.create_service(ShowPage, ns + "/page", page)
    ex = SingleThreadedExecutor(context=ctx); ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
d = RosDelivery(service, timeout_s=5.0)
out = []
for step in files:
    t = time.monotonic()
    out.append(d.send(step) | {"asked": list(asked), "s": time.monotonic() - t})
d.close()
print("RESULT " + json.dumps(out), flush=True)
'''


def ros_cmd(*argv):
    return ["bash", "-c", f'source "{ROS_SETUP}" && source "{OVERLAY}" && exec "$@"', "_", *argv]


@pytest.fixture
def ros_env(tmp_path):
    if not ROS_SETUP.is_file() or not OVERLAY.is_file():
        pytest.skip("ROS2 Humble and the x2u overlay (ros2/build.sh) are needed")
    env = {k: v for k, v in os.environ.items() if k not in ("FASTRTPS_DEFAULT_PROFILES_FILE", "PYTHONPATH")}
    env |= {"ROS_DOMAIN_ID": str(random.randint(150, 230)), "ROS_LOCALHOST_ONLY": "1", "PYTHONUNBUFFERED": "1"}
    return env


def start_receiver(env, root, ns, service):
    p = subprocess.Popen(ros_cmd(sys.executable, "-m", "x2u.calib.receiver", "--config-root", str(root),
                                 "--service", service, "--show-ns", ns),
                         env=env, cwd=ROOT, stderr=subprocess.PIPE, text=True)
    deadline, lines = time.monotonic() + 20, []
    while time.monotonic() < deadline:
        if select.select([p.stderr], [], [], 0.5)[0]:
            line = p.stderr.readline()
            lines.append(line)
            if service in line and "->" in line:
                return p
        if p.poll() is not None:
            break
    p.kill()
    pytest.fail("receiver did not start:\n" + "".join(lines))


def run_client(env, tmp_path, ns, service, steps):
    f = tmp_path / "steps.json"
    f.write_text(json.dumps(steps))
    out = subprocess.run(ros_cmd(sys.executable, "-c", CLIENT, ns, service, str(f)), env=env, cwd=ROOT,
                         capture_output=True, text=True, timeout=60)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, out.stdout + out.stderr
    return json.loads(line[0][7:])


def stop(p):
    p.send_signal(signal.SIGINT)
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        p.kill()


def test_over_ros_files_sha_and_the_bridge(tmp_path, ros_env):
    root, ns, service = tmp_path / "calibration", "/t3c/show", "/t3c/calib/files"
    files = texts(tmp_path)
    bad = {"camera": "K: [1]\n", "zone": texts(tmp_path, crop=(120, 1160))["zone"]}
    p = start_receiver(ros_env, root, ns, service)
    try:
        first, same, refused, zone_only = run_client(ros_env, tmp_path, ns, service,
                                                     [files, files, bad, {"zone": bad["zone"]}])
    finally:
        stop(p)
    assert first["ok"] and [f["name"] for f in first["files"]] == ["zone", "camera"]
    for f in first["files"]:
        assert f["sha256"] == sha(files[f["name"]].encode()) and f["changed"] and Path(f["path"]).is_relative_to(root)
    assert first["asked"] == [{"command": "bridge"}] and "bridge" in first["applied"]
    assert same["ok"] and not any(f["changed"] for f in same["files"]) and len(same["asked"]) == 1
    assert not refused["ok"] and refused["error"].startswith("camera") and refused["host"]
    assert zone_only["ok"] and zone_only["files"][0]["backup"] and len(zone_only["asked"]) == 1  # zone: no restart
    zone = root / "actor_zone"
    assert (zone / zone_only["files"][0]["backup"]).read_text() == files["zone"]  # the refused one wrote nothing
    assert sha((zone / "actor_zone.yaml").read_bytes()) == zone_only["files"][0]["sha256"] == sha(bad["zone"].encode())
    assert sha((root / "camera" / "camera.yaml").read_bytes()) == first["files"][1]["sha256"]


