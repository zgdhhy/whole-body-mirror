"""The calibration files' receiver on the machine the camera is on (F3-c): x2u-calib's page may run elsewhere.

    <x2motion>/.venv-live/bin/python -m x2u.calib.receiver [--config-root DIR] [--show-ns /x2u/show] [--apply bridge|off]

Started by ``ros2 launch x2u_show device.launch.py`` next to the camera node, before and independent of the compute
end. Service ``--service`` (x2u_msgs/srv/CalibFiles): ``camera`` -> ``<root>/camera/camera.yaml``, ``zone`` ->
``<root>/actor_zone/actor_zone.yaml``. Every file is checked with the runtime's own loader first; then each changed
one is backed up (``<name>.bak-<YYYYMMDD-HHMMSS>``, as x2u-calib does) and replaced atomically; an unchanged one is not
touched (no backup, its mtime stays: the zone tracker does not reload). One bad file: nothing is written. The answer
carries each file's sha256 as it is there now.

Applying them to a running show (its compute end in ``--show-ns``): the zone needs nothing (the bridge reads it again
when it changes, x2u.zone.tracker); a changed ground with ``--apply bridge`` restarts the show's bridge (the page's
own ``bridge`` command: perception reloads, camera.yaml read again; the robot stands for those seconds). A restart
that did not succeed (no answer, refused) is tried again at the next delivery of that ground, changed or not. No show
running: the next start reads the files. ``--apply off``: only the files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import socket
import sys
import threading
from pathlib import Path

from x2u.core.config import CALIB_DIR

SERVICE = "/x2u/calib/files"
SHOW_NS = "/x2u/show"
FILES = {"camera": Path("camera") / "camera.yaml", "zone": Path("actor_zone") / "actor_zone.yaml"}
PAGE_TIMEOUT_S = 3.0


def check_camera(path: Path) -> None:
    from x2u.live.camera_calib import CameraCalib

    cal = CameraCalib.load(path)
    if cal.K.shape != (3, 3) or cal.R.shape != (3, 3) or cal.t.shape != (3,):
        raise ValueError("K, R must be 3x3 and t 3 numbers")


def check_zone(path: Path) -> None:
    from x2u.zone.actor_zone_config import load_zone

    load_zone(path)


CHECKS = {"camera": check_camera, "zone": check_zone}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def install(root: Path, files: dict[str, str]) -> list[dict]:
    """Check every file, then write the changed ones (backup, atomic replace). ValueError: nothing written."""
    from x2u.calib.files import commit, stage
    from x2u.calib.zone_calib import backup_file

    if not files:
        raise ValueError("没有文件 / no files")
    staged, tmps = [], []
    try:
        for name, text in files.items():
            if name not in FILES:
                raise ValueError(f"不认识的文件 / unknown file: {name!r} (camera | zone)")
            path = Path(root) / FILES[name]
            data = text.encode("utf-8")
            changed = not path.is_file() or path.read_bytes() != data
            tmp = None
            if changed:
                tmp = stage(path, data)
                tmps.append(tmp)
                try:
                    CHECKS[name](tmp)
                except Exception as e:
                    raise ValueError(f"{name}: {str(e).replace(str(tmp), path.name) or type(e).__name__}") from e
            staged.append((name, path, tmp, data, changed))
    except Exception:
        for tmp in tmps:
            tmp.unlink(missing_ok=True)
        raise
    out = []
    for name, path, tmp, data, changed in staged:
        backup = None
        if changed:
            backup = backup_file(path)
            commit(tmp, path)
        out.append({"name": name, "path": str(path), "sha256": sha256(data), "backup": backup, "changed": changed})
    return out


class Receiver:
    """The CalibFiles service; with ``show_ns`` and ``apply == "bridge"`` it restarts that show's bridge after a new
    ground."""

    def __init__(self, node, root: Path, *, service: str = SERVICE, show_ns: str = SHOW_NS, apply: str = "bridge",
                 log=None):
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
        from x2u_msgs.srv import CalibFiles, ShowPage

        self.node, self.root, self.apply = node, Path(root), apply
        self.pending: str | None = None  # the sha256 of a ground written whose bridge restart did not succeed
        self.log = log or (lambda m: print(f"[x2u.calib.receiver] {m}", file=sys.stderr, flush=True))
        self.host = socket.gethostname()
        self.page = None
        if apply == "bridge" and show_ns:
            self.page = node.create_client(ShowPage, show_ns.rstrip("/") + "/page",
                                           callback_group=MutuallyExclusiveCallbackGroup())
        self.ShowPage = ShowPage
        node.create_service(CalibFiles, service, self._on_request, callback_group=MutuallyExclusiveCallbackGroup())

    def _on_request(self, req, res):
        res.host = self.host
        try:
            if len(req.names) != len(req.texts) or len(set(req.names)) != len(req.names):
                raise ValueError("names and texts do not match")
            got = install(self.root, dict(zip(req.names, req.texts)))
        except Exception as e:
            res.ok, res.error = False, str(e) or type(e).__name__
            self.log(f"from {req.sender or '?'}: refused, nothing written: {res.error}")
            return res
        res.ok = True
        res.paths = [g["path"] for g in got]
        res.sha256 = [g["sha256"] for g in got]
        res.backups = [g["backup"] or "" for g in got]
        res.changed = [g["changed"] for g in got]
        for g in got:
            self.log(f"from {req.sender or '?'}: {g['path']} {g['sha256'][:12]} "
                     + (f"(backup {g['backup']})" if g["backup"] else "(new)" if g["changed"] else "(unchanged)"))
        res.applied = self._apply(got)
        self.log(res.applied)
        return res

    def _apply(self, got: list[dict]) -> str:
        notes = []
        changed = {g["name"] for g in got if g["changed"]}
        if "zone" in changed:
            notes.append("站位框：演示自己会重新读 / zone: the show reads it again by itself")
        camera = next((g for g in got if g["name"] == "camera"), None)
        if camera is not None and (camera["changed"] or camera["sha256"] == self.pending):
            note, ok = self._restart_bridge()
            self.pending = None if ok else camera["sha256"]
            notes.append("地面 / ground: " + ("" if camera["changed"] else "上次没重启成功，再试 / retried: ") + note)
        return "；".join(notes) or "文件没变 / no file changed"

    def _restart_bridge(self) -> tuple[str, bool]:
        """(what happened, whether it is done: no need to try again)."""
        if self.apply != "bridge":
            return "没重启（--apply off），重启计算端后生效 / not applied (--apply off): restart the compute end", True
        if self.page is None or not self.page.wait_for_service(timeout_sec=1.0):
            return "演示没开，下次启动时读 / no show running: read at its next start", True
        done = threading.Event()
        future = self.page.call_async(self.ShowPage.Request(request=json.dumps({"command": "bridge"})))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(PAGE_TIMEOUT_S):
            future.cancel()
            return (f"演示没在 {PAGE_TIMEOUT_S:g} s 内回答：请求可能已经到了、感知可能正在重启；没用上新地面就再发一次或重启计算端 / "
                    f"the show did not answer in {PAGE_TIMEOUT_S:g} s: the request may still have reached it (the bridge "
                    "may be restarting); if the new ground is not in use, deliver again or restart the compute end"), False
        res = future.result()
        if not res.ok:
            return (f"感知没重启（{res.error}），再发一次或重启计算端后生效 / the bridge was not restarted: deliver "
                    "again or restart the compute end"), False
        return "感知重启中，几秒后用新地面 / the bridge restarts with it (a few seconds)", True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config-root", type=Path, default=CALIB_DIR,
                        help="the calibration dir the compute end reads (default: this x2motion's calibration/)")
    parser.add_argument("--service", default=SERVICE)
    parser.add_argument("--show-ns", default=SHOW_NS, help="the show's namespace ('': no show)")
    parser.add_argument("--apply", choices=("bridge", "off"), default="bridge",
                        help="a new ground: restart the running show's bridge (bridge) or only write the file (off)")
    args, ros_args = parser.parse_known_args(argv)
    from x2u.camera.ros_env import ensure_ros

    ensure_ros()
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

    rclpy.init(args=["--ros-args", *ros_args[ros_args.index("--ros-args") + 1:]] if "--ros-args" in ros_args else None)
    node = rclpy.create_node("x2u_calib_receiver")
    try:
        Receiver(node, args.config_root, service=args.service, show_ns=args.show_ns, apply=args.apply)
    except ImportError as e:
        print(f"[x2u.calib.receiver] x2u_msgs not importable ({e}): source ~/.cache/x2u/ros2/install/setup.bash "
              "(x2motion/ros2/build.sh)", file=sys.stderr)
        return 1
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    signal.signal(signal.SIGTERM, lambda *_: executor.shutdown(timeout_sec=0))
    print(f"[x2u.calib.receiver] {args.service} -> {args.config_root.resolve()} (apply {args.apply}"
          + (f", show {args.show_ns}" if args.show_ns else "") + ")", file=sys.stderr, flush=True)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C reaches it twice under launch (the group, then launch)
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
