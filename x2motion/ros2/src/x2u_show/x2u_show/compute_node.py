"""The compute end on ROS2: answers every state of the sim end with a command (policy_arena.show.split.ComputeEnd).

``ComputeNode(stage)`` carries a ``RemoteShowStage`` (perception, session, foot lock, policy) to the sim end: the
``state`` topic in, the ``command`` topic out, the ``connect`` service for the handshake. With a ``page``
(policy_arena.show.remote.ComputePage) it also feeds the sim end's web page: ``snapshot`` (the page's state as JSON,
10 Hz), ``view`` (the reference and the root mark, 50 Hz), ``camera`` (the camera image with the overlay) and the
``page`` service (the page's commands). The show's compute end is ``arena show --split compute``
(policy_arena/show/cli.py, ``serve`` here); the evaluation builds its own stage and calls ``start()``.

A callback that raises is logged and the executor goes on (x2u_show.guard); the executor's thread or the compute
end's loop ending before ``stop()`` exits the process (guard.EXIT_CODE) for launch to start it again.
"""

from __future__ import annotations

import faulthandler
import json
import shlex
import threading
import time
from array import array

import numpy as np
import rclpy
from policy_arena.show.split import ComputeEnd
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from x2u_msgs.msg import ShowCamera, ShowCommand, ShowRobotState, ShowView
from x2u_msgs.srv import ShowConnect, ShowPage

from x2u_show import guard
from x2u_show.convert import actuation_to_request, command_to_msg, f64, msg_to_state
from x2u_show.sim_node import NAMESPACE, QOS

SNAPSHOT_HZ = 10.0
VIEW_HZ = 50.0
CAMERA_POLL_HZ = 60.0
WATCHDOG_S = 30.0  # the main loop silent this long: the process is stuck (e.g. a send holding the GIL), it exits


class ComputeNode(Node):
    def __init__(self, stage, lost_s: float = 0.5, connect_timeout_s: float = 30.0, page=None, **kw):
        super().__init__("compute", namespace=NAMESPACE, **kw)
        self.connect_timeout_s = connect_timeout_s
        self.end = ComputeEnd(stage, self._send, self._connect, lost_s=lost_s)
        self.pub = self.create_publisher(ShowCommand, "command", QOS)
        self.create_subscription(ShowRobotState, "state", lambda m: self.end.submit(msg_to_state(m)), QOS)
        self.client = self.create_client(ShowConnect, "connect")
        self.page = page
        if page is None:
            self.executor_ = SingleThreadedExecutor(context=self.context)
        else:  # a slow page command (a policy switch loads for seconds) must not hold up the states
            page.split = self.split_stats
            slow, feeds = MutuallyExclusiveCallbackGroup(), MutuallyExclusiveCallbackGroup()
            self.create_service(ShowPage, "page", self._page, callback_group=slow)
            self.snapshot_pub = self.create_publisher(String, "snapshot", QOS)
            self.view_pub = self.create_publisher(ShowView, "view", QOS)
            self.camera_pub = self.create_publisher(ShowCamera, "camera", QOS)
            self.create_timer(1 / SNAPSHOT_HZ, self._publish_snapshot, callback_group=feeds)
            self.create_timer(1 / VIEW_HZ, self._publish_view, callback_group=feeds)
            self.create_timer(1 / CAMERA_POLL_HZ, self._publish_camera, callback_group=feeds)
            self._camera_id = None
            self.executor_ = MultiThreadedExecutor(num_threads=4, context=self.context)
        self.executor_.add_node(self)
        self._threads: list[threading.Thread] = []
        self._stopping = False

    def _send(self, cmd) -> None:
        m = command_to_msg(cmd)
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(m)

    def _connect(self, actuation) -> tuple[int, int]:
        if not self.client.wait_for_service(timeout_sec=1.0):
            raise ConnectionError(f"no sim end ({self.client.srv_name} is not there)")
        done = threading.Event()
        future = self.client.call_async(actuation_to_request(actuation))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(self.connect_timeout_s):
            future.cancel()
            raise TimeoutError(f"the sim end did not answer the handshake in {self.connect_timeout_s:g} s")
        res = future.result()
        if not res.ok:
            raise ValueError(res.error)
        return res.session, res.tick

    # ------------------------------------------------------------------ the page

    def split_stats(self) -> dict:
        e = self.end
        ms = list(e.step_ms)
        return {"sim": e.status, "compute_steps": e.steps, "compute_missed": e.missed, "compute_lost": e.lost,
                "compute_held": e.stage.held, "compute_ms_p50": float(np.median(ms)) if ms else None,
                "compute_ms_p95": float(np.percentile(ms, 95)) if ms else None}

    def _page(self, req, res):
        try:
            res.response = json.dumps(self.page.request(req.request), ensure_ascii=False, allow_nan=False)
            res.ok = True
        except (ValueError, KeyError, OSError, TypeError) as e:
            res.ok, res.error = False, str(e)
        except Exception as e:
            self.get_logger().error(f"page command {req.request}: {type(e).__name__}: {e}")
            res.ok, res.error = False, f"{type(e).__name__}: {e}"
        return res

    def _publish_snapshot(self) -> None:
        self.snapshot_pub.publish(String(data=json.dumps(self.page.snapshot(), ensure_ascii=False, allow_nan=False)))

    def _publish_view(self) -> None:
        v = self.page.view()
        m = ShowView(session=self.end.session, time=float(v["time"]), ghost=bool(v["ghost"]), resets=int(v["resets"]))
        m.header.stamp = self.get_clock().now().to_msg()
        for k in ("ghost_qpos", "ghost_shift", "mark"):
            if v[k] is not None:
                setattr(m, k, f64(v[k]))
        self.view_pub.publish(m)

    def _publish_camera(self) -> None:
        image = self.page.camera()
        if image is None or image[0] == self._camera_id:
            return
        self._camera_id = image[0]
        m = ShowCamera(id=int(image[0]))
        m.header.stamp = self.get_clock().now().to_msg()
        m.data = array("B", image[1])  # bytes would be checked byte by byte
        self.camera_pub.publish(m)

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> None:
        """The executor and the compute end, each in a vital thread (guard.vital)."""
        log = self.get_logger()
        stopping = lambda: self._stopping or not self.context.ok()  # noqa: E731  (Ctrl-C shuts the context down)
        self._threads = [guard.vital(lambda: guard.spin(self.executor_, log), "the executor", log, stopping),
                         guard.vital(self.end.run, "the compute end", log, stopping)]

    def stop(self) -> None:
        self._stopping = True
        self.end.close()
        self.executor_.shutdown()
        for t in self._threads:
            t.join(timeout=2.0)
        self.destroy_node()


def serve(stage, bridge, lang: str = "zh", ros_args: str = "", lost_s: float = 0.5) -> None:
    """The show's compute end until Ctrl-C: the stage (started, a RemoteShowStage) and its bridge over ROS2 to the sim
    end, which runs the physics and the page."""
    from policy_arena.show.remote import ComputePage

    rclpy.init(args=["--ros-args", *shlex.split(ros_args)] if ros_args else None)
    node = ComputeNode(stage, lost_s=lost_s, page=ComputePage(stage, bridge, lang))
    node.start()
    node.get_logger().info(f"compute end up: {stage.agent.name if stage.agent else '-'}; the page is the sim end's")
    try:
        while rclpy.ok():
            # from a C thread, so also when no Python runs: every thread's stack to stderr, exit 1 (launch respawns)
            faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
            time.sleep(10.0)
            s = node.split_stats()
            ms = s["compute_ms_p50"]
            node.get_logger().info(f"sim end {s['sim']}: {s['compute_steps']} steps, {s['compute_missed']} missed, "
                                   f"{s['compute_held']} held, state -> command p50 "
                                   f"{'-' if ms is None else f'{ms:.2f}'} ms")
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        rclpy.try_shutdown()  # also when Ctrl-C has shut the context down
        faulthandler.cancel_dump_traceback_later()  # armed until here: a stop that hangs exits too


def main() -> None:
    """``ros2 run x2u_show compute_node [arena show's arguments] [--ros-args ...]``: ``arena show --split compute``
    (the ROS arguments are the compute node's)."""
    import dataclasses
    import sys

    import tyro
    from policy_arena.show import cli

    argv = sys.argv[1:]
    cut = argv.index("--ros-args") if "--ros-args" in argv else len(argv)
    show = tyro.cli(cli.Show, args=argv[:cut], description=cli.__doc__)
    dataclasses.replace(show, split="compute", ros_args=shlex.join(argv[cut + 1:])).run()
