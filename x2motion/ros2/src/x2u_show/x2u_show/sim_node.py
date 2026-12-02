"""The sim end: MuJoCo physics as a stand-in for the robot (policy_arena.split.SimEnd) on ROS2.

Every control step it publishes the robot's state (``state``) and waits for the compute end's command answering it
(``command``): at most ``wait_ms`` (the previous target is held otherwise), or always with ``lockstep``. The compute
end connects through the ``connect`` service (the robot, checked against the one loaded here). Without commands for
``lost_s`` the robot goes back to its stand at the origin and waits for the compute end to connect again.

The show's web page is served here (``web``; policy_arena/show/remote.py RemotePage): the robot drawn is this one,
the rest (the reference, the session, the camera image) comes from the compute end's ``snapshot`` / ``view`` /
``camera`` topics, the page's commands go to its ``page`` service; pause / play pause the robot here.

A callback that raises is logged and the executor goes on (x2u_show.guard); the executor's thread or the robot's
clock ending while the node is up exits the process (guard.EXIT_CODE) for launch to start it again.

    ros2 run x2u_show sim_node --ros-args -p lockstep:=true      (with PolicyArena/.venv-ros's python3 on PATH)

Parameters: ``lockstep`` (false), ``wait_ms`` (10), ``lost_s`` (0.5), ``robots`` (directories searched for the
robot.yaml by name; default PolicyArena/assets), ``record`` (an npz written on exit: per state tick, the ground
contact force on each body, for the evaluation), ``web`` (true), ``host`` (127.0.0.1; 0.0.0.0 to reach the page from
other machines), ``port`` (8080), ``lang`` (zh). Names are relative: the default namespace is /x2u/show.
"""

from __future__ import annotations

import json
import threading
import time
from itertools import islice
from pathlib import Path

import numpy as np
import policy_arena
import rclpy
from policy_arena.split import SimEnd, ground_forces, robot_loader
from rclpy._rclpy_pybind11 import RCLError
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from x2u_msgs.msg import ShowCamera, ShowCommand, ShowRobotState, ShowView
from x2u_msgs.srv import ShowConnect, ShowPage

from x2u_show import guard
from x2u_show.convert import arr, msg_to_command, request_to_actuation, state_to_msg

ASSETS = Path(policy_arena.__file__).resolve().parents[2] / "assets"
NAMESPACE = "/x2u/show"
# one state / command in flight: a newer one replaces an unsent older one
QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.RELIABLE)
PAGE_TIMEOUT_S = 60.0  # a page command may load a policy


def percentiles_ms(seconds) -> str:
    if not len(seconds):
        return "-"
    p50, p95 = np.percentile(np.asarray(seconds) * 1000, [50, 95])
    return f"p50 {p50:.2f} / p95 {p95:.2f} / max {max(seconds) * 1000:.2f} ms"


class SimNode(Node):
    def __init__(self, **kw):
        super().__init__("sim", namespace=NAMESPACE, **kw)
        self.declare_parameter("lockstep", False)
        self.declare_parameter("wait_ms", 10.0)
        self.declare_parameter("lost_s", 0.5)
        self.declare_parameter("robots", [str(ASSETS)])
        self.declare_parameter("record", "")
        self.declare_parameter("web", True)
        self.declare_parameter("host", "127.0.0.1")
        self.declare_parameter("port", 8080)
        self.declare_parameter("lang", "zh")
        p = lambda k: self.get_parameter(k).value  # noqa: E731
        self.sim = SimEnd(robot_loader([Path(r) for r in p("robots")]), self._send, lockstep=p("lockstep"),
                          wait_s=p("wait_ms") / 1000, lost_s=p("lost_s"))
        self.record_path = p("record")
        self.recorded: list[tuple[int, np.ndarray]] = []
        if self.record_path:
            self.sim.on_step = lambda sim: self.recorded.append((sim.tick + 1, ground_forces(sim.world.robot, sim.world.data)))
        self.pub = self.create_publisher(ShowRobotState, "state", QOS)
        self.create_subscription(ShowCommand, "command", lambda m: self.sim.submit(msg_to_command(m)), QOS)
        self.create_service(ShowConnect, "connect", self._connect)
        self.page = None
        if p("web"):
            from policy_arena.show.remote import RemotePage

            self.page = RemotePage(self.sim, self._forward, p("host"), p("port"), p("lang"), stats=self.page_stats)
            feeds = MutuallyExclusiveCallbackGroup()  # beside the commands (main: a second executor thread)
            self.create_subscription(String, "snapshot", lambda m: self.page.receive_snapshot(json.loads(m.data)), QOS,
                                     callback_group=feeds)
            self.create_subscription(ShowView, "view", lambda m: self.page.receive_view(msg_to_view(m)), QOS,
                                     callback_group=feeds)
            self.create_subscription(ShowCamera, "camera", lambda m: self.page.receive_camera(m.id, bytes(m.data)), QOS,
                                     callback_group=feeds)
            self.page_client = self.create_client(ShowPage, "page", callback_group=feeds)
        mode = "lockstep" if self.sim.lockstep else f"real time, waiting {self.sim.wait_s * 1000:g} ms for a command"
        self.get_logger().info(f"sim end up ({mode})")

    def _send(self, state) -> None:
        m = state_to_msg(state)
        m.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(m)

    def _connect(self, req, res):
        try:
            res.session, res.tick = self.sim.connect(request_to_actuation(req))
            res.ok = True
            self.get_logger().info(f"the compute end connected: {req.robot}, {req.control} control")
        except Exception as e:
            res.ok, res.error = False, f"{type(e).__name__}: {e}"
            self.get_logger().error(f"refused the compute end: {res.error}")
        return res

    def _forward(self, payload: dict) -> dict:
        """A command of the page to the compute end (from the page's threads)."""
        if not self.page_client.wait_for_service(timeout_sec=0.5):
            raise ValueError("The compute end is not connected.")
        done = threading.Event()
        future = self.page_client.call_async(ShowPage.Request(request=json.dumps(payload)))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(PAGE_TIMEOUT_S):
            future.cancel()
            raise ValueError(f"The compute end did not answer in {PAGE_TIMEOUT_S:g} s.")
        res = future.result()
        if not res.ok:
            raise ValueError(res.error)
        return json.loads(res.response)

    def page_stats(self) -> dict:
        sim = self.sim
        rtt = np.array(list(islice(reversed(sim.rtt), 500))) * 1000
        p50, p95 = np.percentile(rtt, [50, 95]) if len(rtt) else (None, None)
        return {"lockstep": sim.lockstep, "wait_ms": sim.wait_s * 1000, **sim.stats,
                "rtt_ms_p50": p50, "rtt_ms_p95": p95, "rtt_ms_max": float(rtt.max()) if len(rtt) else None}

    def control_dt(self) -> float:
        w = self.sim.world
        return w.act.decimation * w.robot.model.opt.timestep if w is not None else 0.02

    def run(self) -> None:
        """The robot's clock: one control step every control_dt (lockstep: as soon as the command is there)."""
        next_t, report = time.monotonic(), time.monotonic() + 10.0
        while rclpy.ok() and not self.sim.closed:
            ran = self.sim.step()
            now = time.monotonic()
            if now >= report:
                report = now + 10.0
                self.get_logger().info(f"{self.sim.stats}, state -> command {percentiles_ms(self.sim.rtt)}")
            if ran and self.sim.lockstep:
                next_t = now
                continue
            next_t = max(next_t + self.control_dt(), now - self.control_dt())  # no catching up after a stall
            time.sleep(max(0.0, next_t - time.monotonic()))

    def save(self) -> None:
        if self.record_path and self.recorded:
            np.savez(self.record_path, tick=np.array([t for t, _ in self.recorded]),
                     ground_force=np.stack([f for _, f in self.recorded]), rtt=np.asarray(self.sim.rtt),
                     **{f"stats_{k}": v for k, v in self.sim.stats.items()})


def msg_to_view(m: ShowView) -> dict:
    opt = lambda seq: arr(seq) if len(seq) else None  # noqa: E731
    return {"time": m.time, "ghost": m.ghost, "ghost_qpos": opt(m.ghost_qpos), "ghost_shift": opt(m.ghost_shift),
            "mark": opt(m.mark), "resets": m.resets}


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SimNode()
    rclpy.get_default_context().on_shutdown(node.sim.close)
    executor = SingleThreadedExecutor() if node.page is None else MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    log = node.get_logger()
    stopping = lambda: node.sim.closed or not rclpy.ok()  # noqa: E731  (closed first in the finally below)
    threads = [guard.vital(lambda: guard.spin(executor, log), "the executor", log, stopping)]
    if node.page is not None:
        threads.append(guard.vital(node.run, "the robot's clock", log, stopping))
    try:
        if node.page is None:
            node.run()
        else:  # the page's loop in the main thread (it ends on Ctrl-C), the robot's clock beside it
            node.page.run()
    except KeyboardInterrupt:
        pass
    except RCLError:  # Ctrl-C shut the context down between the check and a publish
        if rclpy.ok():
            raise
    finally:
        node.sim.close()
        if node.page is not None:
            node.page.close()
        node.save()
        node.get_logger().info(f"sim end down: {node.sim.stats}, state -> command {percentiles_ms(node.sim.rtt)}")
        executor.shutdown()
        for t in threads:  # a thread still inside rclpy when Python exits aborts the process
            t.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()  # also when Ctrl-C has shut the context down


if __name__ == "__main__":
    main()
