"""ROS2 adapter: publish ReferenceFrame on /x2u/reference_frame (x2u_msgs/msg/ReferenceFrame).

Needs `source /opt/ros/humble/setup.bash` and `source ~/.cache/x2u/ros2/install/setup.bash`
(ros2/build.sh) in the shell that runs `x2u video|camera retarget --ros2`, with the Python 3.10 .venv-live.
"""

from __future__ import annotations

from .frame import ReferenceFrame

TOPIC = "/x2u/reference_frame"


class Ros2Publisher:
    def __init__(self, node_name: str = "x2u_reference"):
        try:
            import rclpy
            from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
            from x2u_msgs.msg import ReferenceFrame as Msg
        except ImportError as exc:
            raise RuntimeError(
                "ROS2 not importable: source /opt/ros/humble/setup.bash and "
                "~/.cache/x2u/ros2/install/setup.bash, and use .venv-live (Python 3.10)"
            ) from exc
        self.rclpy, self.Msg = rclpy, Msg
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(node_name)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub = self.node.create_publisher(Msg, TOPIC, qos)

    def __call__(self, f: ReferenceFrame) -> None:
        m = self.Msg()
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(int(f.stamp_ns), 1_000_000_000)
        m.header.frame_id = "x2u_world"
        m.seq = f.seq
        m.valid = bool(f.valid)
        m.joint_names = list(f.joint_names)
        m.joint_pos = [float(x) for x in f.joint_pos]
        m.joint_vel = [float(x) for x in f.joint_vel]
        m.root_pos_w = [float(x) for x in f.root_pos_w]
        m.root_quat_w = [float(x) for x in f.root_quat_w]
        m.root_lin_vel_w = [float(x) for x in f.root_lin_vel_w]
        m.root_ang_vel_w = [float(x) for x in f.root_ang_vel_w]
        self.pub.publish(m)

    def close(self) -> None:
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()
