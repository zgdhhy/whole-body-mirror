"""The live show split in two: the sim end (physics and the page) and the compute end (perception, policy).

    ros2 launch x2u_show show.launch.py compute_args:="--source webcam:0"         both ends on this machine
    ros2 launch x2u_show show.launch.py compute:=false                            the sim end only
    ros2 launch x2u_show show.launch.py sim:=false compute_args:="--source ..."   the compute end only (robopi)
    ... dds_ip:=192.0.2.10                                                        DDS on that address only

Run with PolicyArena/.venv-ros's python3 first on PATH (the nodes import policy_arena). ``compute_args``: arena
show's arguments (``arena show --help``); ``params``: the sim end's parameters (config/sim.yaml); ``ns``: both ends'
namespace (one show per namespace); ``dds_ip``: this machine's address on the cable between two machines, so DDS
uses that link only (config/fastdds.xml; the profile is also non-blocking without it). An exported
FASTRTPS_DEFAULT_PROFILES_FILE is left alone. The camera's machine may run device.launch.py first (the camera node and
the calibration receiver): the compute end's bridge then uses that camera node.
"""

import shlex

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from x2u_show.launch_env import dds


def compute(context):
    args = shlex.split(LaunchConfiguration("compute_args").perform(context))
    return [Node(package="x2u_show", executable="compute_node", namespace=LaunchConfiguration("ns"), arguments=args,
                 output="screen", condition=IfCondition(LaunchConfiguration("compute")),
                 respawn=True, respawn_delay=2.0)]  # watchdog (compute_node.WATCHDOG_S), dead vital thread, crash


def generate_launch_description():
    share = get_package_share_directory("x2u_show")
    return LaunchDescription([
        DeclareLaunchArgument("ns", default_value="/x2u/show"),
        DeclareLaunchArgument("sim", default_value="true"),
        DeclareLaunchArgument("compute", default_value="true"),
        DeclareLaunchArgument("compute_args", default_value=""),
        DeclareLaunchArgument("params", default_value=f"{share}/config/sim.yaml"),
        DeclareLaunchArgument("dds_ip", default_value=""),
        OpaqueFunction(function=dds),
        Node(package="x2u_show", executable="sim_node", namespace=LaunchConfiguration("ns"),
             parameters=[LaunchConfiguration("params")], output="screen",
             condition=IfCondition(LaunchConfiguration("sim")),
             respawn=True, respawn_delay=2.0),  # a vital thread dead (x2u_show.guard), or a crash
        OpaqueFunction(function=compute),
    ])
