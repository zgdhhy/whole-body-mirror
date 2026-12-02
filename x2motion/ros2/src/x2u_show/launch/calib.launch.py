"""x2u-calib's page on another machine than the camera (F3-c), e.g. the sim end's: the camera's image over DDS, the
files to the camera's machine (device.launch.py's receiver).

    ros2 launch x2u_show calib.launch.py dds_ip:=192.0.2.11                 then open http://127.0.0.1:8091
    ... calib_args:="--port 8092 --show http://127.0.0.1:8080"

Runs ``x2u_python -m x2u.calib.app serve --source ros --deliver ros`` and ``calib_args`` (later ones win:
``x2u-calib serve --help``), with the show's DDS profile (``dds_ip``, as show.launch.py). ``x2u_python``: default
$X2U_PYTHON, an x2motion environment with ``.[calib]`` (no CUDA).
"""

import shlex

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from x2u_show.launch_env import dds, x2u_python


def page(context):
    extra = shlex.split(LaunchConfiguration("calib_args").perform(context))
    return [ExecuteProcess(cmd=[x2u_python(context), "-m", "x2u.calib.app", "serve", "--source", "ros",
                                "--deliver", "ros", *extra], name="calib", output="screen")]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("dds_ip", default_value=""),
        DeclareLaunchArgument("x2u_python", default_value=""),
        DeclareLaunchArgument("calib_args", default_value=""),
        OpaqueFunction(function=dds),
        OpaqueFunction(function=page),
    ])
