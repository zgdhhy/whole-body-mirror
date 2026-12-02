"""The device side, on the machine the camera is plugged into (F3-c): the camera node and the calibration receiver.

    ros2 launch x2u_show device.launch.py dds_ip:=192.0.2.10                 then show.launch.py sim:=false there
    ... config_root:=DIR apply:=off camera:=false receiver:=false camera_args:="--device /dev/video2"

Started before and independent of the compute end (show.launch.py sim:=false), which may come and go: its bridge
finds this camera node publishing and uses it (``--source ros``, the default). Both processes are x2u's
(``x2u_python``, default $X2U_PYTHON: <x2motion>/.venv-live/bin/python; no CUDA needed) and are restarted when they
exit. ``camera_args``: x2u.camera.node's (``--device``, ``--size``, ``--fps``). The receiver (x2u.calib.receiver) takes
the calibration files from x2u-calib's page on another machine (``--deliver ros``, calib.launch.py) into
``config_root`` (default: that x2motion's calibration/; it must be the calibration the compute end reads) and, with
``apply:=bridge``, restarts the running show's bridge (``ns``) after a new ground. ``dds_ip``: as show.launch.py.
"""

import shlex

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from x2u_show.launch_env import dds, x2u_python


def processes(context):
    python = x2u_python(context)
    arg = lambda name: LaunchConfiguration(name).perform(context)  # noqa: E731
    receiver = ["--show-ns", arg("ns"), "--apply", arg("apply")]
    if arg("config_root"):
        receiver += ["--config-root", arg("config_root")]
    return [
        ExecuteProcess(cmd=[python, "-m", "x2u.camera.node", *shlex.split(arg("camera_args"))], name="camera",
                       output="screen", respawn=True, respawn_delay=2.0,
                       condition=IfCondition(LaunchConfiguration("camera"))),
        ExecuteProcess(cmd=[python, "-m", "x2u.calib.receiver", *receiver], name="calib_receiver", output="screen",
                       respawn=True, respawn_delay=2.0, condition=IfCondition(LaunchConfiguration("receiver"))),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("dds_ip", default_value=""),
        DeclareLaunchArgument("x2u_python", default_value=""),
        DeclareLaunchArgument("camera", default_value="true"),
        DeclareLaunchArgument("camera_args", default_value=""),
        DeclareLaunchArgument("receiver", default_value="true"),
        DeclareLaunchArgument("config_root", default_value=""),
        DeclareLaunchArgument("apply", default_value="bridge"),
        DeclareLaunchArgument("ns", default_value="/x2u/show"),
        OpaqueFunction(function=dds),
        OpaqueFunction(function=processes),
    ])
