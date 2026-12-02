"""What the launch files share: the Fast DDS profile (config/fastdds.xml; show.launch.py, device.launch.py and
calib.launch.py all take ``dds_ip``, so every process of a machine uses the same link) and the x2u python."""

import os
import socket
import tempfile


def profile(ips: list[str], template: str) -> str:
    """``template`` with ``ips`` in its interfaceWhiteList, written to the temp dir; its path. RuntimeError: an address
    that is not this machine's (Fast DDS takes any address and then finds no peer)."""
    for ip in ips:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.bind((ip, 0))
            except OSError as e:
                raise RuntimeError(f"dds_ip {ip} is not an address of this machine ({e})") from e
    with open(template) as f:
        xml = f.read().replace("@WHITELIST@", "".join(f"<address>{ip}</address>" for ip in ips))
    path = os.path.join(tempfile.gettempdir(), f"x2u_show_fastdds_{'_'.join(ips) or 'any'}.xml")
    with open(path, "w") as f:
        f.write(xml)
    return path


def dds(context):
    """An OpaqueFunction: FASTRTPS_DEFAULT_PROFILES_FILE for the launch's processes, from its ``dds_ip`` argument
    (comma or space separated); an exported FASTRTPS_DEFAULT_PROFILES_FILE is left alone."""
    from ament_index_python.packages import get_package_share_directory
    from launch.actions import SetEnvironmentVariable
    from launch.substitutions import LaunchConfiguration

    if os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE"):
        return []
    ips = LaunchConfiguration("dds_ip").perform(context).replace(",", " ").split()
    path = profile(ips, f"{get_package_share_directory('x2u_show')}/config/fastdds.xml")
    return [SetEnvironmentVariable("FASTRTPS_DEFAULT_PROFILES_FILE", path)]


ROOT_FILE = "x2motion_root"  # in the installed share dir: the checkout it was built from (build.sh writes it)


def x2motion_root() -> str | None:
    """The x2motion checkout this package belongs to: from this file's path when it runs from the source tree
    (ros2/src/x2u_show/x2u_show/), else the path ros2/build.sh recorded next to the installed package."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, *[os.pardir] * 4))
    if os.path.isfile(os.path.join(root, "ros2", "build.sh")):
        return root
    try:
        from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

        with open(os.path.join(get_package_share_directory("x2u_show"), ROOT_FILE), encoding="utf-8") as f:
            return f.read().strip() or None
    except (ImportError, PackageNotFoundError, OSError, ValueError):
        return None


def default_x2u_python() -> str:
    """$X2U_PYTHON, else this checkout's .venv-live/bin/python (as policy_arena.show.link, which looks next to the
    PolicyArena checkout); "" when there is neither."""
    if os.environ.get("X2U_PYTHON"):
        return os.environ["X2U_PYTHON"]
    root = x2motion_root()
    return os.path.join(root, ".venv-live", "bin", "python") if root else ""


def x2u_python(context) -> str:
    """The x2motion environment's python for the x2u processes: the launch argument ``x2u_python``, else
    ``default_x2u_python()``; RuntimeError when none is found or it is not an executable."""
    from launch.substitutions import LaunchConfiguration

    path = LaunchConfiguration("x2u_python").perform(context) or default_x2u_python()
    if not path:
        raise RuntimeError("x2u_python is not set and this x2motion checkout is not known (rebuild with ros2/build.sh): "
                           "x2u_python:=<x2motion>/.venv-live/bin/python, or export X2U_PYTHON=that path")
    path = os.path.expanduser(path)
    if not os.access(path, os.X_OK):
        raise RuntimeError(f"x2u_python {path} is not an executable (x2u_python:=..., $X2U_PYTHON, or create "
                           "x2motion's .venv-live)")
    return path
