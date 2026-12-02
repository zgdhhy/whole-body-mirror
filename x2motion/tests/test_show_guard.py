"""x2u_show.guard (callbacks that raise do not stop the executor; a dead vital thread ends the process) and
launch_env's x2u python default. The ROS parts run in a child with ROS2 Humble and the x2u overlay sourced."""

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHOW_SRC = ROOT / "ros2" / "src" / "x2u_show"  # the source, not the overlay's copy: no rebuild needed
ROS_SETUP = Path("/opt/ros/humble/setup.bash")
OVERLAY = Path.home() / ".cache" / "x2u" / "ros2" / "install" / "setup.bash"


@pytest.fixture
def ros(tmp_path):
    if not ROS_SETUP.is_file() or not OVERLAY.is_file():
        pytest.skip("ROS2 Humble and the x2u overlay (ros2/build.sh) are needed")
    env = {k: v for k, v in os.environ.items() if k not in ("FASTRTPS_DEFAULT_PROFILES_FILE", "X2U_PYTHON")}
    env |= {"ROS_DOMAIN_ID": str(random.randint(150, 230)), "ROS_LOCALHOST_ONLY": "1", "PYTHONUNBUFFERED": "1"}

    def run(code, *argv, source=True, python=sys.executable, timeout=60):
        prefix = f"import sys; sys.path.insert(0, {str(SHOW_SRC)!r})\n" if source else ""
        cmd = ["bash", "-c", f'source "{ROS_SETUP}" && source "{OVERLAY}" && exec "$@"', "_",
               python, "-c", prefix + code, *argv]
        return subprocess.run(cmd, env=env, cwd=tmp_path, capture_output=True, text=True, timeout=timeout)

    return run


SPIN = r'''
import json, sys, threading, time
import rclpy
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from x2u_show import guard

ctx = rclpy.Context(); rclpy.init(context=ctx)
node = rclpy.create_node("guard_test", context=ctx)
calls = {"bad": 0, "good": 0}

def bad():
    calls["bad"] += 1
    if calls["bad"] == 1:
        raise RuntimeError("boom")

def good():
    calls["good"] += 1

node.create_timer(0.02, bad)
node.create_timer(0.02, good)
ex = (MultiThreadedExecutor(num_threads=2, context=ctx) if sys.argv[1] == "multi"
      else SingleThreadedExecutor(context=ctx))
ex.add_node(node)
t = threading.Thread(target=guard.spin, args=(ex, node.get_logger()), daemon=True)
t.start()
time.sleep(0.3)
first = dict(calls)
time.sleep(0.5)
alive = t.is_alive()
ex.shutdown()
t.join(2.0)
print("RESULT " + json.dumps({"first": first, "last": calls, "alive": alive, "ended": not t.is_alive()}))
node.destroy_node(); rclpy.shutdown(context=ctx)
'''


@pytest.mark.parametrize("kind", ["multi", "single"])
def test_a_callback_that_raises_does_not_stop_the_executor(ros, kind):
    out = ros(SPIN, kind)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, out.stdout + out.stderr
    r = json.loads(line[0][7:])
    assert r["alive"] and r["ended"]  # spinning after the error; returns on shutdown
    assert r["last"]["good"] > r["first"]["good"] > 3 and r["last"]["bad"] > r["first"]["bad"] > 1
    assert "boom" in out.stderr and "a callback raised" in out.stderr


VITAL = r'''
import sys, threading, time
import rclpy
from x2u_show import guard

rclpy.init()
node = rclpy.create_node("vital_test")
stopping = sys.argv[1] == "stopping"

def dies():
    time.sleep(0.2)
    raise ValueError("the loop broke")

guard.vital(dies, "the loop", node.get_logger(), lambda: stopping)
time.sleep(2.0)  # the main thread goes on, as serve's watchdog loop does
print("STILL ALIVE", flush=True)
'''


def test_a_dead_vital_thread_ends_the_process(ros):
    out = ros(VITAL, "running")
    assert out.returncode == 3, out.stdout + out.stderr
    assert "STILL ALIVE" not in out.stdout and "the loop broke" in out.stderr and "exiting" in out.stderr


def test_a_vital_thread_ending_while_stopping_is_quiet(ros):
    out = ros(VITAL, "stopping")
    assert out.returncode == 0 and "STILL ALIVE" in out.stdout, out.stdout + out.stderr


def test_x2u_python_defaults_to_this_checkout_from_the_source(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("launch_env_src", SHOW_SRC / "x2u_show" / "launch_env.py")
    launch_env = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch_env)
    monkeypatch.delenv("X2U_PYTHON", raising=False)
    assert launch_env.x2motion_root() == str(ROOT)
    assert launch_env.default_x2u_python() == str(ROOT / ".venv-live" / "bin" / "python")
    monkeypatch.setenv("X2U_PYTHON", "/x/python")
    assert launch_env.default_x2u_python() == "/x/python"


def test_x2u_python_defaults_to_this_checkout_when_installed(ros):
    # the overlay's copy knows the checkout from the path build.sh recorded
    code = ("from launch import LaunchContext\nfrom x2u_show import launch_env\n"
            "ctx = LaunchContext(); ctx.launch_configurations['x2u_python'] = ''\n"
            "print('RESULT', launch_env.__file__, launch_env.x2u_python(ctx))")
    out = ros(code, source=False, python="python3")  # as ros2 launch runs it (launch needs lark)
    line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, out.stdout + out.stderr
    installed, python = line[0].split()[1:]
    if not (Path(installed).parent.parent.parent.parent.parent / "share" / "x2u_show" / "x2motion_root").is_file():
        pytest.skip("the overlay predates build.sh recording the checkout: run ros2/build.sh")
    assert ".cache" in installed and python == str(ROOT / ".venv-live" / "bin" / "python")
