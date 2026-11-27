"""The play page's warm-up (热身; mocap in the code): a round of its own with a clock (start, pause, resume, stop, time
out), taken over by a game or a capture; the view from behind or from in front of the robot, and the camera move
between them going round the robot.

Runs on the tiny hopper robot of test_core with the show tests' fake bridge (no camera, no x2ultra)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from test_show import FakeBridge, show_workspace  # noqa: F401  (fixture)

from policy_arena.show.session import ShowCfg
from policy_arena.show.stage import ShowStageCfg


@pytest.fixture()
def play_stage(show_workspace, tmp_path):  # noqa: F811
    from policy_arena.play.holes import HoleStore
    from policy_arena.play.stage import PlayStage

    bridge = FakeBridge(["hip_l", "knee_l", "hip_r"])
    cfg = ShowStageCfg(show=ShowCfg(smoothing=0.0, entry_blend_s=0.1, trigger="button", round_s=0.0))
    stage = PlayStage(cfg, HoleStore(tmp_path / "holes"), bridge=bridge)
    stage.start(show_workspace / "show_policy")
    stage.session.now = lambda: stage.time
    return stage, bridge


def test_warmup_rounds(play_stage):
    from policy_arena.play.stage import MOCAP_S
    from policy_arena.play.web import PlayController

    stage, bridge = play_stage
    controller = PlayController(stage, bridge)
    s = stage.session
    assert s.round == "idle" and stage.mocap_state == "idle"
    controller.dispatch({"command": "mocap_stop"})  # nothing to stop
    controller.dispatch({"command": "mocap_pause"})  # nothing to pause
    assert s.round == "idle" and stage.mocap_state == "idle"

    controller.paused = True
    controller.dispatch({"command": "mocap_start"})
    assert stage.mocap_state == "running" and s.round == "running" and stage.mocaps == 1 and not controller.paused
    bridge.push([0.1, 0.2, 0.1], count=30)
    for _ in range(40):
        stage.step()
    assert stage.following and stage.mocap_left < MOCAP_S  # the robot follows, the clock runs

    controller.dispatch({"command": "mocap_pause"})  # the robot stops following, the clock holds
    left = stage.mocap_left
    for _ in range(20):
        stage.step()
    assert stage.mocap_state == "paused" and s.round == "idle" and stage.mocap_left == left
    controller.dispatch({"command": "mocap_start"})  # resumed: the same warm-up
    assert stage.mocap_state == "running" and s.round == "running" and stage.mocaps == 1 and stage.mocap_left == left

    controller.dispatch({"command": "capture_start"})  # a capture takes the round over
    assert stage.mocap_state == "idle" and s.round == "running" and stage.capture.state == "recording"
    controller.dispatch({"command": "mocap_start"})  # a new warm-up stops the capture
    assert stage.mocap_state == "running" and stage.capture.state != "recording" and stage.mocaps == 2

    stage.mocap_left = 0.05  # the clock runs out: back to idle, the robot stands
    for _ in range(5):
        stage.step()
    assert stage.mocap_state == "idle" and stage.mocap_last == "time" and s.round == "idle"
    assert stage.mocap_snapshot()["left"] == MOCAP_S


def view_page(stage, side, frame_y=0.45, aspect=16 / 9):
    controller = SimpleNamespace(side=side, frame_y=frame_y)
    return SimpleNamespace(play=stage, controller=controller, view=SimpleNamespace(follow_offset=np.zeros(3)),
                           fov=lambda: math.radians(75), aspect=lambda: aspect)


def test_views_from_behind_and_in_front(play_stage):
    from policy_arena.play.web import PlayWeb, orbit

    stage, _ = play_stage
    a = stage.agent
    root = a.robot.root_pos(a.data)[:2]
    w, x, y, z = a.robot.root_quat(a.data)
    forward = np.array([math.cos(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))),
                        math.sin(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))])
    behind, behind_at = PlayWeb.best_view(view_page(stage, "back"))
    front, front_at = PlayWeb.best_view(view_page(stage, "front"))
    assert float((behind[:2] - root) @ forward) < -1.0 and float((behind_at - behind)[:2] @ forward) > 0  # looks ahead
    assert float((front[:2] - root) @ forward) > 1.0 and float((front_at - front)[:2] @ forward) < 0  # looks back at it
    # a tall window: further back to fit the arms; little room above the panel: further back to fit the robot
    tall, _ = PlayWeb.best_view(view_page(stage, "front", aspect=0.5))
    low, _ = PlayWeb.best_view(view_page(stage, "front", frame_y=0.15))
    for far in (tall, low):
        assert np.linalg.norm(far[:2] - root) > np.linalg.norm(front[:2] - root)
    # the move from behind to the front swings round the robot, never through it
    radius = min(np.linalg.norm(behind[:2] - root), np.linalg.norm(front[:2] - root))
    for k in np.linspace(0, 1, 11):
        p = orbit(behind, front, root, k)
        assert np.linalg.norm(p[:2] - root) >= radius - 1e-6
    assert np.allclose(orbit(behind, front, root, 0), behind) and np.allclose(orbit(behind, front, root, 1), front)


def test_knock_back(play_stage):
    """A shattered wall's knock-back: the policy cut off, the robot thrown along the push, back on its stand after."""
    from policy_arena.play.stage import KNOCK_S

    stage, bridge = play_stage
    stage.begin_round("game")
    bridge.push([0.1, 0.2, 0.1], count=30)
    for _ in range(30):
        stage.step()
    a = stage.agent
    x0 = a.robot.root_pos(a.data)[:2].copy()
    calls = []
    act = a.act
    a.act = lambda: calls.append(1) or act()  # the policy's half of a step, counted
    stage.knock_back(np.array([1.0, 0.0]), "test")
    assert stage.knocked and not stage.following
    for _ in range(10):
        stage.step()
    assert not calls  # no policy while flying
    assert a.robot.root_pos(a.data)[0] - x0[0] > 0.1  # thrown along +x
    for _ in range(int(KNOCK_S / a.control_dt) + 5):
        stage.step()
    assert not stage.knocked and stage.session.mode in ("stand", "entering", "live")  # back on its stand, following again
