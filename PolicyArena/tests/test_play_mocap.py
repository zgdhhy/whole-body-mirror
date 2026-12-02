"""The play page's warm-up (热身; mocap in the code): a round of its own with a clock (start, pause, resume, stop, time
out), taken over by a game or a capture; the view from behind or from in front of the robot, and the camera move
between them going round the robot.

Runs on the tiny hopper robot of test_core with the show tests' fake bridge (no camera, no x2motion)."""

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
    stage.mocap_duration = lambda: 60.0  # not the machine's shared settings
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
    return SimpleNamespace(play=stage, controller=controller, view=SimpleNamespace(follow_offset=np.zeros(3), settled_offset=lambda: np.zeros(2)),
                           fov=lambda: math.radians(75), aspect=lambda: aspect)


def test_views_from_behind_and_in_front(play_stage):
    from policy_arena.play.web import PlayWeb, orbit

    stage, _ = play_stage
    a = stage.agent
    root = a.robot.root_pos(a.data)[:2]
    forward = np.array([1.0, 0.0])  # the camera's frame: +x, whichever way the robot faces
    behind, behind_at = PlayWeb.best_view(view_page(stage, "back"))
    front, front_at = PlayWeb.best_view(view_page(stage, "front"))
    assert float((behind[:2] - root) @ forward) < -1.0 and float((behind_at - behind)[:2] @ forward) > 0  # looks ahead
    assert float((front[:2] - root) @ forward) > 1.0 and float((front_at - front)[:2] @ forward) < 0  # looks back at it
    a.data.qpos[3:7] = [math.cos(0.4), 0.0, 0.0, math.sin(0.4)]  # the robot turned: the view does not turn with it
    import mujoco
    mujoco.mj_kinematics(a.robot.model, a.data)
    turned, turned_at = PlayWeb.best_view(view_page(stage, "back"))
    assert np.allclose(turned, behind) and np.allclose(turned_at, behind_at)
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


def test_warmup_auto_start(play_stage):
    """The auto start: a person locked in the standing zone on both feet AUTO_STAND_S in all starts a warm-up (x2motion
    told to recalibrate when they step in); a short break keeps the count, a long one restarts it; the same person
    does not start another by standing on; off, nothing starts."""
    from policy_arena.play.stage import AUTO_GAP_S, AUTO_GRACE_S, AUTO_STAND_S, MOCAP_S

    stage, bridge = play_stage
    commands = []
    bridge.command = lambda name, **kw: commands.append(name)
    bridge.zone = {"calibrated": True, "present": True, "actor_id": 3}
    feet = {"down": True}
    stage._feet_down = lambda: feet["down"]
    dt = stage.agent.control_dt

    def run(seconds):
        for _ in range(round(seconds / dt)):
            stage.step()

    run(AUTO_STAND_S + 1)  # the switch is off
    assert stage.mocap_state == "idle" and stage.auto_snapshot()["state"] == "off"
    stage.set_mocap_auto(True)
    run(0.5)
    assert commands == ["rezero_heading"] and stage.mocap_state == "idle"
    assert 0 < stage.auto_snapshot()["progress"] < 1
    feet["down"] = False
    run(AUTO_GAP_S * 0.6)  # a short break: the count holds
    feet["down"] = True
    run(AUTO_STAND_S - 0.5 + 0.1)
    assert stage.mocap_state == "running"
    stage.mocap_left = 0.05
    run(0.2)  # its time is up; the same person stands on: no new one
    assert stage.mocap_state == "idle" and stage.mocap_last == "time"
    run(AUTO_STAND_S + 1)
    assert stage.mocap_state == "idle" and stage.auto_snapshot()["state"] == "again"
    bridge.zone = {"calibrated": True, "present": True, "actor_id": 4}  # someone new steps in, then off their feet
    run(AUTO_GRACE_S + 0.2)
    feet["down"] = False
    run(AUTO_GAP_S + 0.5)
    assert stage.mocap_state == "idle" and stage.auto_snapshot()["progress"] == 0
    feet["down"] = True
    run(AUTO_STAND_S + 0.1)
    assert stage.mocap_state == "running" and stage.mocap_left > MOCAP_S - 1
    bridge.zone = {"calibrated": False, "error": "no zone file"}
    stage.mocap_stop()
    assert stage.auto_snapshot() == {"state": "unavailable", "reason": "no zone file"}



def test_warmup_takes_the_shows_round_length(play_stage, tmp_path, monkeypatch):
    """The warm-up's length is the show's round length in the shared settings (read again when the file changed);
    0 there: until stopped, the clock counting up."""
    from policy_arena.play.stage import PlayStage
    from policy_arena.show import livecfg

    stage, bridge = play_stage
    del stage.mocap_duration  # the real one
    cfg = tmp_path / "live.yaml"
    monkeypatch.setattr(livecfg, "CONFIG_PATH", cfg)
    PlayStage._round_cache = (None, 0.0)
    cfg.write_text("version: 1\nround_s: 45\n")
    stage.mocap_start()
    assert stage.mocap_total == 45 and stage.mocap_snapshot()["duration"] == 45
    stage.mocap_stop()
    import os
    cfg.write_text("version: 1\nround_s: 0\n")
    os.utime(cfg, (1, 1))  # surely another stamp
    stage.mocap_start()
    bridge.push([0.1, 0.2, 0.1], count=30)
    for _ in range(int(2.0 / stage.agent.control_dt)):
        stage.step()
    snap = stage.mocap_snapshot()
    assert stage.mocap_state == "running" and snap["duration"] == 0 and snap["elapsed"] > 1.5  # no time limit
