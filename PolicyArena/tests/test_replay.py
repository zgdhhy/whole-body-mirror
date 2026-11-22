"""Motion replay (no policy) and the shared core it is built on, on the tiny self-contained robot."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import yaml
from test_core import JOINTS

from policy_arena.core.clock import Clock
from policy_arena.core.display import Display
from policy_arena.replay.cli import build_stage
from policy_arena.replay.stage import ReplayCfg, ReplayStage, robot_for_motions


def _clip(path, T=31, fps=30.0, root_z=0.55, joints=None, names=JOINTS):
    jp = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1)) if joints is None else joints
    kw = {"joint_names": np.array(names)} if names is not None else {}
    np.savez(path, fps=fps, root_pos=np.tile([0, 0, root_z], (T, 1)), root_quat=np.tile([1.0, 0, 0, 0], (T, 1)),
             joint_pos=jp, **kw)
    return path


@pytest.fixture()
def stage(workspace) -> ReplayStage:
    st = ReplayStage()
    st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "stand.npz")
    return st


def test_puppet_shows_the_recorded_frames(stage):
    p = stage.puppets[0]
    assert p.kind == "replay" and p.error is None and p.ref.fps == 30.0 and p.ref.T == 61  # the clip's own rate
    for _ in range(10):
        stage.step()
    assert p.frame == 10 and np.allclose(p.data.qpos, p.ref.qpos[10])
    assert np.allclose(p.data.xpos[p.robot.root_body_id], p.ref.root_pos[10])  # forwarded, not just written


def test_seek_step_back_and_loop(stage):
    p = stage.puppets[0]
    assert stage.duration == pytest.approx(60 / 30)  # time of the last frame
    stage.seek(1.0)
    assert p.frame == 30 and stage.time == pytest.approx(1.0)
    stage.step_by(-3)
    assert p.frame == 27
    stage.seek(99.0)  # clamped to the last frame; stepping back from there moves
    assert p.frame == 60
    stage.step_by(-1)
    assert p.frame == 59
    stage.seek(stage.duration)
    episode = p.episode
    for _ in range(2):  # one period ends the clip (the last frame stays on screen), the next one loops
        stage.step()
    assert p.episode == episode + 1 and p.frame == 0
    stage.cfg.on_end = "stop"
    stage.seek(stage.duration)
    for _ in range(5):
        stage.step()
    assert p.done and p.frame == 60
    stage.seek(0.5)  # seeking revives a finished clip
    assert not p.done and p.frame == 15


def test_playback_rate_and_shared_reference(workspace):
    st = build_stage([str(workspace / "robot" / "robot.xml")] * 2, [str(workspace / "stand.npz")], ReplayCfg(fps=50))
    a, b = st.puppets
    assert a.name != b.name and a.color != b.color
    assert a.ref is b.ref and a.ref.fps == 50 and a.ref.T == 101  # resampled once, shared
    assert a.check is b.check


def test_checks_find_joint_range_and_floor_problems(workspace):
    T = 20
    joints = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1))
    joints[5:8, 0] = 1.5  # hip_l range is [-1, 1]
    _clip(workspace / "bad.npz", T=T, root_z=0.3, joints=joints)  # legs are 0.55 m long: they reach into the floor
    st = ReplayStage()
    p = st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "bad.npz")
    summary = p.check.summary()
    assert summary["joint_frames"] == 3 and summary["max_joint"] == "hip_l"
    assert summary["max_joint_excess"] == pytest.approx(0.5)
    assert summary["floor_frames"] == T and summary["max_floor_penetration"] > 0.1
    st.seek(6 / 30)
    row = st.frame_rows()[0]
    assert row["joints_over"] == 1 and row["worst_joint"] == "hip_l" and row["joint_excess"] == pytest.approx(0.5)
    assert np.isclose(p.data.qpos[p.robot.qadr[0]], 1.5)  # shown as recorded, not clipped to the range
    assert p.joint_unit("hip_l") == ("deg", pytest.approx(180 / np.pi))
    st.seek(0.0)
    assert st.frame_rows()[0]["joints_over"] == 0


def test_incompatible_clip_keeps_the_stage_alive(workspace):
    _clip(workspace / "other.npz", names=["a", "b", "c", "d"])
    st = ReplayStage()
    p = st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "other.npz")
    assert p.error and "lacks joints" in p.error and p.ref is None and p.frame_check() is None
    st.step()
    st.add_motions(workspace / "stand.npz")  # the next clip plays
    assert p.error is None and p.ref is not None


def test_robot_found_above_the_motions(workspace):
    root = workspace / "my_robot"
    (root / "motions" / "walk").mkdir(parents=True)
    (root / "robot.xml").write_text((workspace / "robot" / "robot.xml").read_text())
    (root / "robot.yaml").write_text(yaml.safe_dump({"name": "hopper", "mjcf": "robot.xml"}))
    clip = _clip(root / "motions" / "walk" / "w.npz")
    assert robot_for_motions(clip) == root and robot_for_motions(root / "motions") == root
    st = ReplayStage()
    st.add_motions(root / "motions")
    assert [p.name for p in st.puppets] == ["hopper"] and st.puppets[0].ref is not None
    st.add_motions(clip)  # a robot is on stage already: nothing is added
    assert len(st.puppets) == 1
    st2 = build_stage([], [str(clip)], ReplayCfg())
    assert [p.name for p in st2.puppets] == ["hopper"]


def test_display_draws_puppets_without_ghosts(stage):
    d = Display(stage)
    assert list(d.maps[0]) == ["r"] and list(d.geoms[0]) == ["r"]
    stage.seek(1.0)
    d.sync()
    p = stage.puppets[0]
    assert np.allclose(d.data.xpos[d.root_body[0]], p.data.xpos[p.robot.root_body_id])


def test_clock_paces_and_single_steps(stage):
    clock = Clock(stage)
    simulated = clock.advance(0.1)
    assert simulated == pytest.approx(0.1, abs=stage.dt) and stage.puppets[0].frame == 3
    clock.request_step()
    clock.request_step()
    assert clock.paused and clock.advance(1.0) == pytest.approx(stage.dt) and clock.pending == 1
    assert clock.change_speed(1) == 2.0 and clock.change_speed(-10) == clock.speeds[0]


def test_replay_never_imports_the_policy_arena():
    code = ("import sys, policy_arena.replay.web, policy_arena.replay.native, policy_arena.replay.cli\n"
            "bad = [m for m in sys.modules if m.startswith('policy_arena.') and not m.startswith(('policy_arena.core', 'policy_arena.replay'))]\n"
            "assert not bad and 'onnxruntime' not in sys.modules, bad")
    subprocess.run([sys.executable, "-c", code], check=True)
    code = ("import sys, policy_arena.core.stage, policy_arena.core.display, policy_arena.core.ui.viewer, policy_arena.core.ui.scene\n"
            "bad = [m for m in sys.modules if m.startswith('policy_arena.') and not m.startswith('policy_arena.core')]\n"
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_moved_modules_keep_their_old_names():
    import policy_arena.core.motion
    import policy_arena.motion

    assert policy_arena.motion is policy_arena.core.motion


def test_cli_replay_starts_the_web_front_end(workspace, monkeypatch):
    from policy_arena.cli import main
    from policy_arena.replay import web

    loaded = {}

    class CaptureUI:
        def __init__(self, stage, **options):
            loaded["stage"], loaded["options"] = stage, options

        def run(self):
            loaded["started"] = True

    monkeypatch.setattr(web, "ReplayWeb", CaptureUI)
    monkeypatch.setattr(sys, "argv", ["arena", "replay", "--ui", "web", "--robot", str(workspace / "robot" / "robot.xml"),
                                      "--motions", str(workspace / "stand.npz"), "--fps", "50", "--port", "0"])
    main()
    st = loaded["stage"]
    assert loaded["started"] and isinstance(st, ReplayStage) and st.clip_name == "stand"
    assert st.puppets[0].ref.fps == 50 and loaded["options"]["port"] == 0


def test_cli_native_replay_needs_a_robot(workspace, monkeypatch):
    from policy_arena.cli import main

    monkeypatch.setattr(sys, "argv", ["arena", "replay", "--ui", "native", "--motions", str(workspace / "stand.npz")])
    with pytest.raises(SystemExit, match="needs a robot"):
        main()


def test_check_timeline_and_problem_segments(workspace):
    T = 40
    joints = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1))
    joints[5:8, 0] = 1.5
    joints[20:22, 0] = 1.2
    _clip(workspace / "bad.npz", T=T, joints=joints)
    st = ReplayStage()
    p = st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "bad.npz")
    segments = [s for s in p.check.segments() if s["check"] == "joint"]
    assert [(s["start"], s["end"]) for s in segments] == [(5, 7), (20, 21)]
    assert segments[0]["peak"] == pytest.approx(0.5) and segments[1]["peak"] == pytest.approx(0.2)
    timeline = p.check.timeline(bins=10)
    assert timeline["bins"] == 10 and len(timeline["joint"]) == 10
    assert max(timeline["joint"]) == pytest.approx(0.5)  # max-pooled: the spike survives
    # problem navigation from the start: first span, then the next, then none
    assert st.problem_at(1, "joint") == pytest.approx(5 / 30)
    st.seek(5 / 30)
    assert st.problem_at(1, "joint") == pytest.approx(20 / 30) and st.problem_at(-1, "joint") is None


def test_set_fps_keeps_the_time(stage):
    stage.seek(1.0)
    stage.set_fps(50)
    p = stage.puppets[0]
    assert p.ref.fps == 50 and p.frame == 50 and stage.time == pytest.approx(1.0)
    stage.set_fps(None)
    assert p.ref.fps == 30 and p.frame == 30


def test_web_snapshot_and_commands(workspace):
    from policy_arena.replay.web import ReplayWeb

    st = ReplayStage()
    ui = ReplayWeb(st, host="127.0.0.1", port=0, lang="en", file_dialog="web")
    control = ui.controller
    try:
        state = ui.state()
        assert state["schema_version"] == 1 and state["robots"] == [] and state["sources"] == []
        assert state["config"] == {"lang": "en", "native_picker": False}
        control.dispatch({"command": "import", "kind": "robot", "reference": str(workspace / "robot" / "robot.xml")})
        result = control.dispatch({"command": "import", "kind": "motions", "reference": str(workspace / "stand.npz")})
        assert "stand.npz" in result["message"]
        control.dispatch({"command": "step"})
        control.dispatch({"command": "step"})
        control.dispatch({"command": "back"})
        assert control.paused and st.puppets[0].frame == 1
        control.dispatch({"command": "seek", "time": 1.0})
        ui.refresh_state()
        robot = ui.state()["robots"][0]
        assert robot["frame"] == 30 and robot["frames"] == 61 and robot["fps"] == 30
        assert robot["check"]["joints_over"] == 0 and robot["summary"]["frames"] == 61
        assert robot["timeline"]["bins"] == 61
        assert {seg["check"] for seg in robot["segments"]} <= {"floor"}  # the standing clip's feet touch 2.5 cm into the floor
        assert [j["name"] for j in robot["joints"]] == JOINTS and robot["joints"][0]["unit"] == "rad"
        assert ui.state()["clip"]["time"] == pytest.approx(1.0) and ui.state()["playback"]["fps"] is None
        assert control.dispatch({"command": "problem", "direction": 1, "check": "joint"}) == {"ok": True, "found": False}
        control.dispatch({"command": "settings", "fps": 50, "speed": 2, "layout": "overlay"})
        assert st.puppets[0].ref.fps == 50 and control.speed == 2 and st.cfg.layout == "overlay"
        first = st.puppets[0].id
        added = control.dispatch({"command": "import", "kind": "robot", "reference": str(workspace / "robot" / "robot.xml")})
        control.dispatch({"command": "visibility", "robot": first, "visible": False})
        assert not st.puppets[0].visible and added["robot"] == st.puppets[1].id
        control.dispatch({"command": "remove", "robot": first})
        assert len(st.puppets) == 1
        for bad in ({"command": "seek", "time": "x"}, {"command": "problem", "direction": 2},
                    {"command": "settings", "fps": 33}, {"command": "settings", "ghost": True},
                    {"command": "select", "clip": "nope"}, {"command": "remove", "robot": first},
                    {"command": "import", "kind": "policy", "reference": "x"}, {"command": "nope"}):
            with pytest.raises(ValueError):
                control.dispatch(bad)
        with pytest.raises(FileNotFoundError):
            control.dispatch({"command": "import", "kind": "motions", "reference": str(workspace / "missing")})
        listing = control.files(str(workspace / "robot"), "robot")
        assert [e["name"] for e in listing["entries"]] == ["robot.xml"]
    finally:
        ui.close()


def test_web_page_and_api_over_http(workspace):
    import asyncio
    import threading

    from aiohttp import ClientSession

    from policy_arena.replay.web import ReplayWeb

    st = ReplayStage()
    st.add_robot(workspace / "robot" / "robot.xml")
    st.add_motions(workspace / "stand.npz")
    ui = ReplayWeb(st, host="127.0.0.1", port=0, file_dialog="web")
    thread = threading.Thread(target=ui.run, daemon=True)
    thread.start()

    async def check():
        base = f"http://127.0.0.1:{ui.port}"
        async with ClientSession() as client:
            async with client.get(base + "/") as response:
                page = await response.text()
                assert response.status == 200 and "replay.js" in page and "kit.js" in page
            for asset in ("kit.js", "base.css", "replay.js", "replay.css", "Barlow-Regular.ttf"):
                async with client.get(base + "/static/" + asset) as response:
                    assert response.status == 200, asset
            async with client.get(base + "/static/client.js") as response:
                assert response.status == 404  # the policy page's script is not served here
            async with client.post(base + "/api/command", json={"command": "seek", "time": 0.5}) as response:
                assert (await response.json())["ok"]
            async with client.get(base + "/api/state") as response:
                state = await response.json()
                assert state["robots"][0]["frame"] == 15
            async with client.post(base + "/api/command", json={"command": "seek"}) as response:
                assert response.status == 400
            async with client.ws_connect(base + "/api/live") as socket:
                message = await socket.receive_json(timeout=5)
                assert message["schema_version"] == 1 and message["clip"]["name"] == "stand"
            async with client.get(base + "/api/report") as response:
                assert "motion-replay-report.json" in response.headers["Content-Disposition"]
            async with client.get(base + "/scene/") as response:
                assert response.status == 200

    try:
        asyncio.run(check())
    finally:
        ui.stopped = True
        thread.join(timeout=5)
        ui.close()
