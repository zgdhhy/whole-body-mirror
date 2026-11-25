"""The live show without a camera: the reference ring (LiveRefTrack), the bridge protocol and process (its replay
source), the session (jitter buffer, lookahead, stand, entry, smoothing, falls) with a fake bridge, and the web API.

Runs on the tiny hopper robot of test_core (no external data); the MorphMimic X2 package is tested in
test_morphmimic_x2.py."""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from policy_arena.agent import Agent
from policy_arena.core.motion import load_clip
from policy_arena.core.reference import IncompatibleClip, LiveRefTrack, RefTrack, map_joints
from policy_arena.core.robot import load_robot
from policy_arena.show import bridge as wire
from policy_arena.show.session import ShowCfg, gaussian_kernel, smoothing_radius
from policy_arena.show.stage import ShowStage, ShowStageCfg
from test_core import JOINTS

STAND = {"base_pos": [0.0, 0.0, 0.55], "base_quat": [1.0, 0.0, 0.0, 0.0], "joint_pos": {"hip_l": 0.1, "knee_l": 0.2, "hip_r": 0.1, "knee_r": 0.2}}


@pytest.fixture()
def show_workspace(workspace: Path) -> Path:
    """The hopper with a robot.yaml (a stand, an untracked joint) and a policy that holds the default pose."""
    robot = workspace / "robot"
    (robot / "robot.yaml").write_text(yaml.safe_dump({
        "mjcf": "robot.xml", "untracked_joints": ["knee_r"], "stand": STAND, "show": {"fall_height": -1.0, "fall_tilt_deg": 180},
    }))
    pol = workspace / "show_policy"
    pol.mkdir()
    (pol / "hold.py").write_text('''
import numpy as np

class Hold:
    lookahead_frames = 4

    def __init__(self, spec, robot):
        self.windows = []

    def act(self, inputs, agent):
        self.windows.append(agent.ref.window(agent.frame, self.lookahead_frames))
        assert agent.ref.window(agent.frame, self.lookahead_frames).max() <= agent.ref.last
        return np.zeros(len(agent.joint_names))
''')
    (pol / "policy.yaml").write_text(yaml.safe_dump({
        "name": "hold", "robot": "../robot/robot.yaml", "format": "plugin", "plugin": "hold.py:Hold", "control_dt": 0.02,
        "default_joint_pos": [0.1, 0.2, 0.1, 0.2], "action": {"scale": 0.5, "control": "pd", "kp": 60.0, "kd": 2.0},
    }))
    # an x2ultra-style clip (clip_npz contract) of the hopper without knee_r
    T = 150
    t = np.arange(T) / 50
    names = ["hip_l", "knee_l", "hip_r"]
    jp = np.tile([0.1, 0.2, 0.1], (T, 1)) + 0.05 * np.sin(2 * np.pi * t)[:, None]
    np.savez(workspace / "x2u_clip.npz", fps=np.array([50.0], np.float32), joint_names=np.array(names),
             joint_pos=jp.astype(np.float32), joint_vel=np.gradient(jp, 0.02, axis=0).astype(np.float32),
             root_pos_w=np.tile([0.0, 0.0, 0.55], (T, 1)).astype(np.float32),
             root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)).astype(np.float32),
             root_lin_vel_w=np.zeros((T, 3), np.float32), root_ang_vel_w=np.zeros((T, 3), np.float32))
    return workspace


# ---------------------------------------------------------------------- reference


def test_untracked_joints_are_filled_with_the_default_pose(show_workspace):
    r = load_robot(show_workspace / "robot")
    idx, fill = map_joints(r, ["hip_l", "knee_l", "hip_r"])
    assert fill.tolist() == [False, False, False, True]
    clip = load_clip(show_workspace / "x2u_clip.npz", r.root_body)
    ref = RefTrack(clip, r, 50)
    assert np.allclose(ref.joint_pos[:, 3], r.default_joint_pos[3]) and np.allclose(ref.joint_vel[:, 3], 0)
    with pytest.raises(IncompatibleClip):
        map_joints(r, ["hip_l", "knee_l"])  # knee_r may be missing, hip_r may not
    with pytest.raises(ValueError, match="untracked joints not found"):
        (show_workspace / "robot" / "robot.yaml").write_text(yaml.safe_dump({"mjcf": "robot.xml", "untracked_joints": ["nope"]}))
        load_robot(show_workspace / "robot")


def test_live_ref_track_matches_ref_track(show_workspace):
    r = load_robot(show_workspace / "robot" / "robot.xml")
    clip = load_clip(show_workspace / "stand.npz", r.root_body)
    ref = RefTrack(clip, r, 50)
    live = LiveRefTrack(r, 50, capacity=32)
    for f in range(ref.T):
        assert live.append(ref.root_pos[f], ref.root_quat[f], ref.joint_pos[f], ref.joint_vel[f], ref.root_lin_vel_w[f], ref.root_ang_vel_w[f]) == f
    assert live.T == ref.T and live.last == ref.last and live.first == ref.T - 32
    frames = np.arange(live.first, live.T)
    for name in LiveRefTrack.ARRAYS:
        assert np.allclose(getattr(live, name)[frames], getattr(ref, name)[frames], equal_nan=True), name
    f = live.last - 3
    assert np.allclose(live.joint_pos[f, 2], ref.joint_pos[f, 2])  # tuple keys index the frame axis
    assert live.window(live.last - 1, 4).tolist() == [live.last - 1, live.last, live.last, live.last]
    with pytest.raises(IndexError):
        live.joint_pos[live.first - 1]  # overwritten in the ring
    with pytest.raises(IndexError):
        live.joint_pos[live.last + 1]
    live.clear()
    assert live.T == 0 and live.last == -1


# ---------------------------------------------------------------------- protocol


def test_protocol_round_trips_in_any_chunking():
    J = 4
    frame = wire.pack_frame(123, 7, True, 2, 3.5, np.arange(J), -np.arange(J), [1, 2, 3], [1, 0, 0, 0], [0.1, 0, 0], [0, 0, 0.2])
    camera = wire.pack_camera(456, {"tracking": True, "bbox": [0.1, 0.2, 0.3, 0.4]}, wire.BLANK_JPEG)
    hello = wire.pack_json(wire.HELLO, {"joint_names": JOINTS})
    stream = hello + frame + camera
    for chunk in (1, 7, len(stream)):
        reader, messages = wire.Reader(), []
        for i in range(0, len(stream), chunk):
            messages += reader.feed(stream[i:i + chunk])
        assert [kind for kind, _ in messages] == [wire.HELLO, wire.FRAME, wire.CAMERA]
    f = wire.unpack_frame(messages[1][1], J)
    assert (f.stamp_ns, f.seq, f.valid, f.heading_epoch, f.sample_age_ms) == (123, 7, True, 2, 3.5)
    assert np.allclose(f.joint_vel, -np.arange(J)) and np.allclose(f.root_ang_vel_w, [0, 0, 0.2])
    stamp, meta, jpeg = wire.unpack_camera(messages[2][1])
    assert stamp == 456 and meta["bbox"] == [0.1, 0.2, 0.3, 0.4] and jpeg[:2] == b"\xff\xd8"
    with pytest.raises(wire.ProtocolError):
        wire.Reader().feed(b"XXXX" + stream[4:])
    with pytest.raises(wire.ProtocolError):
        wire.unpack_frame(messages[1][1], J + 1)


def test_bridge_imports_only_the_standard_library_and_numpy_at_the_top():
    tree = ast.parse(Path(wire.__file__).read_text())
    top = {alias.name.split(".")[0] for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))
           for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")])}
    assert top <= {"__future__", "argparse", "json", "os", "signal", "socket", "struct", "sys", "threading", "time",
                   "dataclasses", "pathlib", "numpy"}, top
    lazy = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
            for alias in (node.names if isinstance(node, ast.Import) else [ast.alias(node.module or "")])}
    assert "policy_arena" not in lazy and lazy - top <= {"cv2", "x2u", "traceback"}


def test_show_modules_do_not_load_the_camera_stack():
    code = ("import sys, policy_arena.cli, policy_arena.show.web, policy_arena.show.cli\n"
            "bad = [m for m in ('cv2', 'mediapipe', 'x2u') if m in sys.modules]\n"
            "assert not bad, bad")
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------- bridge process


def wait(predicate, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_bridge_process_streams_a_replay_clip(show_workspace):
    from policy_arena.show.link import BridgeOptions, BridgeProcess

    logs = []
    b = BridgeProcess(sys.executable, BridgeOptions(source="replay:" + str(show_workspace / "x2u_clip.npz"), camera_fps=10,
                                                    extra=("--drop", "5-9")), on_log=lambda m, k: logs.append(m))
    try:
        b.start()
        assert wait(lambda: b.state == "running") and b.hello["joint_names"] == ["hip_l", "knee_l", "hip_r"]
        time.sleep(1.2)
        frames = b.drain_frames()
        seqs = [f.seq for _, f, _ in frames]
        assert 35 <= len(frames) <= 70 and not set(range(5, 10)) & set(seqs) and seqs == sorted(seqs)
        assert b.camera() is not None and b.stats.get("frame_hz")
        b.command("rezero_heading")
        assert wait(lambda: any(f.heading_epoch == 1 for _, f, _ in b.drain_frames()), 2)
        generation = b.generation
        b.restart()
        assert wait(lambda: b.generation == generation + 1 and b.state == "running")
        assert all(g == b.generation for g, _, _ in b.drain_frames())
        pid = b.pid
    finally:
        b.stop()
    assert b.state == "stopped" and b.returncode == 0
    assert wait(lambda: subprocess.run(["kill", "-0", str(pid)], capture_output=True).returncode != 0, 3)


def test_bridge_process_reports_a_stall_and_a_missing_python(show_workspace, tmp_path):
    from policy_arena.show import link
    from policy_arena.show.link import BridgeOptions, BridgeProcess

    missing = BridgeProcess(tmp_path / "nope" / "python", BridgeOptions(source="webcam:0"))
    missing.start()
    assert missing.state == "error" and "not found" in missing.error
    stalled = BridgeProcess(sys.executable, BridgeOptions(source="replay:" + str(show_workspace / "x2u_clip.npz"), camera_fps=0,
                                                          extra=("--stall", "20-100000")))
    old = link.STALL_AFTER
    link.STALL_AFTER = 0.6
    try:
        stalled.start()
        assert wait(lambda: stalled.state == "running", 10)
        assert wait(lambda: stalled.state == "stalled", 5)
    finally:
        link.STALL_AFTER = old
        stalled.stop()
    with pytest.raises(ValueError):
        link.check_source("video:" + str(tmp_path / "missing.mp4"))
    assert link.check_source("webcam") == "webcam:0"
    assert link.check_source("ros") == "ros:/x2u/camera/image_raw/compressed"
    assert link.check_source("ros:/cam/compressed") == "ros:/cam/compressed"
    for bad in ("ros:cam", "ros:/a b", "webcam:/dev/no-such-camera", "webcam:x"):
        with pytest.raises(ValueError):
            link.check_source(bad)
    assert BridgeOptions(source="ros:/t").args()[:4] == ["--source", "ros:/t", "--camera-capture", "1280x1024"]


def test_bridge_round_command_and_zone_message_cross_the_socket():
    """The round state reaches the bridge (and a new bridge on HELLO); the bridge's ZONE snapshot reaches the show."""
    from policy_arena.show.link import BridgeOptions, BridgeProcess

    ours, theirs = __import__("socket").socketpair()
    process = BridgeProcess(sys.executable, BridgeOptions(source="webcam:0"))
    remote = wire.Link(theirs)
    try:
        process.set_round("running")  # no bridge yet: kept for the next one
        assert process.round == "running" and remote.round == "idle"
        process.generation, process._sock = 1, ours
        reader = threading.Thread(target=process._read, args=(ours, 1), daemon=True)
        reader.start()
        zone = {"calibrated": True, "present": True, "actor_id": 2, "state": "LOCKED"}
        remote.send(wire.pack_json(wire.ZONE, zone))
        remote.send(wire.pack_json(wire.HELLO, {"joint_names": ["a"], "perception": "pear"}))
        assert wait(lambda: remote.round == "running", 5) and wait(lambda: process.zone == zone, 5)
        assert process.snapshot()["zone"] == zone
        process.set_round("idle")
        assert wait(lambda: remote.round == "idle", 5)
    finally:
        remote.stop.set()
        theirs.close()
        ours.close()


# ---------------------------------------------------------------------- session


class FakeBridge:
    """The BridgeProcess interface the session reads; frames are pushed by the test."""

    def __init__(self, names):
        self.state, self.generation, self.stats = "running", 1, {}
        self.hello = {"joint_names": names}
        self.options = type("Options", (), {"root_translation": False})()
        self.frames: list = []
        self.seq = 0
        self.zone = None  # the standing zone's snapshot (ZONE)
        self.rounds: list[str] = []  # the round states the session told the bridge

    def set_round(self, state):
        self.rounds.append(state)

    def push(self, joint_pos, valid=True, epoch=0, yaw=0.0, xy=(0.0, 0.0), count=1):
        for _ in range(count):
            self.seq += 1
            q = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            self.frames.append((self.generation, wire.WireFrame(time.time_ns(), self.seq, valid, epoch, 0.0, np.asarray(joint_pos, float),
                                                                np.zeros(len(joint_pos)), np.array([xy[0], xy[1], 0.55]), q,
                                                                np.zeros(3), np.zeros(3)), time.monotonic()))

    def drain_frames(self):
        out, self.frames = self.frames, []
        return out


@pytest.fixture()
def session_stage(show_workspace):
    bridge = FakeBridge(["hip_l", "knee_l", "hip_r"])
    stage = ShowStage(ShowStageCfg(show=ShowCfg(smoothing=0.0, entry_blend_s=0.1)), bridge=bridge)
    agent = stage.start(show_workspace / "show_policy")
    stage.session.now = lambda: stage.time  # wall clock = simulated clock
    return stage, bridge, agent


def test_session_waits_on_the_stand_and_enters_the_stream(session_stage):
    stage, bridge, agent = session_stage
    s = stage.session
    assert s.mode == "stand" and s.K == 4 and agent.ref is s.track
    stand_q = agent.ref.joint_pos[agent.frame].copy()
    for _ in range(5):
        stage.step()
    assert s.mode == "stand" and np.allclose(agent.ref.joint_pos[agent.ref.last], stand_q)
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
        # the lookahead invariant: the window the policy read (frame .. frame + K - 1 before the step) was real
        assert stage.session.track.last >= agent.frame + s.K - 1
    assert s.mode == "live" and not agent.done
    last = agent.ref.joint_pos[agent.ref.last]
    assert np.allclose(last[:3], [0.3, 0.4, 0.3]) and np.isclose(last[3], agent.robot.default_joint_pos[3])
    assert max(w.max() for w in agent.backend.obj.windows) <= agent.ref.last


def test_session_holds_on_underruns_and_counts_them(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    before = stage.session.underruns
    for _ in range(10):  # the stream stops: the last frame is held, velocities zero
        stage.step()
    assert stage.session.underruns > before
    assert np.allclose(agent.ref.joint_vel[agent.ref.last], 0) and not agent.done


def test_session_extra_buffer_delays_the_playout(session_stage):
    stage, bridge, agent = session_stage
    stage.session.cfg.extra_buffer = 5
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert stage.session.lag == 5 and stage.session.delay_ms == pytest.approx((4 + 5) * 20)


def test_session_lookahead_setting_shortens_the_delay(session_stage):
    stage, bridge, agent = session_stage
    s = stage.session
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert s.K == s.K_policy == 4 and s.mode == "live"
    s.set_lookahead(2)
    assert s.K == 2 and s.track.last == agent.frame + 2 and s.delay_ms == pytest.approx(2 * 20)
    for _ in range(20):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
        assert s.track.last >= agent.frame + 1  # the window read before the step (frame .. frame + K - 1) was real
    assert s.mode == "live" and s.snapshot()["lookahead"] == 2 and s.snapshot()["lookahead_max"] == 4
    s.set_lookahead(99)  # clamped to the policy's window
    assert s.K == 4
    for _ in range(10):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert s.track.last >= agent.frame + 3
    s.set_lookahead(None)
    assert s.K == 4


def test_recenter_puts_the_robot_on_the_stand_at_the_origin(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    agent.data.qpos[:2] = [1.5, -0.7]  # wandered off
    stage.recenter()
    assert stage.session.mode == "stand"
    assert np.allclose(agent.robot.root_pos(agent.data)[:2], 0, atol=1e-6)
    assert np.allclose(agent.ref.root_pos[agent.ref.last], stage.session.stand_pose.root_pos)
    assert stage.episodes[-1]["reason"] == "recenter"


def test_session_aligns_the_heading_and_follows_a_rezero(session_stage):
    stage, bridge, agent = session_stage
    stage.session._robot_pose = lambda: (0.0, np.zeros(2))  # the toy hopper turns as it tips: pin its heading
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3], yaw=1.0, xy=(2.0, 1.0))
        stage.step()
    q = agent.ref.root_quat[agent.ref.last]
    robot_yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    assert abs(robot_yaw) < 0.05  # the person's heading at entry is the robot's (0)
    assert np.allclose(agent.ref.root_pos[agent.ref.last][:2], 0, atol=0.05)  # and so is the position
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3], yaw=2.0, epoch=1, xy=(2.0, 1.0))
        stage.step()
    q = agent.ref.root_quat[agent.ref.last]
    assert abs(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))) < 0.1
    assert any("re-zeroed" in m for m in stage.messages)


def test_session_reports_a_lost_person_and_keeps_tracking(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    for _ in range(10):
        bridge.push([0.3, 0.4, 0.3], valid=False)
        stage.step()
    snap = stage.session.snapshot()
    assert snap["mode"] == "live" and snap["lost"] and any("lost" in m for m in stage.messages)


def test_session_lost_too_long_goes_to_the_stand_and_reenters(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    for _ in range(80):  # invalid (lost, or out of the zone) for longer than lost_stand_s (1 s)
        bridge.push([0.3, 0.4, 0.3], valid=False)
        stage.step()
    assert stage.session.mode == "stand" and any("back to the stand" in m for m in stage.messages)
    for _ in range(100):  # the blend to the stand (1 s) ends, then the valid stream is entered again
        bridge.push([0.2, 0.3, 0.2])
        stage.step()
    assert stage.session.mode == "live"


def test_session_falls_pause_then_reset_to_the_stand(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    stage.session.cfg.fall_height = 0.2
    agent.data.qpos[2] = 0.05  # knocked over
    stage.session.after_step()
    assert stage.session.mode == "fallen" and stage.session.falls == 1
    steps = agent.steps
    for _ in range(int(stage.session.cfg.fall_pause_s / 0.02) - 2):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert agent.steps == steps  # the robot lies still for the pause
    for _ in range(5):
        stage.step()
    assert stage.session.mode in ("stand", "entering", "live") and agent.robot.root_pos(agent.data)[2] > 0.4
    stage.session.cfg.fall_height = -1.0
    assert stage.episodes and stage.episodes[-1]["reason"] == "fell"


def round_stage(workspace, **cfg):
    bridge = FakeBridge(["hip_l", "knee_l", "hip_r"])
    stage = ShowStage(ShowStageCfg(show=ShowCfg(smoothing=0.0, entry_blend_s=0.1, **cfg)), bridge=bridge)
    stage.start(workspace / "show_policy")
    stage.session.now = lambda: stage.time
    return stage, bridge, stage.agent


def run(stage, bridge, steps, **frame):
    for _ in range(steps):
        bridge.push([0.3, 0.4, 0.3], **frame)
        stage.step()


def test_auto_trigger_has_no_rounds(session_stage):
    stage, bridge, agent = session_stage
    s = stage.session
    assert s.round == "running" and bridge.rounds == ["running"]
    assert not stage.round_start() and not stage.round_stop()
    run(stage, bridge, 40)
    assert s.mode == "live" and s.round_snapshot()["remaining"] is None and s.round_elapsed == 0.0


def test_button_rounds_start_at_the_origin_and_end_on_time_or_stop(show_workspace):
    stage, bridge, agent = round_stage(show_workspace, trigger="button", round_s=1.5)
    s = stage.session
    assert s.round == "idle" and bridge.rounds == ["idle"]
    run(stage, bridge, 40)
    assert s.mode == "stand"  # between rounds the person is seen but not followed
    agent.data.qpos[:2] = [1.0, -0.5]
    assert stage.round_start() and not stage.round_start()
    assert s.round == "running" and s.round_source == "button" and bridge.rounds[-1] == "running"
    assert np.allclose(agent.robot.root_pos(agent.data)[:2], 0, atol=1e-6)
    run(stage, bridge, 40)
    snap = s.round_snapshot()
    assert s.mode == "live" and snap["count"] == 1 and 0 < snap["remaining"] < 1.5
    run(stage, bridge, 40)  # past round_s
    assert s.round == "idle" and s.last_stop == "time" and s.mode == "stand" and bridge.rounds[-1] == "idle"
    run(stage, bridge, 40)
    assert s.mode == "stand"
    assert stage.round_start() and stage.round_stop() and not stage.round_stop()
    assert s.last_stop == "button" and s.rounds == 2 and s.snapshot()["round"]["state"] == "idle"


def test_zone_trigger_starts_a_new_person_once(show_workspace):
    stage, bridge, agent = round_stage(show_workspace, trigger="zone", round_s=0.0, start_confirm_s=0.2)
    s = stage.session
    assert not s.zone_trigger  # no zone yet: the button only
    bridge.zone = {"calibrated": False, "error": "the standing zone needs PEAR"}
    run(stage, bridge, 20)
    assert not s.zone_trigger and s.round == "idle"
    bridge.zone = {"calibrated": True, "present": False, "actor_id": -1}
    run(stage, bridge, 20)
    assert s.zone_trigger and s.round == "idle" and s.round_snapshot()["starting"] is None
    bridge.zone = {"calibrated": True, "present": True, "actor_id": 3}
    run(stage, bridge, 5)
    assert s.round == "idle" and 0 < s.round_snapshot()["starting"] < 1  # confirming
    run(stage, bridge, 10)
    assert s.round == "running" and s.round_source == "zone" and s.round_snapshot()["remaining"] is None
    assert stage.round_stop() and s.round == "idle"
    run(stage, bridge, 50)
    assert s.round == "idle"  # the same person standing on does not start another round
    bridge.zone = {"calibrated": True, "present": True, "actor_id": 4}
    run(stage, bridge, 15)
    assert s.round == "running" and s.rounds == 2


def test_a_fall_in_a_round_respawns_at_the_origin_and_the_clock_goes_on(show_workspace):
    stage, bridge, agent = round_stage(show_workspace, trigger="button", round_s=100.0)
    s = stage.session
    assert stage.round_start()
    run(stage, bridge, 30)
    started = s._round_started
    s.cfg.fall_height = 0.2
    agent.data.qpos[:2] = [1.0, 0.5]
    agent.data.qpos[2] = 0.05  # knocked over, away from the origin
    s.after_step()
    assert s.mode == "fallen"
    run(stage, bridge, int(s.cfg.fall_pause_s / 0.02) + 3)
    s.cfg.fall_height = -1.0
    assert s.respawns == 1 and s.round == "running" and s._round_started == started and s.round_elapsed > s.cfg.fall_pause_s
    assert np.allclose(agent.robot.root_pos(agent.data)[:2], 0, atol=0.05) and agent.robot.root_pos(agent.data)[2] > 0.4


def test_web_round_commands(show_workspace, session_stage):
    from policy_arena.show.web import ShowController

    stage, bridge, agent = session_stage
    with pytest.raises(ValueError, match="trigger auto"):
        ShowController(stage, bridge).dispatch({"command": "round_start"})
    stage, bridge, agent = round_stage(show_workspace, trigger="button")
    controller = ShowController(stage, bridge)
    assert controller.dispatch({"command": "round_start"}) == {"ok": True, "message": "running", "changed": True}
    assert controller.camera_request
    assert controller.dispatch({"command": "round_start"})["changed"] is False
    assert controller.dispatch({"command": "round_stop"}) == {"ok": True, "message": "idle", "changed": True}


def test_session_goes_back_to_the_stand_when_the_bridge_stops(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    bridge.state = "exited"
    stage.step()
    assert stage.session.mode == "waiting"
    bridge.state, bridge.generation = "running", 2
    for _ in range(100):  # the blend back to the stand (1 s) ends, then the new stream is entered
        bridge.push([0.2, 0.3, 0.2])
        stage.step()
    assert stage.session.mode == "live"


def test_session_smoothing_needs_its_future_and_calms_jitter(session_stage):
    stage, bridge, agent = session_stage
    s = stage.session
    s.cfg.smoothing = 2.0
    r = smoothing_radius(2.0)
    assert r == 6 and s.reserve == r + 1 and np.isclose(gaussian_kernel(2.0).sum(), 1)
    rng = np.random.default_rng(0)
    for _ in range(80):
        bridge.push([0.3 + rng.normal(0, 0.05), 0.4, 0.3])
        stage.step()
    assert s.mode == "live" and s.lag >= r + 1
    q = np.array([agent.ref.joint_pos[f][0] for f in range(agent.ref.last - 20, agent.ref.last + 1)])
    assert q.std() < 0.03  # the raw stream's spread is 0.05


def _noisy_run(show_workspace, mode: str, sigma: float, steps: int = 80):
    bridge = FakeBridge(["hip_l", "knee_l", "hip_r"])
    stage = ShowStage(ShowStageCfg(show=ShowCfg(smoothing=sigma, latency_mode=mode, entry_blend_s=0.1)), bridge=bridge)
    agent = stage.start(show_workspace / "show_policy")
    stage.session.now = lambda: stage.time
    rng = np.random.default_rng(0)
    for _ in range(steps):
        bridge.push([0.3 + rng.normal(0, 0.05), 0.4, 0.3])
        stage.step()
    return stage.session, agent


def test_preview_latency_mode_drops_the_smoothing_delay_and_tracks_the_same_frames(show_workspace):
    legacy, a_l = _noisy_run(show_workspace, "legacy", 1.0)
    preview, a_p = _noisy_run(show_workspace, "preview", 1.0)
    r = smoothing_radius(1.0)
    assert legacy.mode == preview.mode == "live" and legacy.K == preview.K == 4 and r + 1 <= preview.K
    assert legacy.reserve == r + 1 and preview.reserve == 0
    assert legacy.lag == r + 1 and preview.lag == 0
    assert legacy.delay_ms == pytest.approx((4 + r + 1) * 20) and preview.delay_ms == pytest.approx(4 * 20)
    assert legacy.rewrites == 0 and preview.rewrites > 50
    # the frames the robot tracked: preview's re-smoothed ones are legacy's, r + 1 steps earlier
    end = a_p.frame
    L = np.array([a_l.ref.joint_pos[i][0] for i in range(end - 20, end)])
    P = np.array([a_p.ref.joint_pos[i - (r + 1)][0] for i in range(end - 20, end)])
    assert np.allclose(L, P, atol=1e-9)
    assert np.std(L) < 0.03  # smoothed (the raw stream's spread is 0.05)
    # the preview's newest frames are provisional: smoothed with the newest frame standing in for the future
    assert len(preview._pending) == r + 1


def test_preview_latency_mode_with_a_short_lookahead_and_runtime_switching(show_workspace):
    s, agent = _noisy_run(show_workspace, "preview", 2.0)  # r + 1 = 7 > K = 4: 3 frames held back
    r = smoothing_radius(2.0)
    assert s.mode == "live" and s.reserve == s.lag == r + 1 - s.K and s.rewrites > 50 and not agent.done
    assert s.delay_ms == pytest.approx((r + 1) * 20)  # legacy: (K + r + 1) * 20
    tracked = np.array([agent.ref.joint_pos[i][0] for i in range(agent.frame - 20, agent.frame)])
    assert np.std(tracked) < 0.03  # final before tracked
    stage, bridge = s.stage, s.bridge
    s.set_latency_mode("legacy")
    assert not s._pending and s.reserve == smoothing_radius(2.0) + 1
    for _ in range(40):  # holds until the reserve has refilled
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert s.lag == s.reserve and s.underruns > 0 and s.mode == "live"
    s.set_latency_mode("preview")
    for _ in range(10):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert s.lag == r + 1 - s.K and s.snapshot()["latency_mode"] == "preview" and s.snapshot()["smoothing_frames"] == r + 1 - s.K
    for _ in range(10):  # a stall: held frames, re-smoothed as they come
        stage.step()
    assert s.mode == "live" and not agent.done
    with pytest.raises(ValueError):
        s.set_latency_mode("fast")


def test_ghost_follows_the_robot_without_root_translation(session_stage):
    stage, bridge, agent = session_stage
    for _ in range(30):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    agent.data.qpos[0] += 0.5  # the robot drifted (held there: the ghost eases towards it)
    for _ in range(100):
        stage.session._follow_ghost()
    gap = agent.robot.root_pos(agent.data)[:2] - (agent.ref.root_pos[agent.ref_index][:2] + agent.ghost_shift)
    assert np.linalg.norm(gap) < 0.05
    from policy_arena.core.display import Display

    d = Display(stage)
    d.sync()  # draws with the shift


# ---------------------------------------------------------------------- web


def test_switching_the_policy_keeps_the_settings_and_reenters_the_stream(session_stage, show_workspace, tmp_path):
    from policy_arena.show.web import ShowController

    stage, bridge, agent = session_stage
    other = show_workspace / "robot" / "policies" / "hold2"  # found as ROOT/*/policies/*
    other.mkdir(parents=True)
    spec = yaml.safe_load((show_workspace / "show_policy" / "policy.yaml").read_text())
    (other / "hold.py").write_text((show_workspace / "show_policy" / "hold.py").read_text())
    (other / "policy.yaml").write_text(yaml.safe_dump({**spec, "name": "hold2", "robot": "../../robot.yaml"}))
    controller = ShowController(stage, bridge)
    controller.policies = controller.find_policies((show_workspace,))
    assert [p["name"] for p in controller.policies] == ["hold", "hold2"]  # the running one is listed too
    assert controller.current_policy() == str((show_workspace / "show_policy").resolve())
    stage.session.cfg.extra_buffer = 2
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert stage.session.mode == "live"
    with pytest.raises(ValueError, match="listed policies"):
        controller.dispatch({"command": "policy", "path": str(tmp_path)})
    result = controller.dispatch({"command": "policy", "path": str(other.resolve())})
    assert result == {"ok": True, "message": "hold2"} and not controller.busy
    assert [a.name for a in stage.actors] == ["hold2"] and stage.agent is not agent
    assert controller.current_policy() == str(other.resolve()) and stage.session.agent is stage.agent
    assert stage.session.mode == "stand" and stage.session.cfg.extra_buffer == 2
    assert any(e["agent"] == "hold" for e in stage.episodes)  # the old run is recorded
    stage.session.now = lambda: stage.time
    for _ in range(40):
        bridge.push([0.3, 0.4, 0.3])
        stage.step()
    assert stage.session.mode == "live" and not stage.agent.done


def test_show_web_page_api_and_camera_socket(show_workspace):
    from aiohttp import ClientSession

    from policy_arena.show.link import BridgeOptions, BridgeProcess
    from policy_arena.show.web import ShowWeb

    stage = ShowStage(ShowStageCfg(show=ShowCfg(smoothing=1.0)))
    bridge = BridgeProcess(sys.executable, BridgeOptions(source="replay:" + str(show_workspace / "x2u_clip.npz"), camera_fps=20),
                           on_log=lambda m, k: stage.log(m, k))
    stage.bridge = bridge
    stage.start(show_workspace / "show_policy")
    bridge.start()
    ui = ShowWeb(stage, bridge, host="127.0.0.1", port=0, file_dialog="web")
    thread = threading.Thread(target=ui.run, daemon=True)
    thread.start()

    async def check():
        base = f"http://127.0.0.1:{ui.port}"
        async with ClientSession() as client:
            async with client.get(base + "/") as response:
                page = await response.text()
                assert response.status == 200 and "show.js" in page and "kit.js" in page
            for asset in ("kit.js", "base.css", "show.js", "show.css"):
                async with client.get(base + "/static/" + asset) as response:
                    assert response.status == 200, asset
            deadline = time.monotonic() + 10
            while True:
                async with client.get(base + "/api/state") as response:
                    state = await response.json()
                if state["session"]["mode"] == "live" or time.monotonic() > deadline:
                    break
                await asyncio.sleep(0.2)
            assert state["schema_version"] == 1 and state["session"]["mode"] == "live", state["session"]
            assert state["bridge"]["state"] == "running" and state["agent"]["name"] == "hold"
            assert state["policy"] == str((show_workspace / "show_policy").resolve()) and state["policies"][0]["name"] == "hold"
            for payload, ok in (({"command": "settings", "extra_buffer": 3, "smoothing": 2}, True),
                                ({"command": "settings", "latency_mode": "preview"}, True),
                                ({"command": "settings", "latency_mode": "fast"}, False),
                                ({"command": "settings", "extra_buffer": 99}, False),
                                ({"command": "settings", "smoothing": 1.5}, False),
                                ({"command": "slower"}, False), ({"command": "next"}, False),
                                ({"command": "bridge", "source": "video:/nope.mp4"}, False),
                                ({"command": "bridge", "perception": "openpose"}, False),
                                ({"command": "import", "kind": "video", "reference": "/nope.mp4"}, False),
                                ({"command": "rezero"}, True), ({"command": "cameras"}, True), ({"command": "ghost"}, True)):
                async with client.post(base + "/api/command", json=payload) as response:
                    assert (response.status == 200) == ok, payload
            async with client.get(base + "/api/state") as response:
                state = await response.json()
            assert state["playback"]["extra_buffer"] == 3 and state["playback"]["smoothing"] == 2 and not state["playback"]["ghost"]
            assert state["playback"]["latency_mode"] == "preview" and state["session"]["latency_mode"] == "preview"
            async with client.ws_connect(base + "/api/camera") as socket:
                message = await socket.receive(timeout=5)
                stamp, meta, jpeg = wire.unpack_camera(message.data)
                assert meta["perception"] == "replay" and jpeg[:2] == b"\xff\xd8"
            async with client.get(base + "/api/report") as response:
                assert "live-show-report.json" in response.headers["Content-Disposition"]
                json.loads(await response.text())

    try:
        asyncio.run(check())
    finally:
        ui.stopped = True
        thread.join(timeout=5)
        ui.close()
    assert bridge.state == "stopped"


def test_cli_show_builds_the_stage_and_the_bridge(show_workspace, monkeypatch):
    from policy_arena.cli import main
    from policy_arena.show import link, web

    loaded = {}

    class CaptureUI:
        def __init__(self, stage, bridge, **options):
            loaded.update(stage=stage, bridge=bridge, options=options)

        def run(self):
            loaded["started"] = True

    class CaptureBridge:
        def __init__(self, python, options, on_log=None):
            loaded.update(python=python, bridge_options=options)
            self.state, self.hello, self.generation, self.stats = "stopped", None, 0, {}
            self.options = options

        def start(self):
            loaded["bridge_started"] = True

        def stop(self):
            loaded["bridge_stopped"] = True

        def drain_frames(self):
            return []

    monkeypatch.setattr(web, "ShowWeb", CaptureUI)
    monkeypatch.setattr(link, "BridgeProcess", CaptureBridge)
    monkeypatch.setattr(sys, "argv", ["arena", "show", "--policy", str(show_workspace / "show_policy"), "--source", "webcam:1",
                                      "--perception", "pear", "--smoothing", "3", "--latency-mode", "preview"])
    main()
    assert loaded["started"] and loaded["bridge_started"] and loaded["bridge_stopped"]
    o = loaded["bridge_options"]
    assert (o.source, o.perception, o.root_translation) == ("webcam:1", "pear", False)
    assert loaded["stage"].session.cfg.smoothing == 3.0 and loaded["stage"].session.mode == "waiting"
    assert loaded["stage"].session.deferred
    assert loaded["options"]["host"] == "127.0.0.1"


def test_cli_show_help(monkeypatch, capsys):
    from policy_arena.cli import main

    monkeypatch.setattr(sys, "argv", ["arena", "show", "--help"])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    out = capsys.readouterr().out
    for option in ("--source", "--perception", "--root-translation", "--extra-buffer", "--smoothing", "--latency-mode", "--x2u-python"):
        assert option in out


def test_root_marks_draw_the_reference_root_on_the_floor(session_stage):
    """With root translation the retargeted root's floor projection (disc, fading trail) is drawn;
    without it nothing is. Display only: the reference is unchanged."""
    import viser

    from policy_arena.show.marks import LIFT, RootMarks

    stage, bridge, agent = session_stage
    server = viser.ViserServer(host="127.0.0.1", port=0, verbose=False)
    try:
        marks = RootMarks(server)
        for _ in range(30):
            bridge.push([0.3, 0.4, 0.3])
            stage.step()
            marks.update(stage, rebuilt=False)
        assert stage.session.mode == "live" and not marks._handles["disc"].visible and not marks.trail
        bridge.options.root_translation = True
        for k in range(40):
            bridge.push([0.3, 0.4, 0.3], xy=(0.02 * k, 0.0))
            stage.step()
            marks.update(stage, rebuilt=False)
        root = agent.ref.root_pos[agent.ref_index]
        h = marks._handles
        assert h["disc"].visible and np.allclose(h["disc"].position, [root[0], root[1], LIFT], atol=1e-6)
        assert set(h) == {"disc", "trail"}  # no line up to the root
        assert root[2] > 0.3  # the reference keeps its height: only the mark is on the floor
        trail = h["trail"].points
        assert len(trail) >= 10 and np.allclose(trail[:, 2], LIFT) and trail[-1, 0] > trail[0, 0]  # walking +x
        stage.recenter()
        marks.update(stage, rebuilt=False)
        assert not marks.trail and not h["disc"].visible  # back on the stand: cleared
    finally:
        server.stop()
