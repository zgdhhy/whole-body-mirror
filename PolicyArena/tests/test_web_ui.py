"""Drive the web UI without a browser: runtime import, clip switching, layout, scene rebuilds."""

import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAFAN = Path("/home/user/桌面/SuperMimic/data/npz/lafan1")
G1 = ROOT / "assets" / ("unitree-g1" if (ROOT / "assets" / "unitree-g1").exists() else "g1_mjlab")
POLICIES = [next((G1 / "policies").glob(f"**/{name}.onnx"), G1 / "policies" / f"{name}.onnx")
            for name in ("lafan1_8h_80k", "lafan1_8h_20k")]


class _Ev:  # a GUI event without a client (no notification)
    client = None


def _import(ui, kind, path):
    result = ui.controller.dispatch({"command": "import", "kind": kind, "reference": str(path)})
    ui.refresh_state()
    return result["message"]


@pytest.mark.skipif(not (LAFAN.exists() and all(p.exists() for p in POLICIES)), reason="local data / exported policies missing")
def test_web_ui_runtime_import():
    from policy_arena.arena import Arena
    from policy_arena.ui.web import WebUI

    ar = Arena()
    ui = WebUI(ar, host="127.0.0.1", port=8097)
    th = threading.Thread(target=ui.run, daemon=True)
    th.start()
    try:
        assert "clips" in _import(ui, "motions", LAFAN)
        for p in POLICIES:
            _import(ui, "policy", p)
        time.sleep(1.5)
        assert len(ar.agents) == 2 and all(a.error is None for a in ar.agents)
        assert ui.view.display is not None and len(ui.view.display.maps) == 2  # scene rebuilt after the imports
        assert ar.time > 0.5  # playing
        ui.controller.dispatch({"command": "select", "clip": "dance1_subject1"})
        assert ar.clip_name == "dance1_subject1"
        ui.command("layout")  # what the deck's layout chip / the L key does
        time.sleep(0.6)
        assert ar.cfg.layout == "overlay"
        assert "lafan1_8h_80k" in ui.state()["agents"][0]["name"]
        assert len(ui.state()["agents"]) == 2 and ui.state()["sources"]
        assert len({a.color for a in ar.agents}) == 2
        ghost_rgba = {tuple(ui.view.display.model.geom_rgba[ui.view.display.geoms[i]["g"][0]].round(3)) for i in range(2)}
        assert len(ghost_rgba) == 2  # each policy's ghost has its own colour
        ar.remove_agent(1)
        time.sleep(0.6)
        assert len(ui.view.display.maps) == 1
        ui.controller.dispatch({"command": "import", "kind": "policy", "reference": str(POLICIES[1]), "robot": ":heavy"})
        assert ar.agents[-1].robot.name == "unitree_g1_mjlab:heavy" and ar.agents[-1].error is None
        ui.controller.dispatch({"command": "import", "kind": "motions", "reference": str(G1 / "motions" / "test")})
        assert ar.source.path == G1 / "motions" / "test"

    finally:
        ui.stopped = True
        th.join(timeout=5)
        ui.close()


def test_web_ui_language_switch():
    from policy_arena.arena import Arena
    from policy_arena.ui.web import WebUI

    def state(ui):
        ui.refresh_state()
        return ui.state()

    ar = Arena()
    ui = WebUI(ar, host="127.0.0.1", port=8098, lang="zh", file_dialog="web")
    try:
        st = state(ui)
        assert st["config"]["lang"] == "zh" and not st["sources"] and not st["agents"]
        assert st["playback"]["layout"] == "side" and st["playback"]["on_end"] == "loop"
        assert st["playback"]["paused"] is False
        ui.command("layout")
        ui.command("onend")
        ui.command("play")
        ui.command("faster")
        ui.command("ghost")
        st = state(ui)
        assert ar.cfg.layout == "overlay" and ar.cfg.on_end == "next" and st["playback"]["layout"] == "overlay"
        assert st["playback"]["paused"] is True and st["playback"]["speed"] == 2 and st["playback"]["ghost"] is False
        for _ in range(10):
            ui.command("faster")
        assert ui.controller.speed == 8.0
        ui.controller.lang = "en"
        st = state(ui)
        assert st["config"]["lang"] == "en" and st["playback"]["layout"] == "overlay"
        assert st["playback"]["speed"] == 8.0  # locale changes preserve numeric state
    finally:
        ui.close()


def test_web_clip_search_feedback(tmp_path):
    """Search reports no matches without silently changing the active clip."""
    import numpy as np

    from policy_arena.arena import Arena
    from policy_arena.ui.web import WebUI

    for name in ("walk", "dance"):
        np.savez(tmp_path / f"{name}.npz", fps=30, root_pos=np.zeros((3, 3)),
                 root_quat=np.tile([1, 0, 0, 0], (3, 1)), joint_pos=np.zeros((3, 1)))
    ar = Arena()
    ui = WebUI(ar, host="127.0.0.1", port=8095, lang="en", file_dialog="web")
    try:
        _import(ui, "motions", tmp_path)
        current = ar.clip_name
        names = ui.state()["sources"][0]["clips"]
        assert names == ["dance", "walk"]
        assert [name for name in names if "WALK".lower() in name.lower()] == ["walk"]
        assert not [name for name in names if "not-a-clip" in name.lower()]
        assert ui.state()["clip"]["name"] == current and ar.clip_name == current
        ui.controller.lang = "zh"
        ui.refresh_state()
        assert ui.state()["sources"][0]["clips"] == names
    finally:
        ui.close()


def test_web_file_browser(tmp_path):
    from policy_arena.arena import Arena
    from policy_arena.core.ui.filepicker import WebBrowser
    from policy_arena.ui.i18n import tr
    from policy_arena.ui.web import WebUI

    (tmp_path / "pol").mkdir()
    (tmp_path / "pol" / "policy.yaml").write_text("x: 1")
    (tmp_path / "notes.txt").write_text("")
    ui = WebUI(Arena(), host="127.0.0.1", port=8096, file_dialog="web")
    picked = []
    try:
        b = WebBrowser(ui.server.gui, "t", tmp_path, folder=False, patterns=["*.yaml"], on_pick=picked.append,
                       t=lambda value: tr(value, "zh"))
        assert [e.label for e in b.entries] == ["📁 pol"]  # .txt filtered out
        b.go(tmp_path / "pol")
        assert [e.label for e in b.entries] == ["📄 policy.yaml"]
        b._pick(tmp_path / "pol" / "policy.yaml")
        assert picked == [tmp_path / "pol" / "policy.yaml"]
    finally:
        ui.close()


def test_import_browsers_remember_directories_per_kind(tmp_path):
    """Adding motions moves only the motions browser; the policy browser keeps its own start."""
    import numpy as np

    from policy_arena.arena import Arena
    from policy_arena.ui.controller import ArenaController

    motions = tmp_path / "motions"
    motions.mkdir()
    np.savez(motions / "walk.npz", fps=30, root_pos=np.zeros((3, 3)),
             root_quat=np.tile([1, 0, 0, 0], (3, 1)), joint_pos=np.zeros((3, 1)))
    controller = ArenaController(Arena(), file_dialog="web")
    policy_start = controller.files(None, "policy")["path"]
    controller.dispatch({"command": "import", "kind": "motions", "reference": str(motions)})
    assert controller.files(None, "motions")["path"] == str(tmp_path)
    assert controller.files(None, "policy")["path"] == policy_start


@pytest.mark.skipif(not all(p.exists() for p in POLICIES), reason="exported policies missing")
def test_reset_view_frames_the_agents():
    """The reset-view command yields a camera in front of the agents, looking at their centre."""
    import numpy as np

    from policy_arena.arena import Arena
    from policy_arena.ui.web import WebUI

    ar = Arena()
    ui = WebUI(ar, host="127.0.0.1", port=8094)
    th = threading.Thread(target=ui.run, daemon=True)
    th.start()
    try:
        _import(ui, "motions", G1 / "motions" / "test")
        for p in POLICIES:
            _import(ui, "policy", p)
        time.sleep(1.)
        with ar.lock:
            position, look_at = ui.view.best_view()
            roots = np.array([ui.view.display.data.xpos[b][:2] for b in ui.view.display.root_body]) - ui.view.follow_offset[:2]
            quats = np.array([ui.view.display.data.xquat[b] for b in ui.view.display.root_body])
        assert np.allclose(look_at[:2], roots.mean(0)) and look_at[2] == pytest.approx(.5)
        yaw = np.arctan2(2 * (quats[:, 0] * quats[:, 3] + quats[:, 1] * quats[:, 2]), 1 - 2 * (quats[:, 2] ** 2 + quats[:, 3] ** 2))
        heading = np.arctan2(np.sin(yaw).mean(), np.cos(yaw).mean())
        toward = np.arctan2(*(position - look_at)[1::-1])
        assert abs(np.angle(np.exp(1j * (toward - heading)))) < 1e-6  # straight in front of the robots
        assert 3.2 <= np.linalg.norm(position - look_at) < 10 and position[2] > look_at[2]
        ui.command("camera")
        time.sleep(.3)
        assert ui.controller.camera_request is False  # consumed by the loop
    finally:
        ui.stopped = True
        th.join(timeout=5)
        ui.close()
