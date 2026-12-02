"""The wall game: silhouettes, dilation, the hole library and the scoring (no bridge, no page)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra" / "policies" / "x2_gencoord_13k"
pytestmark = pytest.mark.skipif(not X2.is_dir(), reason="needs the X2 Ultra package")


@pytest.fixture(scope="module")
def robot_sil():
    from policy_arena.agent import Agent
    from policy_arena.play.silhouette import Silhouette

    agent = Agent.from_policy(X2)
    return agent, Silhouette(agent.robot)


def stand_qpos(agent) -> np.ndarray:
    import mujoco

    d = mujoco.MjData(agent.robot.model)
    q = d.qpos.copy()
    q[2] = 0.68
    return q


def test_silhouette_canonical_and_dilate(robot_sil):
    from policy_arena.play import silhouette as sil

    agent, s = robot_sil
    q = stand_qpos(agent)
    base = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    moved = q.copy()
    moved[:2] = [3.0, -2.0]
    moved[3:7] = [np.cos(0.6), 0, 0, np.sin(0.6)]  # turned 1.2 rad
    again = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, moved)), (0, 0), 0.0)[0])
    assert base.sum() > 2000 and (base ^ again).sum() <= 0.01 * base.sum()
    grown = sil.dilate(base, 5)
    assert (grown & base).sum() == base.sum() and grown.sum() > base.sum()


def test_hole_store_roundtrip(tmp_path, robot_sil):
    from policy_arena.play import silhouette as sil
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = sil.canonical_qpos(agent.robot, stand_qpos(agent))
    figure = sil.rasterize(s.polygons(s.pose(q), (0, 0), 0.0)[0])
    store = HoleStore(tmp_path)
    hid = store.save("easy", q, figure, 5.0, agent.robot.name, name="a")
    assert store.ids("easy") == [hid] and store.ids("hard") == []
    hole = store.load(hid)
    assert (hole.mask == sil.dilate(figure, 5.0)).all() and store.image(hid)[:4] == b"\x89PNG"
    hid = store.set_level(hid, "hard")
    assert store.ids("hard") == [hid]
    store.delete(hid)
    assert store.items == []
    with pytest.raises(ValueError):
        store.load("easy/../x")


class FakeStage:
    """Enough of PlayStage for Game: the robot held still in one pose."""

    def __init__(self, agent, silhouette, holes, qpos):
        import mujoco

        self.agent, self.silhouette, self.holes = agent, silhouette, holes
        agent.data.qpos[:] = qpos
        mujoco.mj_kinematics(agent.robot.model, agent.data)
        self.time = 0.0
        self.following = True
        self.calls: list[str] = []

    def log(self, *args):
        pass

    def begin_round(self, source):
        self.calls.append("begin")

    def end_round(self, reason, keep_held=False):
        self.calls.append("end")

    def reset_robot(self, reason):
        self.calls.append("reset")

    def knock_back(self, push, reason):
        self.calls.append("knock")
        self.push = push

    def hold(self, reason):
        self.calls.append("hold")

    def push_back(self, direction, impulse):
        self.calls.append("push")
        self.pushed = (direction, impulse)


def play_one(agent, s, store, hole_id, qpos) -> dict:
    from policy_arena.play.game import Game

    st = FakeStage(agent, s, store, qpos)
    game = Game(st)
    game.start(store, hole=hole_id, speed="fast")
    assert st.calls == ["begin"]  # the robot starts following
    st.following = False  # not following yet: no wall comes
    for _ in range(50):
        st.time += 0.02
        game.tick(0.02)
    assert game.wall is None and game.phase == "ready"
    st.following = True
    for _ in range(2000):
        st.time += 0.02
        game.tick(0.02)
        if game.state == "done":
            break
    assert game.state == "done"
    assert st.calls[0] == "begin" and st.calls.count("reset") == 1 and st.calls[-1] == "end"  # reset after the wall
    assert st.calls.index("end") < st.calls.index("reset")  # the last wall: the round over before the reset
    assert ("hold" in st.calls) != ("push" in st.calls)  # held after the contact: still (clean) or pushed (a graze)
    return game.results[0]


def test_scoring(tmp_path, robot_sil):
    from policy_arena.play import silhouette as sil
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    store = HoleStore(tmp_path)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    hid = store.save("normal", q, figure, 4.0, agent.robot.name, name="stand")
    same = play_one(agent, s, store, hid, q)
    assert same["score"] >= 99.5 and same["grade"] == "perfect"
    arms = q.copy()  # both shoulders rolled out: the arms leave the hole
    names = agent.robot.joint_names
    adr = agent.robot.model.jnt_qposadr
    for name, value in (("left_shoulder_roll_joint", 1.4), ("right_shoulder_roll_joint", -1.4)):
        j = agent.robot.model.joint("robot/" + name).id
        arms[adr[j]] = value
    assert "left_shoulder_roll_joint" in names
    other = play_one(agent, s, store, hid, arms)
    assert other["score"] < 90 and other["hit_cm2"] > 100
    # where the arms hit: both arms, nothing else; never in place (ready_s None) but an approach curve
    assert set(other["parts"]) == {"left_arm", "right_arm"} and other["ready_s"] is None and other["curve"]
    assert same["ready_s"] is not None and same["ready_s"] > 2.0 and not same["parts"]  # in place all along


def test_ranked_set_and_board(tmp_path, robot_sil):
    from policy_arena.play import silhouette as sil
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    store = HoleStore(tmp_path)
    a = store.save("easy", q, figure, 5.0, agent.robot.name, name="a")
    b = store.save("hard", q, figure, 5.0, agent.robot.name, name="b")
    assert store.ranked() == {"holes": [], "speed": "normal", "sig": store.signature([], "normal"),
                              "legacy": store.legacy_signature([], "normal")}
    ranked = store.set_ranked([b, a], "fast")
    sig = ranked["sig"]
    assert ranked["holes"] == [b, a] and ranked["speed"] == "fast"
    with pytest.raises(ValueError):
        store.set_ranked(["easy/nope"], "fast")
    with pytest.raises(ValueError):
        store.check_player("  ")
    first = store.add_entry("小明", 80.0, [80, 80], sig)
    assert first["rank"] == 1 and first["of"] == 1 and first["record"]
    second = store.add_entry("小红", 90.0, [90, 90], sig)
    assert second["rank"] == 1 and second["of"] == 2
    again = store.add_entry("小明", 70.0, [70, 70], sig)  # worse than his best: no record, behind 小红
    assert again["rank"] == 2 and again["of"] == 2 and not again["record"] and again["best_before"] == 80.0
    assert [(e["name"], e["total"]) for e in store.board(sig)] == [("小红", 90.0), ("小明", 80.0)]  # each player's best
    moved = store.set_level(a, "normal")  # the same pose: still ranked, its board moved along to the new signature
    ranked = store.ranked()
    assert ranked["holes"] == [b, moved] and ranked["sig"] != sig
    assert [(e["name"], e["total"]) for e in store.board(ranked["sig"])] == [("小红", 90.0), ("小明", 80.0)]
    store.delete(b)  # gone from the set: a new board
    assert store.ranked()["holes"] == [moved] and not store.board(store.ranked()["sig"])
    store.add_entry("小刚", 60.0, [60], store.ranked()["sig"])
    # a ranked hole deleted behind the set's back (still in ranked.json): moving another keeps the board shown
    (tmp_path / "ranked.json").write_text(json.dumps({"holes": [b, moved], "speed": "fast"}), encoding="utf-8")
    shown = store.ranked()["sig"]
    assert [e["name"] for e in store.board(shown)] == ["小刚"]
    store.set_level(moved, "hard")
    assert [e["name"] for e in store.board(store.ranked()["sig"])] == ["小刚"]


def test_ranked_round_report(tmp_path, robot_sil):
    from policy_arena.play import silhouette as sil
    from policy_arena.play.game import Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    store = HoleStore(tmp_path)
    ids = [store.save("normal", q, figure, 4.0, agent.robot.name, name=n) for n in ("x", "y")]
    sig = store.set_ranked(ids, "fast")["sig"]
    st = FakeStage(agent, s, store, q)
    game = Game(st)
    with pytest.raises(ValueError):
        game.start(store, kind="ranked", player="")
    game.start(store, kind="ranked", player="玩家一", speed="slow", count=9)  # the set's walls and speed win
    assert game.queue == ids and game.speed_name == "fast"
    for _ in range(4000):
        st.time += 0.02
        game.tick(0.02)
        if game.state == "done":
            break
    report = game.report
    assert report["kind"] == "ranked" and report["complete"] and report["walls"] == 2 and report["total"] >= 99.5
    assert report["counts"]["perfect"] == 2 and report["clean"] >= 0 and set(report["parts"]) == set(sil.PARTS)
    assert report["ranked"]["rank"] == 1 and report["ranked"]["record"] and report["ranked"]["board"][0]["name"] == "玩家一"
    assert store.board(sig)[0]["total"] == report["total"]
    # a stopped ranked round: reported, not on the board
    game.start(store, kind="ranked", player="玩家二")
    for _ in range(600):
        st.time += 0.02
        game.tick(0.02)
        if game.results:
            break
    game.stop()
    assert game.report["ranked"]["void"] and not game.report["complete"]
    assert [e["name"] for e in store.board(sig)] == ["玩家一"]


def test_shatter(tmp_path, robot_sil):
    """A quarter or more of the robot out of the hole at the contact: the wall shatters at once, scored by that pose,
    the robot knocked back along the wall's travel instead of reset."""
    from policy_arena.play import silhouette as sil
    from policy_arena.play.game import SHATTER_FIT, Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    rows = np.nonzero(figure.any(axis=1))[0]
    legs = figure.copy()
    legs[: rows[0] + int(0.55 * (rows[-1] - rows[0]))] = False  # a hole for the legs only: the body is out
    store = HoleStore(tmp_path)
    hid = store.save("hard", q, legs, 2.0, agent.robot.name, name="legs")
    st = FakeStage(agent, s, store, q)
    game = Game(st)
    game.start(store, hole=hid, speed="fast")
    for _ in range(2000):
        st.time += 0.02
        game.tick(0.02)
        if game.results:
            break
    r = game.results[0]
    assert r["shattered"] and r["grade"] == "crash" and r["score"] < 100 * SHATTER_FIT
    assert "knock" in st.calls and "reset" not in st.calls  # flying, not reset
    yaw = game.wall["yaw"]
    assert np.allclose(st.push, -np.array([np.cos(yaw), np.sin(yaw)]))  # along the wall's travel (towards -heading)
    assert game.wall["shattered"] and len(game.wall["impact"]) == 2
    for _ in range(400):
        st.time += 0.02
        game.tick(0.02)
        if game.state == "done":
            break
    assert game.report["shattered"] == 1


def test_wall_in_the_camera_frame(tmp_path, robot_sil):
    """Walls come along the camera's frame (+x, through the origin), wherever the robot stands or faces."""
    import math

    import mujoco

    from policy_arena.play import silhouette as sil
    from policy_arena.play.game import FORWARD_YAW, Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    store = HoleStore(tmp_path)
    hid = store.save("easy", q, figure, 5.0, agent.robot.name, name="a")
    moved = q.copy()
    moved[:2] = [0.6, -0.4]
    moved[3:7] = [math.cos(0.25), 0, 0, math.sin(0.25)]  # the robot off the origin and turned
    st = FakeStage(agent, s, store, moved)
    game = Game(st)
    game.start(store, hole=hid, speed="slow")
    for _ in range(100):
        st.time += 0.02
        game.tick(0.02)
    w = game.wall
    assert w is not None and np.allclose(w["origin"], 0) and w["yaw"] == FORWARD_YAW
    agent.data.qpos[:2] = [1.5, 1.0]
    mujoco.mj_kinematics(agent.robot.model, agent.data)
    for _ in range(10):
        st.time += 0.02
        game.tick(0.02)
    assert np.allclose(w["origin"], 0) and w["yaw"] == FORWARD_YAW


def test_debris_lingers_then_dissolves():
    """A shattered wall's pieces: the break in slow motion, the pieces lying where they fell until the next wall, then
    dissolving (fading, shrinking) and gone."""
    from types import SimpleNamespace

    from policy_arena.play import scene as sc
    from policy_arena.play import silhouette as sil

    class Node(SimpleNamespace):
        def remove(self):
            self.removed = True

    class Scene:
        def __init__(self):
            self.nodes = []

        def add_frame(self, name, **kw):
            node = Node(name=name, removed=False, opacity=None, scale=1.0, **kw)
            self.nodes.append(node)
            return node

        add_mesh_simple = lambda self, name, v, f, **kw: self.add_frame(name)

    mask = np.zeros((sil.ROWS, sil.COLS), bool)
    mask[60:200, 120:180] = True
    hole = SimpleNamespace(mask=mask)
    wall = {"id": "easy/a", "serial": 1.0, "hole": hole, "origin": np.zeros(2), "yaw": 0.0, "pos": 0.0, "speed": 1.2,
            "shattered": True, "impact": (0.0, 1.0)}
    scene = Scene()
    d = sc.Debris(scene, wall, 0.0)
    assert d.pieces
    first = d.pieces[0]["p"].copy()
    d.step(0.1)  # slow motion: the first tenth of a second moves the pieces less than real time would
    moved_slow = np.linalg.norm(d.pieces[0]["p"] - first)
    assert moved_slow < np.linalg.norm(d.pieces[0]["v"]) * 0.1 + 0.05
    t = 0.1
    while t < 12.0:  # no next wall: they stay, at rest on the floor
        t += 0.05
        assert d.step(t)
    assert all(p["rest"] for p in d.pieces)
    d.fade(t)
    t += sc.DISSOLVE_S / 2
    assert d.step(t) and 0.0 < d.pieces[0]["m"].opacity < 1.0 and d.pieces[0]["m"].scale < 1.0
    t += sc.DISSOLVE_S
    assert not d.step(t)  # dissolved: the view removes them


def test_recordings_go_to_their_page_folder(tmp_path, monkeypatch):
    """Each page's camera recordings in a folder of its own (recordings/热身, 游玩, 采集), named by the start time."""
    import asyncio
    import json

    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    from policy_arena.play import web as pw

    async def fake_save(request):  # the show's MP4 conversion: a file in recordings/
        f = tmp_path / "camera-x.mp4"
        f.write_bytes(b"mp4")
        return web.json_response({"ok": True, "path": str(f)})

    monkeypatch.setattr(pw, "save_recording", fake_save)

    def post(kind):
        request = make_mocked_request("POST", f"/api/play/recordings?started=2026-11-26T02:42:13.000Z&kind={kind}")
        return asyncio.run(pw.save_game_recording(request))

    for kind, folder in pw.RECORDING_FOLDERS.items():
        saved = json.loads(post(kind).text)
        path = Path(saved["path"])
        assert saved["folder"] == folder and path.parent == tmp_path / folder and path.exists()
        assert path.name.endswith(".mp4") and path.name.startswith("2026-11-26_")
    again = Path(json.loads(post("game").text)["path"])  # the same second again: -2
    assert again.stem.endswith("-2") and again.parent == tmp_path / "游玩"
    assert post("nope").status == 400


def test_push_back_on_a_partial_hit(tmp_path, robot_sil):
    """Through the hole with the arms out (not enough to shatter): pushed back at the contact, gently (PUSH_MIN ..
    PUSH_MAX along the wall's travel), and reset only after the result (it staggers meanwhile)."""
    from policy_arena.play import silhouette as sil
    from policy_arena.play.game import PUSH_MAX, PUSH_MIN, Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    store = HoleStore(tmp_path)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    hid = store.save("normal", q, figure, 4.0, agent.robot.name, name="stand")
    arms = q.copy()
    adr = agent.robot.model.jnt_qposadr
    for name, value in (("left_shoulder_roll_joint", 0.5), ("right_shoulder_roll_joint", -0.5)):
        arms[adr[agent.robot.model.joint("robot/" + name).id]] = value
    st = FakeStage(agent, s, store, arms)
    game = Game(st)
    game.start(store, hole=hid, speed="fast")
    for _ in range(2000):
        st.time += 0.02
        game.tick(0.02)
        if game.results:
            break
    r = game.results[0]
    assert not r["shattered"] and r["score"] < 100
    assert "push" in st.calls and "knock" not in st.calls
    direction, impulse = st.pushed
    assert PUSH_MIN <= impulse <= PUSH_MAX and direction[0] < -0.99  # back along the wall's travel (-x)
    assert "reset" not in st.calls  # not yet: the robot staggers through the result
    for _ in range(300):
        st.time += 0.02
        game.tick(0.02)
        if "reset" in st.calls:
            break
    assert "reset" in st.calls


def test_hit_parts_knocked_out_of_the_wall():
    """At the contact the overlapping blocks (one per body part, game.py's ``knock``) are knocked out of the wall at
    once (the mesh rebuilt with them open), dropping as whole blocks that dissolve; the wall goes on."""
    from types import SimpleNamespace

    from policy_arena.play import scene as sc
    from policy_arena.play import silhouette as sil

    class Node(SimpleNamespace):
        def remove(self):
            self.removed = True

    class Scene:
        def __init__(self):
            self.meshes = []

        def add_frame(self, name, **kw):
            return Node(name=name, removed=False, visible=kw.get("visible", True), opacity=None, scale=1.0, position=None, wxyz=None)

        def add_mesh_simple(self, name, v, f, **kw):
            self.meshes.append(name)
            return self.add_frame(name)

    scene = Scene()
    view = sc.WallView(SimpleNamespace(scene=scene))
    mask = np.zeros((sil.ROWS, sil.COLS), bool)
    mask[60:200, 120:180] = True
    wall = {"id": "easy/a", "serial": 1.0, "hole": SimpleNamespace(mask=mask), "origin": np.zeros(2), "yaw": 0.0,
            "pos": 0.0, "speed": 1.2}
    stage = SimpleNamespace(game=SimpleNamespace(wall=wall, state="running"), time=0.0)
    view.update(stage, rebuilt=True)
    walls = scene.meshes.count("/arena/play_wall/mesh")
    arm, leg = np.zeros_like(mask), np.zeros_like(mask)
    arm[100:130, 90:120] = True
    leg[200:230, 140:160] = True
    wall["knock"] = [arm, leg]  # the contact: two parts on the wall
    stage.time = 0.04
    view.update(stage, rebuilt=False)
    assert scene.meshes.count("/arena/play_wall/mesh") == walls + 1 and view.carved[110, 100] and view.carved[215, 150]
    assert len(view.chips) == 1 and len(view.chips[0].pieces) == 2 and view.frame.visible  # two blocks; the wall goes on
    stage.time = 0.08
    view.update(stage, rebuilt=False)  # once only
    assert scene.meshes.count("/arena/play_wall/mesh") == walls + 1
    while stage.time < sc.CHIP_S + sc.CHIP_DISSOLVE_S + 1:
        stage.time += 0.05
        view.update(stage, rebuilt=False)
    assert not view.chips  # dissolved


def test_judged_at_the_contact(tmp_path, robot_sil):
    """The wall is judged at the contact: the score and the page's outline are that pose's, whatever the robot does
    after (staggering, flying)."""
    import mujoco

    from policy_arena.play import silhouette as sil
    from policy_arena.play.game import Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    store = HoleStore(tmp_path)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    hid = store.save("normal", q, figure, 4.0, agent.robot.name, name="stand")
    st = FakeStage(agent, s, store, q)
    game = Game(st)
    game.start(store, hole=hid, speed="fast")
    for _ in range(2000):
        st.time += 0.02
        game.tick(0.02)
        if game.results:
            break
    r = dict(game.results[0])
    frozen = game.view["polys"]
    adr = agent.robot.model.jnt_qposadr
    for name, value in (("left_shoulder_roll_joint", 1.4), ("right_shoulder_roll_joint", -1.4)):  # arms flung out after
        agent.data.qpos[adr[agent.robot.model.joint("robot/" + name).id]] = value
    mujoco.mj_kinematics(agent.robot.model, agent.data)
    for _ in range(20):
        st.time += 0.02
        game.tick(0.02)
    assert game.results[0]["score"] == r["score"] and game.results[0]["hit_cm2"] == r["hit_cm2"] and r["score"] >= 99
    assert game.view["polys"] == frozen  # the outline stays the contact's


def stand_figure(agent, s, q):
    from policy_arena.play import silhouette as sil

    return sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])


def run_until(game, st, done, steps=2000):
    for _ in range(steps):
        st.time += 0.02
        game.tick(0.02)
        if done():
            return
    raise AssertionError("not reached")


def test_hole_in_a_running_round_is_kept(tmp_path, robot_sil):
    """A hole still to play (or being played) can be neither deleted nor moved; holes deleted on disk meanwhile are
    played from memory (loaded at the start)."""
    from types import SimpleNamespace

    from policy_arena.play import web as pw
    from policy_arena.play.game import Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = stand_figure(agent, s, q)
    store = HoleStore(tmp_path)
    a = store.save("easy", q, figure, 5.0, agent.robot.name, name="a")
    b = store.save("easy", q, figure, 5.0, agent.robot.name, name="b")
    st = FakeStage(agent, s, store, q)
    game = Game(st)
    game.start(store, level="easy", count=2, speed="fast")
    page = SimpleNamespace(play=SimpleNamespace(game=game, holes=store, capture=SimpleNamespace(state="idle")))
    for name, payload in (("hole_delete", {"id": game.queue[1]}), ("hole_level", {"id": game.queue[0], "level": "hard"})):
        with pytest.raises(ValueError, match="正在进行"):
            pw.PlayController.command(page, name, payload)
    assert set(store.ids()) == {a, b}
    for hole_id in (a, b):  # gone on disk and refreshed: the round goes on
        (tmp_path / f"{hole_id}.npz").unlink()
    store.refresh()
    run_until(game, st, lambda: game.state == "done", 6000)
    assert len(game.results) == 2
    assert not game.uses(a)  # over: free to go


def test_broken_holes_at_the_start(tmp_path, robot_sil):
    """Unreadable holes (a corrupt file, another grid) are left out of a random pool, and refuse a chosen hole or a
    ranked set; nothing left: no round."""
    from policy_arena.play.game import Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    store = HoleStore(tmp_path)
    good = store.save("normal", q, stand_figure(agent, s, q), 5.0, agent.robot.name, name="good")
    (tmp_path / "normal" / "corrupt.npz").write_bytes(b"not a zip")
    np.savez(tmp_path / "normal" / "grid.npz", mask=np.zeros((3, 3), bool), silhouette=np.zeros((3, 3), bool),
             dilate_cm=5.0, res=0.01)
    store.refresh()
    st = FakeStage(agent, s, store, q)
    logged = []
    st.log = lambda message, kind="info": logged.append(message)
    game = Game(st)
    game.start(store, level="normal", count=10, speed="fast")
    assert game.queue == [good] * 10 and sum("left out" in m for m in logged) == 2
    for hole in ("normal/corrupt", "normal/grid"):
        with pytest.raises(ValueError):
            game.start(store, hole=hole)
    store.set_ranked([good, "normal/corrupt"], "fast")
    with pytest.raises(ValueError, match="排位"):
        game.start(store, kind="ranked", player="p")
    store.delete(good)
    with pytest.raises(ValueError, match="读不出来"):
        game.start(store, level="normal")


def test_game_error_ends_the_round(tmp_path, robot_sil):
    """Whatever the game's step raises is logged and ends the round (as a stop); the stage's step never sees it."""
    from types import SimpleNamespace

    from policy_arena.play.game import Game
    from policy_arena.play.holes import HoleStore
    from policy_arena.play.stage import PlayStage

    agent, s = robot_sil
    q = stand_qpos(agent)
    store = HoleStore(tmp_path)
    hid = store.save("easy", q, stand_figure(agent, s, q), 5.0, agent.robot.name, name="a")
    st = FakeStage(agent, s, store, q)
    logged = []
    st.log = lambda message, kind="info": logged.append((kind, message))
    game = Game(st)
    game.start(store, level="easy", count=3, speed="fast")
    run_until(game, st, lambda: bool(game.results))

    def broken():
        raise RuntimeError("boom")

    game._spawn = broken
    holder = SimpleNamespace(game=game, log=st.log, _game_error=None)
    run_until(game, st, lambda: game.wall is None, 400)  # the follow-through over: the next wall spawns next
    PlayStage._game_tick(holder, 0.02)
    assert game.state == "done" and game.report and not game.report["complete"]  # stopped: the walls played reported
    assert st.calls[-1] == "end" and any(kind == "error" and "boom" in m for kind, m in logged)
    game.tick = lambda dt: broken()  # not running: logged once, not every step
    for _ in range(5):
        PlayStage._game_tick(holder, 0.02)
    assert sum("boom" in m for _, m in logged) == 1  # the same error as the one that ended the round
    assert hid


def test_malformed_ranked_files(tmp_path, capsys):
    """ranked.json / leaderboard.json of the wrong shape are an empty set / board (warned once), never an error."""
    import json

    from policy_arena.play.holes import HoleStore

    store = HoleStore(tmp_path)
    for ranked in ([], {"holes": 5}, {"holes": "abc", "speed": ["x"]}, None):
        (tmp_path / "ranked.json").write_text(json.dumps(ranked))
        assert store.ranked()["holes"] == [] and store.ranked()["speed"] == "normal"
    sig = store.ranked()["sig"]
    for board in ([], {"entries": None}, {"entries": {"a": 1}}, 3):
        (tmp_path / "leaderboard.json").write_text(json.dumps(board))
        assert store.board(sig) == [] and store.entries(sig) == []
    rows = [{"name": "a", "total": None, "set": sig}, {"name": "b", "total": "x", "set": sig},
            {"name": ["c"], "total": 50, "set": sig}, {"name": "d", "total": 60, "set": sig, "at": "later"},
            {"name": "e", "total": 70.5, "set": sig, "at": 1.0}, "junk"]
    (tmp_path / "leaderboard.json").write_text(json.dumps({"entries": rows}))
    for _ in range(3):
        assert [(e["name"], e["total"]) for e in store.board(sig)] == [("e", 70.5), ("d", 60.0)]
    placed = store.add_entry("f", 65.0, [65.0], sig)
    assert placed["rank"] == 2 and placed["of"] == 3
    assert len(json.loads((tmp_path / "leaderboard.json").read_text())["entries"]) == 6  # the bad ones kept as written
    (tmp_path / "leaderboard.json").write_text("[]")
    store.add_entry("g", 10.0, [10.0], sig)  # not a board: set aside, a new one
    assert [e["name"] for e in store.board(sig)] == ["g"] and list(tmp_path.glob("leaderboard.bad-*.json"))
    out = capsys.readouterr().out
    assert out.count("3 malformed entries skipped") == 1 and out.count("ranked.json is not an object") == 1


def test_last_wall_hint_shows(tmp_path, robot_sil):
    """The last wall's outcome (the cut held: the page's 穿过去了 / 擦到墙了) shows like any other while the round ends."""
    from types import SimpleNamespace

    from policy_arena.play import web as pw
    from policy_arena.play.game import Game
    from policy_arena.play.holes import HoleStore
    from policy_arena.play.stage import PlayStage

    class HeldStage(FakeStage):
        held = False

        def hold(self, reason):
            super().hold(reason)
            self.held = True

        def end_round(self, reason, keep_held=False):
            super().end_round(reason)
            self.held = self.held and keep_held

        def reset_robot(self, reason):
            super().reset_robot(reason)
            self.held = False

    agent, s = robot_sil
    q = stand_qpos(agent)
    store = HoleStore(tmp_path)
    hid = store.save("easy", q, stand_figure(agent, s, q), 5.0, agent.robot.name, name="a")
    st = HeldStage(agent, s, store, q)
    st.game = game = Game(st)
    game.start(store, hole=hid, speed="fast")
    run_until(game, st, lambda: bool(game.results))
    assert "end" in st.calls and pw.held_kind(st) == "clean"  # the round over, the hint up
    run_until(game, st, lambda: game.state == "done")
    assert pw.held_kind(st) is None
    real = SimpleNamespace(held=True, session=None)  # the stage's own: kept only when asked
    PlayStage.end_round(real, "game over", keep_held=True)
    assert real.held
    PlayStage.end_round(real, "game stopped")
    assert not real.held


def test_grade_of_the_shown_score():
    """Graded (and shattered) on the score as shown, to 0.1."""
    from policy_arena.play.game import SHATTER_FIT, grade, points

    assert points(0.7496) == 75.0 and grade(74.96) == "pass" and not points(0.7496) < 100 * SHATTER_FIT
    assert points(0.7494) == 74.9 and grade(74.94) == "crash" and points(0.7494) < 100 * SHATTER_FIT
    assert grade(89.96) == "perfect" and grade(79.95) == "great"


def test_hole_names_unique_across_levels(tmp_path, robot_sil):
    """One name, one hole in the whole library; a ranked board signs the level too (old name-only boards still read)."""
    import json

    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = stand_figure(agent, s, q)
    store = HoleStore(tmp_path)
    a = store.save("easy", q, figure, 5.0, agent.robot.name, name="pose-1")
    b = store.save("hard", q, figure, 5.0, agent.robot.name, name="pose-1")  # the same frame to another level
    assert a == "easy/pose-1" and b == "hard/pose-1-2"
    assert store.set_level(b, "easy") == "easy/pose-1-2"
    assert store.signature(["easy/x"], "fast") != store.signature(["hard/x"], "fast")
    ranked = store.set_ranked([a], "fast")
    old = {"name": "老玩家", "total": 88.0, "set": store.legacy_signature([a], "fast"), "at": 1.0}
    (tmp_path / "leaderboard.json").write_text(json.dumps({"entries": [old]}))
    assert [e["name"] for e in store.board(ranked["sig"], legacy=ranked["legacy"])] == ["老玩家"]
    assert store.board(ranked["sig"]) == []


def test_recording_retry_saves_once(tmp_path, monkeypatch):
    """A retry of a saved recording (the same ``clip``) answers with the file saved before instead of a second one."""
    import asyncio
    import json

    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    from policy_arena.play import web as pw

    saves = []

    async def fake_save(request):
        saves.append(1)
        f = tmp_path / "camera-x.mp4"
        f.write_bytes(b"mp4")
        return web.json_response({"ok": True, "path": str(f)})

    monkeypatch.setattr(pw, "save_recording", fake_save)

    def post(clip=None):
        query = "started=2026-11-26T02:42:13.000Z&kind=game" + (f"&clip={clip}" if clip is not None else "")
        return asyncio.run(pw.save_game_recording(make_mocked_request("POST", f"/api/play/recordings?{query}")))

    first = json.loads(post("retry-test_1").text)
    again = json.loads(post("retry-test_1").text)
    assert again == first and len(saves) == 1 and len(list((tmp_path / "游玩").iterdir())) == 1
    other = json.loads(post("retry-test_2").text)  # another recording of the same second: -2
    assert other["path"] != first["path"] and Path(other["path"]).stem.endswith("-2")
    Path(first["path"]).unlink()  # gone meanwhile: saved again
    assert Path(json.loads(post("retry-test_1").text)["path"]).exists() and len(saves) == 3
    assert post("bad id!").status == 400 and post("x" * 65).status == 400 and len(saves) == 3
    post()
    post()  # no clip: as before, each saved
    assert len(saves) == 5
