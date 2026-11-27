"""The wall game: silhouettes, dilation, the hole library and the scoring (no bridge, no page)."""

from __future__ import annotations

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

    def end_round(self, reason):
        self.calls.append("end")

    def reset_robot(self, reason):
        self.calls.append("reset")

    def knock_back(self, push, reason):
        self.calls.append("knock")
        self.push = push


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
    assert store.ranked() == {"holes": [], "speed": "normal", "sig": store.signature([], "normal")}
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
    moved = store.set_level(a, "normal")  # the same pose: still ranked, the same board
    assert store.ranked()["holes"] == [b, moved] and store.ranked()["sig"] == sig
    store.delete(b)  # gone from the set: a new board
    assert store.ranked()["holes"] == [moved] and store.ranked()["sig"] != sig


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
    """A third or more of the robot out of the hole at the contact: the wall shatters at once, scored by that pose,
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


def test_wall_aims_at_robot(tmp_path, robot_sil):
    """A far wall keeps coming straight at the robot (it moved and turned after the wall appeared); a near one does not."""
    import math

    import mujoco

    from policy_arena.core.math_utils import yaw_of
    from policy_arena.play import silhouette as sil
    from policy_arena.play.game import AIM_DIST, Game
    from policy_arena.play.holes import HoleStore

    agent, s = robot_sil
    q = stand_qpos(agent)
    figure = sil.rasterize(s.polygons(s.pose(sil.canonical_qpos(agent.robot, q)), (0, 0), 0.0)[0])
    store = HoleStore(tmp_path)
    hid = store.save("easy", q, figure, 5.0, agent.robot.name, name="a")
    st = FakeStage(agent, s, store, q)
    game = Game(st)
    game.start(store, hole=hid, speed="slow")
    st.time += 0.02
    game.tick(0.02)
    w = game.wall
    assert w is not None and np.allclose(w["origin"], q[:2])

    def move(x, y, yaw):
        agent.data.qpos[:2] = [x, y]
        agent.data.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_kinematics(agent.robot.model, agent.data)

    move(0.6, -0.4, 0.5)
    for _ in range(100):  # 2 s, still far
        st.time += 0.02
        game.tick(0.02)
    assert w["pos"] > AIM_DIST and np.allclose(w["origin"], [0.6, -0.4], atol=1e-3) and abs(w["yaw"] - 0.5) < 1e-3
    while w["pos"] > AIM_DIST - 0.5:
        st.time += 0.02
        game.tick(0.02)
    move(1.5, 1.0, -0.3)  # near: the line stays
    for _ in range(10):
        st.time += 0.02
        game.tick(0.02)
    assert np.allclose(w["origin"], [0.6, -0.4], atol=1e-3) and abs(w["yaw"] - 0.5) < 1e-3
    assert abs(yaw_of(agent.robot.root_quat(agent.data)) + 0.3) < 1e-6
