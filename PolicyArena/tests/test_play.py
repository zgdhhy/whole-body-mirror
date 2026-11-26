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
