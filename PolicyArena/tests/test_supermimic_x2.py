"""The SuperMimic GenCoord X2 policies exported by tools/export_supermimic_x2.py (skipped without them): the
interface the supermimic layout derives, tracking of the X2 test clips, and the show's lookahead."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "assets" / "agibot-x2-ultra"
POLICIES = [PACKAGE / "policies" / n for n in ("x2_gencoord_12k", "x2_gencoord_13k")]
TEST_CLIPS = PACKAGE / "motions" / "test"


@pytest.mark.parametrize("policy", POLICIES, ids=lambda p: p.name)
def test_policy_tracks_and_sets_the_show_lookahead(policy):
    if not (policy / f"{policy.name}.onnx").is_file():
        pytest.skip(f"{policy.name} is not exported")
    from policy_arena.agent import Agent
    from policy_arena.core.motion import MotionSource
    from policy_arena.show.session import ShowSession

    agent = Agent.from_policy(policy)
    assert set(agent.groups) == {"rep_state", "goal"}
    src = MotionSource(TEST_CLIPS)
    agent.set_clip(src.clip(src.index("dance_latino_chase_mambo_pivot_R_001__A311"), agent.robot.root_body))
    assert agent.error is None
    for _ in range(300):
        agent.step()
    m = agent.metrics
    assert m.fell_at is None and m.mean_reward > 0.6, m.summary()
    # goal frames t, t+5, ..., t+45: the show delays the stream by 46 frames so all of them are real
    assert ShowSession._layout_lookahead(type("S", (), {"agent": agent})()) == 46


def test_stand_follows_the_min_knee_setting_at_once():
    """The stand bends its knees ``foot_min_knee_deg`` (show and play share the session); changing it on the panel
    blends the robot on the stand into the new one, 0 brings back the robot's own stand."""
    policy = POLICIES[1]
    if not (policy / f"{policy.name}.onnx").is_file():
        pytest.skip(f"{policy.name} is not exported")
    import math

    import numpy as np

    from policy_arena.show.session import ShowCfg
    from policy_arena.show.stage import ShowStage, ShowStageCfg

    stage = ShowStage(ShowStageCfg(show=ShowCfg(foot_min_knee_deg=10)), bridge=None)
    agent = stage.start(policy)
    s = stage.session
    knee = agent.robot.joint_names.index("left_knee_joint")
    track = s.track
    assert math.isclose(s.stand_pose.joint_pos[knee], math.radians(10)) and s.mode == "waiting"
    assert math.isclose(track.joint_pos[track.last][knee], math.radians(10))
    for _ in range(5):
        stage.step()
    s.configure(foot_min_knee_deg=30)
    assert math.isclose(s.stand_pose.joint_pos[knee], math.radians(30))
    seen = []
    for _ in range(round(s.cfg.stand_blend_s / s.dt) + 2):
        stage.step()
        seen.append(track.joint_pos[track.last][knee])
    assert np.all(np.diff(seen) >= -1e-9) and seen[0] < math.radians(29)  # blended over stand_blend_s, not a jump
    assert math.isclose(seen[-1], math.radians(30), abs_tol=1e-6)
    s.configure(foot_min_knee_deg=0)
    assert math.isclose(s.stand_pose.joint_pos[knee], agent.robot.default_joint_pos[knee])
    for _ in range(80):
        stage.step()
    assert not agent.done and agent.robot.root_pos(agent.data)[2] > 0.5


def test_symmetric_policy_is_on_by_default_and_switches_at_once():
    policy = POLICIES[1]
    if not (policy / f"{policy.name}.onnx").is_file():
        pytest.skip(f"{policy.name} is not exported")
    import numpy as np

    from policy_arena.show import livecfg
    from policy_arena.show.session import ShowCfg
    from policy_arena.show.stage import ShowStage, ShowStageCfg

    assert livecfg.BY_KEY["symmetric"].default is True and livecfg.show_kwargs({"symmetric": False}) == {"symmetric": False}
    stage = ShowStage(ShowStageCfg(show=ShowCfg()), bridge=None)
    agent = stage.start(policy)
    assert agent.symmetric
    for _ in range(5):
        stage.step()
    m = agent.mirror
    assert np.allclose(m.apply(agent.mirror.act(agent.backend, agent.inputs, agent)),
                       agent.mirror.act(agent.backend, m.inputs(agent.inputs), agent), atol=1e-5)
    stage.session.configure(symmetric=False)
    assert not agent.symmetric
    stage.step()
    stage.session.configure(symmetric=True)
    assert agent.symmetric and not agent.done
