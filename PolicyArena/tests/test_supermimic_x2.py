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
