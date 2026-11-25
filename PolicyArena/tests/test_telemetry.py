"""Diagnostic correctness and episode isolation on the self-contained test robot."""

import numpy as np
import pytest

from policy_arena.agent import Agent
from policy_arena.core.motion import load_clip
from policy_arena.telemetry import agent_snapshot


def test_warning_matches_strict_fall_condition(workspace):
    agent = Agent.from_policy(workspace / 'plugin_policy')
    agent.set_clip(load_clip(workspace / 'stand.npz'))
    agent.step()
    agent.metrics.stability['tilt_error'] = 0
    agent.metrics.stability['height_error'] = agent.fall.height
    assert 'fall_threshold' not in [item['code'] for item in agent_snapshot(agent)['warnings']]
    assert 'fall_margin' in [item['code'] for item in agent_snapshot(agent)['warnings']]
    agent.metrics.stability['height_error'] = agent.fall.height * 1.01
    assert 'fall_threshold' in [item['code'] for item in agent_snapshot(agent)['warnings']]
    agent.metrics.stability['height_threshold'] = 0
    assert 'fall_threshold' in [item['code'] for item in agent_snapshot(agent)['warnings']]


def test_nonfinite_policy_output_never_enters_physics(workspace):
    agent = Agent.from_policy(workspace / 'plugin_policy')
    agent.set_clip(load_clip(workspace / 'stand.npz'))
    before = agent.data.qpos.copy()
    agent.backend = lambda inputs, context: np.full(len(agent.joint_names), np.nan)
    with pytest.raises(ValueError, match='finite'):
        agent.step()
    assert np.array_equal(before, agent.data.qpos)
    assert agent.steps == agent.metrics.steps == 0
    agent.backend = lambda inputs, context: np.array(1.)
    with pytest.raises(ValueError, match='one-dimensional'):
        agent.step()


