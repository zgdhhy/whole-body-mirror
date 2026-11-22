"""Diagnostic correctness and episode isolation on the self-contained test robot."""
import json

import numpy as np
import pytest

from policy_arena.agent import Agent
from policy_arena.arena import Arena, ArenaCfg
from policy_arena.core.motion import load_clip
from policy_arena.telemetry import agent_snapshot, snapshot


def test_unstepped_policy_reports_unavailable_measurements(workspace):
    agent = Agent.from_policy(workspace / 'plugin_policy')
    agent.set_clip(load_clip(workspace / 'stand.npz'))
    data = agent_snapshot(agent)
    assert data['scores']['recent'] is None
    assert data['inference']['p95'] is None and data['max_load'] is None
    assert data['contacts'] is None and data['action_delta'] is None
    assert not data['history']
    assert all(joint['reference'] is None for joint in data['joints'])
    json.dumps(data, allow_nan=False)


def test_reward_decomposition_reconstructs_score_and_joint_load(workspace):
    agent = Agent.from_policy(workspace / 'plugin_policy')
    agent.set_clip(load_clip(workspace / 'stand.npz'))
    for _ in range(8):
        agent.step()
    data = agent_snapshot(agent)
    reconstructed = sum(term['contribution'] for term in data['terms'].values()) + sum(data['penalties'].values())
    assert reconstructed == pytest.approx(data['scores']['instant'], abs=5e-6)
    assert data['inference']['samples'] == 8
    assert data['step_timing']['p95'] >= data['inference']['p95'] >= 0
    assert all(joint['unit'] == 'rad' and joint['effort_limit'] == 30 for joint in data['joints'])
    assert all(joint['target'] is not None for joint in data['joints'])
    assert data['observations'][0]['finite']
    assert data['contacts']['normal_force'] >= 0
    assert len(data['history']['body_error']) == 8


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


def test_reset_archives_exact_result_without_leaking_history(workspace):
    arena = Arena(ArenaCfg(on_end='stop'))
    first = arena.add_policy(workspace / 'plugin_policy', name='first')
    second = arena.add_policy(workspace / 'plugin_policy', name='second')
    arena.add_motions(workspace / 'stand.npz')
    for _ in range(4):
        arena.step()
    previous_id, previous_episode = second.id, second.episode
    score = second.metrics.normalized_return
    arena.restart()
    assert second.id == previous_id and second.episode == previous_episode + 1
    assert len(arena.episodes) == 2 and arena.episodes[-1]['normalized_return'] == score
    assert agent_snapshot(second)['scores']['recent'] is None
    assert not agent_snapshot(second)['history']
    arena.remove_agent(0)
    assert arena.agents[0].id == previous_id and first.id != previous_id
    assert len(arena.episodes) == 2
    json.dumps(snapshot(arena, {}, {}), allow_nan=False)


def test_incompatible_clip_clears_old_diagnostics(workspace):
    agent = Agent.from_policy(workspace / 'plugin_policy')
    agent.set_clip(load_clip(workspace / 'stand.npz'))
    agent.step()
    agent.set_clip(load_clip(workspace / 'stand.npz'), ref=ValueError('incompatible clip'))
    data = agent_snapshot(agent)
    assert data['state'] == 'error' and not data['history']
    assert data['scores']['recent'] is None and not data['errors']
    assert all(joint['reference'] is None and joint['target'] is None for joint in data['joints'])


def test_slide_joint_uses_linear_units(workspace):
    model = workspace / 'robot' / 'robot.xml'
    model.write_text(model.read_text().replace('name="hip_l" type="hinge"', 'name="hip_l" type="slide"'))
    agent = Agent.from_policy(workspace / 'plugin_policy')
    agent.set_clip(load_clip(workspace / 'stand.npz'))
    agent.step()
    joints = {item['name']: item for item in agent_snapshot(agent)['joints']}
    assert joints['hip_l']['unit'] == 'm'
    assert joints['knee_l']['unit'] == 'rad'


def test_runtime_error_is_visible_until_explicit_restart(workspace):
    arena = Arena(ArenaCfg(on_end='loop'))
    agent = arena.add_policy(workspace / 'plugin_policy')
    arena.add_motions(workspace / 'stand.npz')
    backend = agent.backend
    agent.backend = lambda inputs, context: np.full(len(agent.joint_names), np.nan)
    arena.step()
    assert agent.error and agent.done
    arena.step()
    assert agent_snapshot(agent)['state'] == 'error'
    agent.backend = backend
    arena.restart()
    arena.step()
    assert agent.error is None and agent.steps == 1
