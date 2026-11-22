"""Numeric, versioned diagnostic snapshots for the web API and exported reports.

Distances are metres, angles radians, torques N m, forces N, and timings ms.
Unavailable measurements are JSON null.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

from policy_arena.agent import Agent
from policy_arena.arena import Arena
from policy_arena.core.diagnostics import contacts
from policy_arena.core.ui.dashboard import finite
from policy_arena.metrics import POSITIVE_WEIGHT, REWARD_TERMS
from policy_arena.ui.common import agent_state, recent_reward

SCHEMA_VERSION = 2
HISTORY_POINTS = 160


def distribution(values) -> dict:
    if not values:
        return {"last": None, "mean": None, "p95": None, "samples": 0}
    values = np.asarray(values)
    return {"last": float(values[-1]), "mean": float(np.mean(values)),
            "p95": float(np.percentile(values, 95)), "samples": len(values)}


def joint_diagnostics(agent: Agent) -> list[dict]:
    robot, data, model = agent.robot, agent.data, agent.robot.model
    metrics = agent.metrics
    frame = metrics.last_frame if metrics else None
    scored = frame is not None and agent.ref is not None and agent.error is None
    efforts = robot.effort_limit(np.arange(len(robot.joint_names)))
    target_by_joint = dict(zip(agent.joint_names, agent.action_target)) if scored and agent.action_target is not None else {}
    rows = []
    for index, name in enumerate(robot.joint_names):
        position = float(data.qpos[robot.qadr[index]])
        lower, upper = robot.soft_joint_range[index]
        violation = max(float(lower - position), float(position - upper), 0.0)
        actuator = robot.joint_actuator[index]
        torque = None
        limit = None
        if actuator >= 0:
            gear = abs(float(model.actuator_gear[actuator, 0]))
            torque = float(data.qfrc_actuator[robot.dadr[index]])
            joint_id = robot.joint_ids[index]
            if getattr(model, 'jnt_actfrclimited', np.zeros(model.njnt))[joint_id]:
                limit = float(np.max(np.abs(model.jnt_actfrcrange[joint_id])))
            elif model.actuator_forcelimited[actuator]:
                limit = float(np.max(np.abs(model.actuator_forcerange[actuator]))) * gear
            elif math.isfinite(efforts[index]):
                limit = float(efforts[index])
        reference = float(agent.ref.joint_pos[frame, index]) if scored else None
        unit = 'rad' if model.jnt_type[robot.joint_ids[index]] == mujoco.mjtJoint.mjJNT_HINGE else 'm'
        rows.append({"name": name, "unit": unit, "position": position, "reference": reference,
                     "error": abs(position - reference) if reference is not None else None,
                     "velocity": float(data.qvel[robot.dadr[index]]), "target": target_by_joint.get(name),
                     "torque": torque, "effort_limit": limit,
                     "load": abs(torque) / limit if torque is not None and limit and limit > 0 else None,
                     "lower": float(lower), "upper": float(upper), "violation": violation})
    return rows


def agent_snapshot(agent: Agent) -> dict:
    metrics = agent.metrics
    valid = metrics is not None and metrics.steps > 0 and agent.error is None
    state, _ = agent_state(agent)
    stability = dict(metrics.stability) if valid else {}
    for axis in ('height', 'tilt'):
        threshold = stability.get(axis + '_threshold')
        stability[axis + '_ratio'] = stability.get(axis + '_error', 0) / threshold if threshold and threshold > 0 else None
        stability[axis + '_exceeded'] = stability.get(axis + '_error', 0) > threshold if threshold is not None else False
    risk = max((value for key, value in stability.items() if key.endswith('_ratio') and value is not None), default=0)
    joints = joint_diagnostics(agent)
    loads = [joint['load'] for joint in joints if joint['load'] is not None] if valid else []
    violations = [joint for joint in joints if joint['violation'] > 0.000001] if valid else []
    inference = distribution(agent.inference_ms)
    step = distribution(agent.step_ms)
    warnings = []
    if agent.error:
        warnings.append({"kind": "error", "code": "runtime_error", "detail": agent.error})
    if valid and any(stability.get(axis + '_exceeded') for axis in ('height', 'tilt')):
        warnings.append({"kind": "error", "code": "fall_threshold"})
    elif valid and risk >= .7:
        warnings.append({"kind": "warning", "code": "fall_margin"})
    if loads and max(loads) >= .95:
        warnings.append({"kind": "warning", "code": "effort_limit", "count": sum(load >= .95 for load in loads)})
    if violations:
        warnings.append({"kind": "warning", "code": "joint_limit", "count": len(violations)})
    if inference['p95'] is not None and inference['p95'] >= agent.control_dt * 1000:
        warnings.append({"kind": "warning", "code": "inference_budget"})
    if agent.action_clipped_fraction and agent.action_clipped_fraction > 0:
        warnings.append({"kind": "warning", "code": "action_clipped"})
    if agent.ref is not None and getattr(agent.ref, "warning", None):
        warnings.append({"kind": "warning", "code": "reference_below_ground", "depth": f"{agent.ref.ground_depth * 100:.1f}",
                         "robot": agent.ref.clip_robot or ""})
    history = {}
    if valid:
        length = len(metrics.hist['time'])
        indices = np.unique(np.linspace(0, length - 1, min(HISTORY_POINTS, length), dtype=int)) if length else []
        for key, values in metrics.hist.items():
            samples = list(values)
            history[key] = [samples[index] for index in indices]
    bodies = []
    if valid and metrics.body_errors is not None:
        for body_id, error in zip(agent.robot.tracked_body_ids, metrics.body_errors):
            name = mujoco.mj_id2name(agent.robot.model, mujoco.mjtObj.mjOBJ_BODY, int(body_id)) or str(body_id)
            bodies.append({"name": name.removeprefix(agent.robot.prefix), "error": float(error)})
    frame = metrics.last_frame if valid else None
    return finite({
        "id": agent.id, "name": agent.name, "robot": agent.robot.name, "kind": agent.kind,
        "color": '#' + ''.join(f'{round(channel * 255):02x}' for channel in agent.color),
        "visible": agent.visible, "state": state, "error": agent.error, "episode": agent.episode,
        "steps": agent.steps, "frame": frame, "frames": agent.ref.T if agent.ref else 0,
        "duration": agent.ref.T * agent.control_dt if agent.ref else 0,
        "control_dt": agent.control_dt, "physics_dt": float(agent.robot.model.opt.timestep),
        "decimation": agent.decimation, "fall_at": metrics.fell_at if metrics else None,
        "scores": {"recent": recent_reward(agent) if valid else None, "mean": metrics.mean_reward if valid else None,
                   "return": metrics.normalized_return if valid else None,
                   "instant": metrics.hist['reward'][-1] if valid else None},
        "errors": metrics.last_errors if valid else {},
        "mean_errors": {key: metrics.mean(key) for key in metrics.sums} if valid else {},
        "terms": {key: {"value": metrics.last_terms.get(key) if valid else None, "weight": weight,
                         "contribution": weight * metrics.last_terms[key] / POSITIVE_WEIGHT if valid else None}
                  for key, (weight, _) in REWARD_TERMS.items()},
        "penalties": metrics.penalties if valid else {},
        "stability": stability, "inference": inference, "step_timing": step,
        "action_clipped_fraction": agent.action_clipped_fraction,
        "action_delta": metrics.hist['action_delta'][-1] if valid else None,
        "max_load": max(loads) if loads else None, "limit_count": len(violations) if valid else None,
        "saturated_count": sum(load >= .95 for load in loads) if loads else None,
        "observations": [{"name": key, "shape": list(value.shape), "finite": bool(np.isfinite(value).all())}
                         for key, value in agent.inputs.items()],
        "contacts": contacts(agent.robot, agent.data) if valid else None,
        "warnings": warnings, "history": history, "joints": joints, "bodies": bodies,
    })


def snapshot(arena: Arena, playback: dict, runtime: dict) -> dict:
    with arena.lock:
        agents = [agent_snapshot(agent) for agent in arena.agents]
        source = arena.source
        return finite({"schema_version": SCHEMA_VERSION, "timestamp": time.time(),
                       "clip": {"name": arena.clip_name, "source": source.label if source else '',
                                "source_index": arena.src_idx, "index": arena.clip_idx,
                                "count": len(source) if source else 0, "time": arena.time,
                                "duration": max((agent['duration'] for agent in agents), default=0)},
                       "playback": playback, "runtime": runtime, "agents": agents,
                       "episodes": list(reversed(arena.episodes[-30:])), "messages": list(arena.messages[-20:]),
                       "events": list(arena.events),
                       "sources": [{"name": item.label, "clips": item.names} for item in arena.sources],
                       "thresholds": {"fall_warning_ratio": .7, "effort_warning_ratio": .95},
                       "units": {"distance": "m", "angle": "rad", "torque": "N m", "force": "N", "timing": "ms"}})
