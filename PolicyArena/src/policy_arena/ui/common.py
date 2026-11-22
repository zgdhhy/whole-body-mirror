"""Agent state and score helpers shared by the policy front ends (native window, dashboard telemetry)."""

from __future__ import annotations

from policy_arena.agent import Agent

STATE_COLORS = {"tracking": (130, 220, 130), "fell": (255, 110, 100), "done": (150, 200, 255), "error": (255, 110, 100), "idle": (150, 150, 150)}


def agent_state(a: Agent) -> tuple[str, str]:
    """(state key, label)."""
    if a.error:
        return "error", "ERROR"
    if a.ref is None or a.metrics is None:
        return "idle", "idle"
    if a.metrics.fell_at is not None:
        return "fell", f"FELL {a.metrics.fell_at:.1f}s"
    if a.done:
        return "done", "done"
    return "tracking", "tracking"


def recent_reward(a: Agent, seconds: float = 1.0) -> float:
    if a.metrics is None or not a.metrics.hist["reward"]:
        return float("nan")
    h = list(a.metrics.hist["reward"])[-max(1, int(seconds / a.control_dt)):]
    return sum(h) / len(h)


def agent_row(a: Agent) -> dict:
    key, label = agent_state(a)
    m = a.metrics
    return {
        "name": a.name,
        "kind": a.kind,
        "robot": a.robot.name,
        "state": key,
        "state_label": label,
        "reward_1s": recent_reward(a),
        "mean_reward": m.mean_reward if m else float("nan"),
        "normalized_return": m.normalized_return if m else float("nan"),
        "body_err_cm": 100 * m.mean("body_pos_err") if m and m.steps else float("nan"),
        "anchor_err_cm": 100 * m.last_errors.get("anchor_pos_err", float("nan")) if m and m.steps else float("nan"),
        "error": a.error,
    }
