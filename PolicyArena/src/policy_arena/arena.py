"""The policy arena: policy agents tracking reference clips on a shared stage. UI-agnostic; both front ends drive it.

Actors, motion sources, clip selection, the clock and the layout come from ``policy_arena.core.stage``; this adds
policies, fall handling and the record of finished episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from policy_arena.agent import Agent
from policy_arena.core.robot import resolve_robot_path
from policy_arena.core.stage import Stage, StageCfg
from policy_arena.metrics import FallCfg


@dataclass
class ArenaCfg(StageCfg):
    reset_on_fall: bool = False
    fall_height: float | None = None  # overrides the robot's metrics.fall_height
    fall_tilt: float | None = None


class Arena(Stage):
    log_tag = "arena"
    noun = "agent"

    def __init__(self, cfg: ArenaCfg | None = None):
        super().__init__(cfg or ArenaCfg())
        self.episodes: list[dict] = []
        self._recorded_episodes: dict[str, int] = {}

    @property
    def agents(self) -> list[Agent]:
        return self.actors

    # ------------------------------------------------------------------ episodes

    def record_episode(self, agent: Agent, reason: str) -> None:
        """Retain exact end-of-episode scores before a reset replaces the metrics."""
        if not agent.metrics or not agent.metrics.steps or self._recorded_episodes.get(agent.id) == agent.episode:
            return
        self._recorded_episodes[agent.id] = agent.episode
        self.episodes.append({"agent_id": agent.id, "agent": agent.name, "episode": agent.episode,
                              "clip": self.clip_name, "source": self.source.label if self.source else "",
                              "reason": reason, **agent.metrics.summary()})
        self.episodes = self.episodes[-100:]

    def _leaving(self, agent: Agent, reason: str) -> None:
        self.record_episode(agent, reason)

    def _step_actor(self, a: Agent) -> None:
        previous_fall = a.metrics.fell_at if a.metrics else None
        a.step()
        if a.metrics and previous_fall is None and a.metrics.fell_at is not None:
            self.log(f"{a.name}: fall threshold exceeded at {a.metrics.fell_at:.2f}s in {self.clip_name}", "warning")
        if a.done:
            self.record_episode(a, "fell" if a.metrics and a.metrics.fell_at is not None else "completed")

    # ------------------------------------------------------------------ agents

    def _fall(self, agent: Agent) -> FallCfg:
        h, t = self.cfg.fall_height, self.cfg.fall_tilt
        return FallCfg(agent.fall.height if h is None else h, agent.fall.tilt if t is None else t)

    def add(self, agent: Agent) -> Agent:
        agent.fall = self._fall(agent)
        return super().add(agent)

    def add_policy(self, ref: str | Path, robot: str | Path | None = None, name: str | None = None) -> Agent:
        """Load a policy from a filesystem path with an optional robot path or :variant override."""
        run, variant = resolve_robot_path(robot) if robot else (None, None)
        a = Agent.from_policy(ref, robot=run, variant=variant, reset_on_fall=self.cfg.reset_on_fall)
        if name:
            a.name = name
        return self.add(a)

    def remove(self, i: int) -> None:
        with self.lock:
            agent_id = self.actors[i].id
            super().remove(i)
            self._recorded_episodes.pop(agent_id, None)

    remove_agent = remove
