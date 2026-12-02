"""The show stage: one policy agent tracking the live x2motion stream (``ShowSession``) on the arena's machinery
(agents, episodes, fall logging, the web runtime). There are no motion sources and no clips: the stage steps the
session and the agent at the control rate, in real time."""

from __future__ import annotations

import traceback
from dataclasses import dataclass, field
from pathlib import Path

from policy_arena.agent import Agent
from policy_arena.arena import Arena, ArenaCfg
from policy_arena.show.session import ShowCfg, ShowSession


@dataclass
class ShowStageCfg(ArenaCfg):
    show: ShowCfg = field(default_factory=ShowCfg)


def find_policies(roots: list[Path], joint_names: list[str]) -> list[dict]:
    """Policy directories under ``ROOT/*/policies/`` (each package's policies) whose robot can play a stream of
    ``joint_names``: ``{path, name, robot}``, sorted by robot and name. Unloadable or incompatible ones are skipped.
    Robots loaded only for this check are not kept (each is ~1 GB; a switch to one of them loads it again)."""
    from policy_arena.core.reference import IncompatibleClip, map_joints
    from policy_arena.core.robot import _ROBOT_CACHE, load_robot, release_memory
    from policy_arena.policy import load_policy_spec

    found, seen, cached = [], set(), set(_ROBOT_CACHE)
    try:
        for root in roots:
            for d in sorted(Path(root).expanduser().glob("*/policies/*")):
                d = d.resolve()
                if not d.is_dir() or d.name.startswith((".", "_")) or d in seen:
                    continue
                seen.add(d)
                try:
                    spec = load_policy_spec(d)
                    if spec.robot is None:
                        continue
                    robot = load_robot(spec.robot, spec.variant)
                    map_joints(robot, joint_names)
                except (IncompatibleClip, OSError, ValueError, TypeError, KeyError):
                    continue
                found.append({"path": str(d), "name": spec.name, "robot": robot.name})
    finally:
        loaded = [k for k in _ROBOT_CACHE if k not in cached]
        for k in loaded:
            del _ROBOT_CACHE[k]
        if loaded:
            robot = None
            release_memory()
    return sorted(found, key=lambda p: (p["robot"], p["name"]))


class ShowStage(Arena):
    log_tag = "show"

    def __init__(self, cfg: ShowStageCfg | None = None, bridge=None):
        super().__init__(cfg or ShowStageCfg())
        self.bridge = bridge
        self.session: ShowSession | None = None
        self.policy_path: Path | None = None
        self._fall_defaults = (self.cfg.show.fall_height, self.cfg.show.fall_tilt_deg)

    @property
    def agent(self) -> Agent | None:
        return self.actors[0] if self.actors else None

    @property
    def clip_name(self) -> str:
        return "live"

    def start(self, policy: str | Path) -> Agent:
        """Load the policy (on its own robot), put the robot on its stand and wait for the stream."""
        with self.lock:
            if self.actors:
                raise ValueError("the show runs one policy")
            agent = self.add_policy(policy)
            self.policy_path = Path(policy).expanduser().resolve()
            return self._install(agent)

    def load_policy(self, policy: str | Path) -> Agent:
        """Build the agent of a policy without touching the stage (slow: model and robot; no lock needed)."""
        return Agent.from_policy(policy, reset_on_fall=self.cfg.reset_on_fall)

    def switch_policy(self, policy: str | Path, agent: Agent | None = None) -> Agent:
        """Replace the running policy (``agent``: built beforehand by ``load_policy``). The new robot starts on its
        stand and enters the stream again; smoothing and the jitter buffer carry over."""
        agent = agent or self.load_policy(policy)
        with self.lock:
            while self.actors:
                self.remove(0)
            self.session = None
            self.add(agent)
            self.policy_path = Path(policy).expanduser().resolve()
            return self._install(agent)

    def _install(self, agent: Agent) -> Agent:
        cfg = self.cfg.show
        show = agent.robot.spec.extra.get("show") or {}
        cfg.fall_height = float(show.get("fall_height", self._fall_defaults[0]))
        cfg.fall_tilt_deg = float(show.get("fall_tilt_deg", self._fall_defaults[1]))
        self.session = ShowSession(self, agent, self.bridge, cfg)
        self.session.reset_to_stand("start")
        self.log(f"lookahead {self.session.K} frames ({self.session.K * agent.control_dt * 1000:.0f} ms): the robot "
                 "follows the stream this much later")
        return agent

    def step(self) -> None:
        with self.lock:
            a, s = self.agent, self.session
            if a is None or s is None:
                return
            self.time += a.control_dt
            if a.error:
                return
            try:
                s.tick()
                if s.frozen:
                    return
                s.produce()
                self._step_actor(a)
                s.after_step()
            except Exception as e:  # keep the session alive: the robot goes back to the stand
                traceback.print_exc()
                self.log(f"{a.name}: {type(e).__name__}: {e}", "error")
                try:
                    s.reset_to_stand("error")
                except Exception as again:
                    a.error, a.done = f"{type(again).__name__}: {again}", True

    def recenter(self) -> None:
        """Put the robot back on its stand at the centre of the scene, facing forward; it enters the stream again
        from there (with root translation the person's current position becomes the centre)."""
        with self.lock:
            if self.session is not None:
                if self.agent is not None:
                    self.agent.error = None
                self.session.reset_to_stand("recenter", center=True)
                self.log("recentered: the robot is back on its stand at the centre", "info")

    def restart(self, retry_errors: bool = True) -> None:
        with self.lock:
            if self.session is not None:
                if self.agent is not None and retry_errors:
                    self.agent.error = None
                self.session.reset_to_stand("reset")

    def round_start(self) -> bool:
        """The page's start button: a round starts (the robot back on its stand at the origin)."""
        with self.lock:
            if self.session is None or self.session.cfg.trigger == "auto":
                return False
            if self.agent is not None:
                self.agent.error = None
            return self.session.start("button")

    def round_stop(self) -> bool:
        """The page's stop button: the round ends, the robot goes back to its stand and waits."""
        with self.lock:
            return self.session is not None and self.session.stop("button")

    @property
    def duration(self) -> float:
        return 0.0
