"""The show split into a compute end and a sim end (F3): ``SplitShowStage`` is ``ShowStage`` with the physics
behind ``Command`` / ``RobotState`` (policy_arena/split.py).

A control step is two halves around the sim end's physics:

* ``begin_step``: the stage clock, ``session.tick`` / ``produce`` and the policy (``Agent.act``) -> a ``Command``;
* ``end_step(state)``: the state into the agent's mirror, then ``Agent.settle`` (metrics, the next observation) and
  ``session.after_step`` (the fall check).

Resets of the robot (``reset_to_stand``: the stand, a respawn, an error) write the mirror like before; the next
command carries the mirrored state as ``reset`` so the sim end does the same. ``step`` runs both halves with an
in-process ``SimWorld`` in lockstep: the result is bit for bit ``ShowStage``'s (tests/test_split.py). The ROS nodes
(F3-b) put a network between the halves.
"""

from __future__ import annotations

import traceback

from policy_arena.agent import Agent
from policy_arena.show.stage import ShowStage, ShowStageCfg
from policy_arena.split import Actuation, Command, RobotState, SimWorld, check_layout, mirror


class SplitShowStage(ShowStage):
    def __init__(self, cfg: ShowStageCfg | None = None, bridge=None):
        super().__init__(cfg, bridge)
        self.sim: SimWorld | None = None  # the in-process sim end (step); None when the sim end is remote
        self.actuation: Actuation | None = None
        self._seq = 0
        self._sent: tuple[str, int] | None = None  # (agent id, episode) of the last state sent as a reset
        self._pending: int | None = None  # seq of the command whose state end_step expects
        self._acted = False  # that command carried targets (settle after its physics)
        self._fall_before = None

    def connect(self, agent: Agent) -> SimWorld | None:
        """The handshake with the sim end for a new agent (start, policy switch): here an in-process SimWorld."""
        return SimWorld(agent.robot, self.actuation)

    def _install(self, agent: Agent) -> Agent:
        check_layout(agent.robot)
        self.actuation = Actuation.of(agent)
        self.sim = self.connect(agent)
        self._sent, self._pending = None, None
        return super()._install(agent)

    # ------------------------------------------------------------------ the two halves

    def begin_step(self) -> Command:
        """The policy half of a control step (ShowStage.step up to the physics)."""
        with self.lock:
            a, s = self.agent, self.session
            target = None
            self._pending, self._acted = None, False
            if a is not None and s is not None:
                self.time += a.control_dt
                if not a.error:
                    try:
                        s.tick()
                        if not s.frozen:
                            s.produce()
                            self._fall_before = a.metrics.fell_at if a.metrics else None
                            target = a.act()
                            self._acted = target is not None
                            self._pending = self._seq + 1
                    except Exception as e:
                        target, self._pending, self._acted = None, None, False
                        self._failed(a, s, e)
            return self._command(target)

    def _command(self, target) -> Command:
        a = self.agent
        reset = None
        if a is not None and (a.id, a.episode) != self._sent:  # reset since the last command: the sim end follows
            reset = RobotState.read(a.robot, a.data)
            self._sent = (a.id, a.episode)
        self._seq += 1
        return Command(self._seq, target, reset)

    def end_step(self, state: RobotState | None) -> None:
        """The state after the physics into the mirror, then the rest of ShowStage.step."""
        with self.lock:
            a, s = self.agent, self.session
            if a is None or s is None or state is None:
                return
            if (a.id, a.episode) != self._sent:  # reset in between (a page command): the next command carries it
                self._pending = None
                return
            mirror(a.robot, a.data, state)
            if self._pending is None or state.seq != self._pending:
                return
            self._pending = None
            try:
                if self._acted:
                    a.settle()
                if a.metrics and self._fall_before is None and a.metrics.fell_at is not None:  # as Arena._step_actor
                    self.log(f"{a.name}: fall threshold exceeded at {a.metrics.fell_at:.2f}s in {self.clip_name}", "warning")
                if a.done:
                    self.record_episode(a, "fell" if a.metrics and a.metrics.fell_at is not None else "completed")
                s.after_step()
            except Exception as e:
                self._failed(a, s, e)

    def _failed(self, a: Agent, s, e: Exception) -> None:
        traceback.print_exc()
        self.log(f"{a.name}: {type(e).__name__}: {e}", "error")
        try:
            s.reset_to_stand("error")
        except Exception as again:
            a.error, a.done = f"{type(again).__name__}: {again}", True

    def step(self) -> None:
        """One control step in lockstep with the in-process sim end."""
        with self.lock:
            cmd = self.begin_step()
            self.end_step(self.sim.apply(cmd) if self.sim is not None else None)
