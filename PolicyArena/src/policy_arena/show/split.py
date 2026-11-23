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

import threading
import time
import traceback
from collections import deque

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
        self._reset: RobotState | None = None  # that state, resent until the sim end's state shows it applied
        self._reset_id = 0
        self._pending: int | None = None  # seq of the command whose state end_step expects
        self._acted = False  # that command carried targets (settle after its physics)
        self._fall_before = None
        self.held = 0  # states whose command the sim end did not get in time (it held the previous target)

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

    def begin_step(self, tick: int = -1) -> Command:
        """The policy half of a control step (ShowStage.step up to the physics). ``tick``: the state it answers."""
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
                    except Exception as e:  # noqa: BLE001  any policy error: back to the stand
                        target, self._pending, self._acted = None, None, False
                        self._failed(a, s, e)
            return self._command(target, tick)

    def _command(self, target, tick: int) -> Command:
        a = self.agent
        if a is not None and (a.id, a.episode) != self._sent:  # reset since the last command: the sim end follows
            self._reset = RobotState.read(a.robot, a.data)
            self._reset_id += 1
            self._sent = (a.id, a.episode)
        self._seq += 1
        return Command(self._seq, target, self._reset, self._reset_id, tick)

    def end_step(self, state: RobotState | None) -> None:
        """The state after the physics into the mirror, then the rest of ShowStage.step."""
        with self.lock:
            a, s = self.agent, self.session
            if a is None or s is None or state is None:
                return
            if (a.id, a.episode) != self._sent:  # reset in between (a page command): the next command carries it
                self._pending = None
                return
            if state.reset_id != self._reset_id:  # the reset was not applied yet: resend it
                self._pending = None
                return
            self._reset = None
            mirror(a.robot, a.data, state)
            if self._pending is None:
                return
            self.held += state.seq != self._pending
            self._pending = None
            try:
                if self._acted:
                    a.settle()
                if a.metrics and self._fall_before is None and a.metrics.fell_at is not None:  # as Arena._step_actor
                    self.log(f"{a.name}: fall threshold exceeded at {a.metrics.fell_at:.2f}s in {self.clip_name}", "warning")
                if a.done:
                    self.record_episode(a, "fell" if a.metrics and a.metrics.fell_at is not None else "completed")
                s.after_step()
            except Exception as e:  # noqa: BLE001  as above
                self._failed(a, s, e)

    def _failed(self, a: Agent, s, e: Exception) -> None:
        traceback.print_exc()
        self.log(f"{a.name}: {type(e).__name__}: {e}", "error")
        try:
            s.reset_to_stand("error")
        except Exception as again:  # noqa: BLE001  no stand either: the agent stops
            a.error, a.done = f"{type(again).__name__}: {again}", True

    def step(self) -> None:
        """One control step in lockstep with the in-process sim end."""
        with self.lock:
            cmd = self.begin_step()
            self.end_step(self.sim.apply(cmd) if self.sim is not None else None)


class RemoteShowStage(SplitShowStage):
    """The compute end's stage: the sim end is remote (``ComputeEnd`` connects and steps it)."""

    def __init__(self, cfg: ShowStageCfg | None = None, bridge=None):
        super().__init__(cfg, bridge)
        self.connected = False  # the sim end runs this agent (the handshake went through)

    def connect(self, agent: Agent) -> None:
        self.connected = False

    def step(self) -> None:
        raise RuntimeError("the sim end steps this stage (ComputeEnd)")


class ComputeEnd:
    """The compute end without a transport: every state of the sim end is answered with a command.

    ``submit`` (the transport's thread) keeps the newest state only; ``run`` (its own thread) handles it. States
    of another session than ours (the first one, a sim end that restarted or gave us up for lost, a policy switch)
    start a handshake: ``connect(Actuation) -> (session, tick)`` (blocking; raises when the sim end refuses or is
    away). States the sim end sent before it took the handshake (ticks up to ``tick``, still in flight) are dropped.
    After a lost connection the round ends and the robot starts again from the stand at the origin.
    """

    def __init__(self, stage: RemoteShowStage, send, connect, lost_s: float = 0.5, retry_s: float = 1.0,
                 now=time.monotonic):
        self.stage, self.send, self.connect = stage, send, connect  # send(Command)
        self.lost_s, self.retry_s, self.now = lost_s, retry_s, now
        self.session = 0
        self.heard: float | None = None  # wall clock of the last state
        self.error = ""  # why the last handshake failed
        self.steps = 0
        self.missed = 0  # states that were replaced by a newer one before they were handled
        self.lost = 0  # connections lost
        self.step_ms: deque[float] = deque(maxlen=500)  # a state in -> its command out
        self.on_step = None  # called between the halves: after the previous step's settle, before the next policy run
        self.state: RobotState | None = None  # the state handled last
        self._stale = (0, 0)  # ticks of states sent before the handshake (in flight while it ran)
        self._paused = False
        self._cond = threading.Condition()
        self._inbox: tuple[RobotState, float] | None = None
        self._closed = False

    @property
    def status(self) -> str:
        """``connecting`` | ``connected`` | ``paused`` | ``lost`` (no states for ``lost_s``)."""
        if self.heard is None:
            return "connecting"
        if self.now() - self.heard > self.lost_s:
            return "lost"
        if not (self.session and self.stage.connected):
            return "connecting"
        return "paused" if self._paused else "connected"

    def submit(self, state: RobotState) -> None:
        with self._cond:
            self.missed += self._inbox is not None
            self._inbox = (state, time.perf_counter())
            self.heard = self.now()
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def run(self) -> None:
        while True:
            with self._cond:
                while self._inbox is None and not self._closed:
                    self._cond.wait()
                if self._closed:
                    return
                (state, arrived), self._inbox = self._inbox, None
            self.handle(state, arrived)

    def handle(self, state: RobotState, arrived: float | None = None) -> None:
        stage = self.stage
        if state.session != self.session and self._stale[0] <= state.tick <= self._stale[1]:
            return
        self._paused = state.paused
        self.state = state
        if not stage.connected or not self.session or state.session != self.session:
            self._handshake(state.tick)
            return
        if state.paused:
            return
        with stage.lock:
            if not stage.connected:  # a policy switch came in between
                return
            stage.end_step(state)
            if self.on_step is not None and self.steps:
                self.on_step(self)
            cmd = stage.begin_step(state.tick)
        cmd.session = self.session
        self.send(cmd)
        self.steps += 1
        if arrived is not None:
            self.step_ms.append((time.perf_counter() - arrived) * 1000)

    def _handshake(self, tick: int) -> None:
        stage = self.stage
        with stage.lock:
            act, again = stage.actuation, bool(self.session) and stage.connected
        if act is None:
            return
        try:
            session, granted = self.connect(act)
        except Exception as e:  # noqa: BLE001  whatever the transport raises: reported, then retried
            if str(e) != self.error:
                self.error = str(e) or type(e).__name__
                stage.log(f"the sim end refused the connection: {self.error}", "error")
            with self._cond:
                self._cond.wait_for(lambda: self._closed, self.retry_s)
            return
        with stage.lock:
            if stage.actuation is not act:
                return  # another policy meanwhile: connect again
            stage.connected = True
            self.session, self.error, self._stale = session, "", (tick, granted)
            if again:  # the sim end restarted or lost us: its robot waits at the origin, start over there
                self.lost += 1
                stage.log("the sim end was lost and is back: the robot starts again from the origin", "warning")
                if stage.session is not None:
                    stage.session.stop("disconnected")
                stage.recenter()
            else:
                stage.log(f"connected to the sim end ({act.robot}, {act.control} control)", "info")
            stage._sent = None  # its robot must be put where ours is
