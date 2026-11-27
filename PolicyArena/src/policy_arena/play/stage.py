"""PlayStage: the show's live tracking (one policy following the camera through x2ultra) plus the wall game, the
pose capture and the warm-up (the page's 热身: the robot simply follows the person), stepped after every control step.

The robot only follows the person during a round (the session's ``button`` trigger): a game, a capture or a warm-up
starts one (the robot back on its stand at the centre, entering the stream when it sees the person) and ends it.
Between rounds it stands still. A warm-up runs ``MOCAP_S`` seconds of the stage's clock (it stops with a paused page
too); paused, the robot stops following and the clock holds; resumed, it follows again (from the centre). A game or a
capture started meanwhile takes the round over. (The warm-up is called mocap in the code and on the wire.)"""

from __future__ import annotations

import numpy as np

from policy_arena.core.math_utils import quat_apply_inverse
from policy_arena.play.game import Capture, Game
from policy_arena.play.holes import HoleStore
from policy_arena.play.silhouette import Silhouette
from policy_arena.show.stage import ShowStage, ShowStageCfg
from policy_arena.split import drive

MOCAP_S = 60.0  # a warm-up's length (s)
MOCAP_STATES = ("idle", "running", "paused")
# Knocked back by a shattered wall: thrown at KNOCK_SPEED (m/s) along the wall's travel, KNOCK_UP (m/s) up, tipping
# over backwards at KNOCK_SPIN (rad/s); back on the stand after KNOCK_S.
KNOCK_SPEED = 3.2
KNOCK_UP = 1.6
KNOCK_SPIN = 4.0
KNOCK_S = 2.2


class PlayStage(ShowStage):
    log_tag = "play"

    def __init__(self, cfg: ShowStageCfg, holes: HoleStore, bridge=None):
        super().__init__(cfg, bridge)
        self.holes = holes
        self.silhouette: Silhouette | None = None
        self.game = Game(self)
        self.capture = Capture(self)
        self.mocap_state = "idle"  # the warm-up: idle | running | paused
        self.mocap_left = MOCAP_S  # its clock (s)
        self.mocap_last: str | None = None  # how the last one ended (time | stopped | ...)
        self.mocaps = 0  # warm-ups started (the page's recording key)
        self.knock: dict | None = None  # knocked back by a shattered wall: {until, hold, reason}

    @property
    def mocap(self) -> bool:
        """A warm-up is on (running or paused)."""
        return self.mocap_state != "idle"

    def _install(self, agent):
        agent = super()._install(agent)
        self.silhouette = Silhouette(agent.robot)
        return agent

    # ------------------------------------------------------------------ rounds (stage lock held)

    def begin_round(self, source: str) -> None:
        """Start following the person: the robot back on its stand at the centre, facing forward."""
        s = self.session
        if s is None:
            raise ValueError("策略还没有加载好。")
        if s.round == "running":
            s.stop("restart")
        if self.agent is not None:
            self.agent.error = None
        self.knock = None  # a new round: no longer flying (the session puts the robot back on its stand)
        if source != "mocap" and self.mocap:  # a game or a capture takes the round over
            self._mocap_end("taken over")
        # The warm-up looks at the robot from the front: mirrored, the person's right hand is the robot's left (as in
        # a mirror). A game and a capture look from behind and must not mirror: a hole is cut for the person's own
        # right and left.
        s.set_mirror(source == "mocap")
        s.start(source)

    def end_round(self, reason: str) -> None:
        """Stop following: the robot goes back to its stand and waits for the next round."""
        s = self.session
        if s is not None and s.round == "running":
            s.stop(reason)

    def mocap_start(self) -> None:
        """Start a warm-up (a game or a capture running stops) or resume a paused one."""
        if self.mocap_state == "running":
            return
        if self.mocap_state == "idle":
            if self.game.state == "running":
                self.game.stop()
            if self.capture.state == "recording":
                self.capture.stop()
            self.mocap_left = MOCAP_S
            self.mocap_last = None
            self.mocaps += 1
            self.log(f"warm-up {self.mocaps} started: {MOCAP_S:g} s", "info")
        else:
            self.log("warm-up resumed", "info")
        self.begin_round("mocap")
        self.mocap_state = "running"

    def mocap_pause(self) -> None:
        """Hold a warm-up: the robot stops following, the clock holds."""
        if self.mocap_state != "running":
            return
        self.mocap_state = "paused"
        self.end_round("warm-up paused")
        self.log("warm-up paused", "info")

    def mocap_stop(self, reason: str = "stopped") -> None:
        if self.mocap:
            self.end_round(f"warm-up {reason}")
            self._mocap_end(reason)

    def _mocap_end(self, reason: str) -> None:
        self.mocap_state, self.mocap_last = "idle", reason
        self.mocap_left = MOCAP_S
        self.log(f"warm-up over: {reason}", "info")

    def mocap_snapshot(self) -> dict:
        return {"state": self.mocap_state, "on": self.mocap, "left": round(max(0.0, self.mocap_left), 2), "duration": MOCAP_S,
                "serial": self.mocaps, "last": self.mocap_last}

    def reset_robot(self, reason: str) -> None:
        """Back on the stand at the centre, facing forward; the round goes on (it re-enters the stream)."""
        s = self.session
        if s is not None:
            s.reset_to_stand(reason, center=True)
            self.log(f"{reason}: the robot is back on its stand at the centre", "info")

    @property
    def following(self) -> bool:
        """The robot follows the person right now (a round runs, the stream is live, the person seen)."""
        s = self.session
        return s is not None and s.round == "running" and s.mode == "live" and not s.lost and not self.knocked

    # ------------------------------------------------------------------ knocked by a wall

    @property
    def knocked(self) -> bool:
        return self.knock is not None

    def knock_back(self, push: np.ndarray, reason: str) -> None:
        """A wall that shattered on the robot: the policy is cut off (the joints hold the pose they had), the robot is
        thrown along ``push`` (xy, the wall's travel), a little up and tipping over backwards, and tumbles in the
        physics alone for ``KNOCK_S``; then it is back on its stand at the centre (``reset_robot``)."""
        a = self.agent
        if a is None or self.knocked:
            return
        r, d = a.robot, a.data
        push = np.asarray(push, dtype=np.float64)[:2]
        push = push / (np.linalg.norm(push) or 1.0)
        dof = int(r.model.jnt_dofadr[r.model.body_jntadr[r.root_body_id]])
        qadr = int(r.model.jnt_qposadr[r.model.body_jntadr[r.root_body_id]])
        d.qvel[dof:dof + 3] = [KNOCK_SPEED * push[0], KNOCK_SPEED * push[1], KNOCK_UP]
        spin_world = KNOCK_SPIN * np.cross([0.0, 0.0, 1.0], [push[0], push[1], 0.0])  # the top goes along the push
        d.qvel[dof + 3:dof + 6] = quat_apply_inverse(d.qpos[qadr + 3:qadr + 7], spin_world)  # a free joint's: body frame
        self.knock = {"until": self.time + KNOCK_S, "hold": d.qpos[a.qadr].copy(), "reason": reason}
        self.log(f"{reason}: the robot is knocked back", "warning")

    def _knock_step(self) -> None:
        """A control step without the policy: the physics alone, the joints held."""
        a = self.agent
        drive(a.robot.model, a.data, a, self.knock["hold"])
        self.time += a.control_dt
        if self.time >= self.knock["until"]:
            self.knock = None
            self.reset_robot("knocked back")

    # ------------------------------------------------------------------ steps

    def step(self) -> None:
        with self.lock:
            if self.knocked and self.agent is not None:
                self._knock_step()
            else:
                super().step()
            a = self.agent
            if a is None or self.silhouette is None or a.error:
                return
            self.capture.tick()
            self.game.tick(a.control_dt)
            if self.mocap_state == "running":
                self.mocap_left -= a.control_dt
                if self.mocap_left <= 0:
                    self.mocap_stop("time")
