"""PlayStage: the show's live tracking (one policy following the camera through x2ultra) plus the wall game and the
pose capture, stepped after every control step.

The robot only follows the person during a round (the session's ``button`` trigger): a game or a capture starts one
(the robot back on its stand at the centre, entering the stream when it sees the person) and ends it. Between rounds
it stands still."""

from __future__ import annotations

from policy_arena.play.game import Capture, Game
from policy_arena.play.holes import HoleStore
from policy_arena.play.silhouette import Silhouette
from policy_arena.show.stage import ShowStage, ShowStageCfg


class PlayStage(ShowStage):
    log_tag = "play"

    def __init__(self, cfg: ShowStageCfg, holes: HoleStore, bridge=None):
        super().__init__(cfg, bridge)
        self.holes = holes
        self.silhouette: Silhouette | None = None
        self.game = Game(self)
        self.capture = Capture(self)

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
        s.start(source)

    def end_round(self, reason: str) -> None:
        """Stop following: the robot goes back to its stand and waits for the next round."""
        s = self.session
        if s is not None and s.round == "running":
            s.stop(reason)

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
        return s is not None and s.round == "running" and s.mode == "live" and not s.lost

    # ------------------------------------------------------------------ steps

    def step(self) -> None:
        with self.lock:
            super().step()
            a = self.agent
            if a is None or self.silhouette is None or a.error:
                return
            self.capture.tick()
            self.game.tick(a.control_dt)
