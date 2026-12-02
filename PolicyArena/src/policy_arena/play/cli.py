"""Wall game ("墙来了"): walls with a robot-pose-shaped hole come at the simulated X2 Ultra, which follows the player
through a camera (x2motion's real-time retargeting and a tracking policy, as ``arena show``). The robot follows the
player only during a game or a capture (started on the page) and is reset after every wall. Fit through the hole:
the score is how much of the robot went through it. A capture mode records the player's poses to cut new holes.

The pipeline's settings are the show's saved ones (PolicyArena/config/live.yaml, written by the show page's control
panel); the round trigger and length are the game's own. Only the camera, the pose model, the policy and the hole
library are options here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

from policy_arena.show import livecfg
from policy_arena.show.cli import DEFAULT_POLICY, LIVE
from policy_arena.show.recordings import ARENA_ROOT

DEFAULT_HOLES = ARENA_ROOT / "play_holes"


@dataclass
class Play:
    """Wall game: imitate the hole's pose so the robot fits through the coming wall; capture poses for new holes."""

    source: str = "ros"
    """ros[:TOPIC] | webcam:N | video:PATH | replay:NPZ (as arena show)"""
    perception: Literal["mediapipe", "pear"] = LIVE["perception"]
    """x2motion's pose estimation: MediaPipe (CPU) or PEAR (GPU)"""
    policy: str = LIVE["policy"] or str(DEFAULT_POLICY)
    """the tracking policy"""
    holes: str = str(DEFAULT_HOLES)
    """the hole library: one folder per level (easy / normal / hard)"""
    x2u_python: str | None = None
    """x2motion's Python (default: $X2U_PYTHON, else x2motion/.venv-live/bin/python next to this checkout)"""
    host: str = "127.0.0.1"
    """web bind address (0.0.0.0 to reach it from other machines)"""
    port: int = 8080

    def run(self) -> None:
        from policy_arena.play.holes import HoleStore
        from policy_arena.play.stage import PlayStage
        from policy_arena.play.web import PlayWeb
        from policy_arena.show.link import BridgeOptions, BridgeProcess, check_source
        from policy_arena.show.session import ShowCfg
        from policy_arena.show.stage import ShowStageCfg

        try:
            source = check_source(self.source)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        # The show's saved settings (livecfg). Rounds start by the page only (a game or a capture), without a time
        # limit; the standing zone is loaded for the page's overlay (and PEAR follows the person in it).
        values = {**livecfg.load(), "perception": self.perception}
        shared = {key: value for key, value in values.items() if livecfg.BY_KEY[key].scope == "all"}
        options = BridgeOptions(source=source, zone_file="default", contact="image", **livecfg.bridge_kwargs(shared))
        show = ShowCfg(**livecfg.show_kwargs(shared), trigger="button", round_s=0.0)
        holes = HoleStore(Path(self.holes))
        stage = PlayStage(ShowStageCfg(layout="overlay", show=show), holes)
        bridge = BridgeProcess(self.x2u_python, options, on_log=lambda message, kind: stage.log(message, kind))
        stage.bridge = bridge
        stage.start(self.policy)
        bridge.start()
        print(f"[play] holes: {holes.root} ({len(holes.items)})", flush=True)
        try:
            PlayWeb(stage, bridge, host=self.host, port=self.port).run()
        finally:
            bridge.stop()


def main() -> None:
    tyro.cli(Play, description=__doc__).run()


if __name__ == "__main__":
    main()
