"""Wall game ("墙来了"): walls with a robot-pose-shaped hole come at the simulated X2 Ultra, which follows the player
through a camera (x2ultra's real-time retargeting and a tracking policy, as ``arena show``). The robot follows the
player only during a game or a capture (started on the page) and is reset after every wall. Fit through the hole:
the score is how much of the robot went through it. A capture mode records the player's poses to cut new holes.

Everything the show tunes is fixed here to the show's defaults; only the camera, the policy and the hole library
are options.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

from policy_arena.show.cli import DEFAULT_POLICY
from policy_arena.show.recordings import PROJECT_ROOT

DEFAULT_HOLES = PROJECT_ROOT / "play_holes"


@dataclass
class Play:
    """Wall game: imitate the hole's pose so the robot fits through the coming wall; capture poses for new holes."""

    source: str = "ros"
    """ros[:TOPIC] | webcam:N | video:PATH | replay:NPZ (as arena show)"""
    perception: Literal["mediapipe", "pear"] = "pear"
    """x2ultra's pose estimation: MediaPipe (CPU) or PEAR (GPU)"""
    policy: str = str(DEFAULT_POLICY)
    """the tracking policy"""
    holes: str = str(DEFAULT_HOLES)
    """the hole library: one folder per level (easy / normal / hard)"""
    x2u_python: str | None = None
    """x2ultra's Python (default: $X2U_PYTHON, else x2ultra/.venv-live/bin/python next to this checkout)"""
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
        # The show's defaults (show/cli.py). Rounds start by the page only (a game or a capture), without a time
        # limit; the standing zone is loaded for the page's overlay (and PEAR follows the person in it).
        options = BridgeOptions(source=source, perception=self.perception, level="auto", contact="image",
                                zone_file="default")
        show = ShowCfg(smoothing=1.0, lookahead=11, trigger="button", round_s=0.0)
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
