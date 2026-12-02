"""Play reference motions on robot models: kinematic replay, no policy needed.

Give robots with --robot (a directory with robot.yaml, a robot.yaml or an MJCF; PATH:VARIANT for a variant) and
motions with --motions (clip files or directories). Without --robot the robot.yaml above the motions is used
(``assets/<robot>/motions/...``).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

import tyro

from policy_arena.replay.stage import ReplayCfg, ReplayStage, robot_for_motions


def build_stage(robots: list[str], motions: list[str], cfg: ReplayCfg, clip: str | int | None = None) -> ReplayStage:
    """Robots first (or the robot found above the first motion path), then motion sources, then one clip selection."""
    st = ReplayStage(cfg)
    for r in robots:
        st.add_robot(r)
    if not robots and motions:
        found = robot_for_motions(motions[0])
        if found is not None:
            st.log(f"no --robot given: using {found} (found above the motions)")
            st.add_robot(found)
    for m in motions:
        st.sources.append(st.open_motions(m))
        st.log(f"motion source '{st.sources[-1].label}': {len(st.sources[-1])} clip(s)")
    if st.sources:
        if isinstance(clip, str):
            if not st.select_name(clip):
                raise SystemExit(f"clip {clip!r} not found")
        else:
            st.select(0, clip or 0)
    return st


@dataclass
class Replay:
    """Play reference motions on robots without a policy (native MuJoCo window or browser), with per-frame checks
    for joint ranges, floor penetration and self collision."""

    motions: list[str] = field(default_factory=list)
    """motion directory / clip file paths"""
    robot: list[str] = field(default_factory=list)
    """robot paths, optionally PATH:VARIANT (default: the robot.yaml above the first motion path)"""
    clip: str | None = None
    """clip to start with (default: the first)"""
    fps: float | None = None
    """playback rate the clips are resampled to (default: each clip at its own rate)"""
    ui: Literal["auto", "native", "web"] = "auto"
    layout: Literal["side", "overlay"] = "side"
    spacing: float = 1.5
    on_end: Literal["loop", "next", "stop"] = "loop"
    port: int = 8080
    host: str = "127.0.0.1"
    """web bind address (default: this machine only); 0.0.0.0 or a LAN address to serve other machines, which can
    then browse and import files on this machine"""
    lang: Literal["zh", "en"] = "zh"
    """web UI language"""
    file_dialog: Literal["auto", "native", "web"] = "auto"
    """web UI import picker: the desktop's dialog (zenity / kdialog, on this machine) or an in-page browser"""
    font_size: int = 0
    """native window panel font size (0: from the desktop's dpi)"""

    def run(self) -> None:
        cfg = ReplayCfg(layout=self.layout, spacing=self.spacing, on_end=self.on_end, fps=self.fps)
        st = build_stage(self.robot, self.motions, cfg, self.clip)
        ui = self.ui
        if ui == "auto":
            ui = "native" if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) else "web"
        if ui == "native":
            if not st.actors:
                raise SystemExit("the native viewer needs a robot: give --robot, or motions below a directory with "
                                 "robot.yaml (use --ui web to add them at runtime)")
            from policy_arena.replay.native import ReplayViewer

            ReplayViewer(st, font_size=self.font_size).run()
        else:
            from policy_arena.replay.web import ReplayWeb

            ReplayWeb(st, host=self.host, port=self.port, lang=self.lang, file_dialog=self.file_dialog).run()


def main() -> None:
    tyro.cli(Replay, description=__doc__).run()


if __name__ == "__main__":
    main()
