"""The replay stage: robots posed from reference clips, side by side, with seeking (no policy is involved)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from policy_arena.core.robot import find_robot_directory, load_robot, resolve_robot_path
from policy_arena.core.stage import Stage, StageCfg
from policy_arena.replay.puppet import Puppet


@dataclass
class ReplayCfg(StageCfg):
    fps: float | None = None  # playback rate the clips are resampled to; None: each clip at its own rate


def robot_for_motions(path: str | Path) -> Path | None:
    """The robot directory (with robot.yaml) above a motion file or directory, e.g. ``assets/<robot>/motions/...``."""
    p = Path(path).expanduser().resolve()
    return find_robot_directory(p if p.is_dir() else p.parent)


class ReplayStage(Stage):
    log_tag = "replay"
    noun = "robot"

    def __init__(self, cfg: ReplayCfg | None = None):
        super().__init__(cfg or ReplayCfg())

    @property
    def puppets(self) -> list[Puppet]:
        return self.actors

    def _describe(self, actor: Puppet) -> str:
        return f"robot '{actor.name}'" + (f" ({actor.robot.spec.mjcf})" if actor.robot.spec.mjcf else "")

    def _joined(self, actor: Puppet) -> None:
        """A robot added mid-clip shows the frame at the stage's time (no restart: replay has no metrics)."""
        if actor.ref is not None and actor.error is None:
            actor.seek(round(min(self.time, actor.ref.last * actor.control_dt) / actor.control_dt))

    def add_robot(self, ref: str | Path, name: str | None = None) -> Puppet:
        """A robot path (directory with robot.yaml, robot.yaml, or MJCF), optionally ``PATH:VARIANT``."""
        path, variant = resolve_robot_path(ref)
        if path is None:
            raise ValueError("Give a robot path; ':VARIANT' alone needs one (PATH:VARIANT).")
        return self.add(Puppet(load_robot(path, variant), name, self.cfg.fps))

    def add_motions(self, ref: str | Path, select: bool = True, find_robot: bool = True):
        """Add a motion source; with ``find_robot`` and no robot on stage yet, the robot above the motions (a
        directory with robot.yaml, as in ``assets/<robot>/motions``) is added too."""
        with self.lock:
            src = self.open_motions(ref)  # fail before adding a robot for a path that is not a motion source
            if find_robot and not self.actors:
                robot = robot_for_motions(src.path)
                if robot is not None:
                    self.log(f"no robot given: using {robot} (found above the motions)")
                    self.add_robot(robot)
            self.sources.append(src)
            self.log(f"motion source '{src.label}': {len(src)} clip(s)")
            if select or len(self.sources) == 1:
                self.select(len(self.sources) - 1, 0)
            return src

    # ------------------------------------------------------------------ seeking

    @property
    def duration(self) -> float:
        """Time of the last frame of the current clip (s), the longest over the robots."""
        return max((p.ref.last * p.control_dt for p in self.actors if p.ref is not None), default=0.0)

    def seek(self, t: float) -> None:
        """Jump to time ``t`` (s) of the current clip; every robot shows its frame at that time."""
        with self.lock:
            t = min(max(float(t), 0.0), self.duration)
            for p in self.actors:
                if p.ref is not None and p.error is None:
                    p.done = False
                    p.seek(round(t / p.control_dt))
            self.time = t

    def step_by(self, frames: int) -> None:
        """Move ``frames`` base periods forward (negative: back)."""
        with self.lock:
            dt = self.dt
            self.seek((round(self.time / dt) + frames) * dt)

    def set_fps(self, fps: float | None) -> None:
        """Resample every clip to ``fps`` (None: each clip at its own rate) and reload the current clip at the same time."""
        with self.lock:
            t = self.time
            self.cfg.fps = float(fps) if fps else None
            for p in self.actors:
                p.fps = self.cfg.fps
            if self.sources:
                self.select()
                self.seek(t)

    def problem_at(self, direction: int, check: str | None = None) -> float | None:
        """Start time of the next (``direction`` 1) or previous (-1) problem segment of any robot, or None."""
        t0 = self.time
        times = []
        for p in self.actors:
            if p.check is None or not p.visible or p.error:
                continue
            for seg in p.check.segments(limit=10_000):
                if check is None or seg["check"] == check:
                    times.append(seg["start"] * p.control_dt)
        eps = 0.5 * self.dt
        if direction > 0:
            later = [t for t in times if t > t0 + eps]
            return min(later) if later else None
        earlier = [t for t in times if t < t0 - eps]
        return max(earlier) if earlier else None

    def frame_rows(self) -> list[dict]:
        """Per robot: name, frame, frame count and the checks of the frame on screen (see core/diagnostics.py)."""
        rows = []
        for p in self.actors:
            row = {"id": p.id, "name": p.name, "robot": p.robot.name, "visible": p.visible, "error": p.error,
                   "frame": p.frame if p.ref is not None else None, "frames": p.ref.T if p.ref is not None else 0,
                   "fps": p.ref.fps if p.ref is not None else None, "color": p.color}
            check = p.frame_check()
            if check is not None:
                row.update(check)
                row["clip"] = p.check.summary()
            rows.append(row)
        return rows
