"""A stage: actors (robots) shown side by side, the motion sources they play and the shared clock.

UI-agnostic and policy-free. The policy arena (``policy_arena.arena``) and the motion replay
(``policy_arena.replay``) are stages; the native viewer, the web scene and the display model work on any stage.

An *actor* is anything with this interface (duck-typed)::

    id, name, kind               identity; ``kind`` is shown in logs ("onnx", "plugin", "replay", ...)
    robot, data                  the robot model and the MjData whose qpos is drawn
    color, visible               drawing
    ghost                        True: also draw the reference pose as a translucent ghost
    ghost_shift                  optional (x, y) display offset of the ghost (None: drawn where the reference is)
    ref, ref_index               the current RefTrack (or None) and the reference frame at the actor's time
    error, done                  set when the clip cannot be played / when the actor has finished it
    control_dt, time             the actor's period and clock (s)
    clip_rate(clip) -> float     the rate (Hz) the clip is mapped at for this actor
    set_clip(clip, ref=...)      take a clip (``ref``: a shared precomputed RefTrack, or the error building it)
    invalidate_clip(message)     drop the clip after an error
    reset()                      restart the clip from its first frame
    step()                       advance by one period
"""

from __future__ import annotations

import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from policy_arena.core.motion import MotionSource
from policy_arena.core.reference import RefTrack

PALETTE = [(0.85, 0.45, 0.20), (0.20, 0.65, 0.35), (0.65, 0.30, 0.75), (0.85, 0.75, 0.15), (0.20, 0.70, 0.80), (0.90, 0.35, 0.45)]


@dataclass
class StageCfg:
    layout: str = "side"  # side (actors in parallel lanes) | overlay (all at the same spot)
    spacing: float = 1.5  # lane distance for the side layout (m)
    on_end: str = "loop"  # what to do when every actor has finished the clip: loop | next | stop


class Stage:
    log_tag = "stage"  # prefix of console log lines
    noun = "actor"  # how log lines call an actor

    def __init__(self, cfg: StageCfg | None = None):
        self.cfg = cfg or StageCfg()
        self.actors: list = []
        self.sources: list[MotionSource] = []
        self.src_idx = 0
        self.clip_idx = 0
        self.time = 0.0
        self.lock = threading.RLock()
        self.version = 0  # bumped whenever the set of actors changes (front ends rebuild their scene)
        self.messages: list[str] = []
        self.events: list[dict] = []
        self._refs: dict = {}  # RefTracks of the current clip, shared between actors on the same robot and rate

    # ------------------------------------------------------------------ hooks for subclasses

    def _leaving(self, actor, reason: str) -> None:
        """Called before an actor's current run is discarded (restart, clip change, removal, error, end)."""

    def _step_actor(self, actor) -> None:
        """One period of one actor (subclasses wrap this for bookkeeping)."""
        actor.step()

    def _joined(self, actor) -> None:
        """An actor was added after the clip had started (its clip is loaded, at its first frame). Default (policy
        arena): restart the clip for everyone, so that all start together and their metrics stay comparable. The
        stage must not be left with an actor behind its clock: ``step`` would run the gap in one call."""
        self.log(f"'{actor.name}' joined at {self.time:.2f} s: restarting '{self.clip_name}' for every {self.noun}")
        self.restart()

    # ------------------------------------------------------------------ logging

    def log(self, msg: str, kind: str = "info") -> None:
        print(f"[{self.log_tag}] {msg}", flush=True)
        self.messages = (self.messages + [msg])[-20:]
        self.events = (self.events + [{"timestamp": time.time(), "kind": kind, "message": msg}])[-100:]

    # ------------------------------------------------------------------ actors

    def add(self, actor):
        """Add an actor: give it a colour and a unique name and load the current clip into it."""
        with self.lock:
            used = {a.color for a in self.actors}
            actor.color = next((c for c in PALETTE if c not in used), PALETTE[len(self.actors) % len(PALETTE)])
            names = {a.name for a in self.actors}
            base, k = actor.name, 2
            while actor.name in names:
                actor.name = f"{base}#{k}"
                k += 1
            self.actors.append(actor)
            self.version += 1
            if self.sources:
                self._load_clip_into(actor)
            self.log(f"added {self._describe(actor)}")
            if self.sources and self.time > 0 and actor.ref is not None and not actor.done:
                self._joined(actor)
            return actor

    def _describe(self, actor) -> str:
        return f"{actor.kind} {self.noun} '{actor.name}' on robot '{actor.robot.name}'"

    def remove(self, i: int) -> None:
        with self.lock:
            a = self.actors[i]
            self._leaving(a, "removed")
            self.actors.pop(i)
            self.version += 1
            self.log(f"removed '{a.name}'")

    def actor(self, actor_id: str):
        for a in self.actors:
            if a.id == actor_id:
                return a
        raise ValueError("Actor no longer exists. Refresh the selection.")

    # ------------------------------------------------------------------ motion sources

    def open_motions(self, ref: str | Path) -> MotionSource:
        """Open an explicit motion file or directory without adding it to the stage."""
        return MotionSource(ref)

    def add_motions(self, ref: str | Path, select: bool = True) -> MotionSource:
        """``ref``: a directory or clip file path. ``select=False`` only appends the
        source (the first source is still selected, so that actors get a clip)."""
        src = self.open_motions(ref)
        with self.lock:
            self.sources.append(src)
            self.log(f"motion source '{src.label}': {len(src)} clip(s)")
            if select or len(self.sources) == 1:
                self.select(len(self.sources) - 1, 0)
        return src

    @property
    def source(self) -> MotionSource | None:
        return self.sources[self.src_idx] if self.sources else None

    @property
    def clip_name(self) -> str:
        return self.source.names[self.clip_idx] if self.source else ""

    # ------------------------------------------------------------------ clip selection

    def _load_clip_into(self, actor) -> None:
        src = self.source
        try:
            clip = src.clip(self.clip_idx, actor.robot.root_body)
            rate = actor.clip_rate(clip)
            # Actors on the same robot at the same rate share one RefTrack (its FK is the expensive part).
            key = (src.files[self.clip_idx], actor.robot.root_body, id(actor.robot), round(rate, 6))
            if key not in self._refs:
                try:
                    self._refs[key] = RefTrack(clip, actor.robot, rate)
                except ValueError as e:
                    self._refs[key] = e
                else:
                    if self._refs[key].warning:
                        self.log(self._refs[key].warning, "warning")
            actor.set_clip(clip, ref=self._refs[key])
        except Exception as e:  # keep the stage alive on a broken clip / actor
            actor.invalidate_clip(f"{type(e).__name__}: {e}")
            traceback.print_exc()
        if actor.error:
            self.log(f"{actor.name}: {actor.error}")

    def select(self, src_idx: int | None = None, clip_idx: int | None = None) -> None:
        with self.lock:
            if not self.sources:
                return
            for a in self.actors:
                self._leaving(a, "clip_changed")
            if src_idx is not None:
                self.src_idx = src_idx % len(self.sources)
            n = len(self.source)
            self.clip_idx = (clip_idx if clip_idx is not None else self.clip_idx) % n
            self._refs = {}
            for a in self.actors:
                self._load_clip_into(a)
            self.time = 0.0

    def select_name(self, name: str) -> bool:
        for si, s in enumerate(self.sources):
            if name in s.names:
                self.select(si, s.index(name))
                return True
        return False

    def next_clip(self, d: int = 1) -> None:
        self.select(None, self.clip_idx + d)

    def next_source(self, d: int = 1) -> None:
        if self.sources:
            self.select(self.src_idx + d, 0)

    def restart(self, retry_errors: bool = True) -> None:
        with self.lock:
            for a in self.actors:
                if a.ref is not None and (retry_errors or a.error is None):
                    self._leaving(a, "restarted")
                    a.reset()
            self.time = 0.0

    # ------------------------------------------------------------------ clock

    @property
    def dt(self) -> float:
        """The base period: the shortest period of the actors that have a clip."""
        dts = [a.control_dt for a in self.actors if a.ref is not None]
        return min(dts) if dts else 0.02

    @property
    def duration(self) -> float:
        """Length of the current clip (s): the longest of the actors' mapped clips."""
        return max((a.ref.T * a.control_dt for a in self.actors if a.ref is not None), default=0.0)

    @property
    def all_done(self) -> bool:
        return all(a.done for a in self.actors)

    def step(self) -> None:
        """Advance the clock by one base period; each actor steps whenever its own clock falls behind."""
        with self.lock:
            if not self.actors or not self.sources:
                return
            if self.all_done:
                if not any(a.ref is not None and a.error is None for a in self.actors):
                    return
                if self.cfg.on_end == "loop":
                    self.restart(retry_errors=False)
                elif self.cfg.on_end == "next":
                    self.next_clip(1)
                return
            self.time += self.dt
            for a in self.actors:
                while not a.done and a.time + 0.5 * a.control_dt <= self.time:
                    try:
                        self._step_actor(a)
                    except Exception as e:
                        a.error, a.done = f"{type(e).__name__}: {e}", True
                        traceback.print_exc()
                        self.log(f"{a.name}: {a.error}")
                        self._leaving(a, "error")
            if self.all_done:  # the clip ended: the clock stays at its end (the last frame is on screen)
                self.time = min(self.time, self.duration)

    # ------------------------------------------------------------------ layout

    def offset(self, i: int) -> tuple[float, float, float]:
        """Display offset of actor i (the physics worlds are separate; this only spreads them out on screen)."""
        if self.cfg.layout == "overlay":
            return (0.0, 0.0, 0.0)
        n = len(self.actors)
        return (0.0, (i - (n - 1) / 2) * self.cfg.spacing, 0.0)

    def toggle_layout(self) -> None:
        self.cfg.layout = "overlay" if self.cfg.layout == "side" else "side"

    def cycle_on_end(self) -> None:
        order = ["loop", "next", "stop"]
        self.cfg.on_end = order[(order.index(self.cfg.on_end) + 1) % len(order)]
