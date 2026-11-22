"""Pacing a stage against wall time: pause, playback speed, single steps. Shared by every front end."""

from __future__ import annotations

import time

from policy_arena.core.stage import Stage

SPEEDS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
MAX_WALL_STEP = 0.1  # longer frame gaps (window dragged, machine busy) are not caught up
STEP_BUDGET = 0.05  # seconds of stepping per frame before the backlog is dropped


class Clock:
    def __init__(self, stage: Stage, speeds: tuple[float, ...] = SPEEDS, speed: float = 1.0):
        self.stage = stage
        self.speeds = tuple(speeds)
        self.speed = speed
        self.paused = False
        self.pending = 0  # single steps requested while paused
        self._acc = 0.0

    def toggle(self) -> None:
        self.paused = not self.paused

    def request_step(self) -> None:
        """Pause and queue one step (one base period)."""
        self.paused = True
        self.pending += 1

    def change_speed(self, d: int) -> float:
        """Move ``d`` notches along the speed list (from the nearest notch)."""
        i = min(range(len(self.speeds)), key=lambda k: abs(self.speeds[k] - self.speed))
        self.speed = self.speeds[max(0, min(len(self.speeds) - 1, i + d))]
        return self.speed

    def advance(self, wall: float) -> float:
        """Step the stage for ``wall`` seconds of real time; returns the simulated time that passed."""
        st = self.stage
        dt = st.dt
        if not self.paused:
            self._acc += min(wall, MAX_WALL_STEP) * self.speed
            steps = int(self._acc / dt)
            self._acc -= steps * dt
        else:
            self._acc = 0.0
            steps = min(self.pending, 1)
            self.pending -= steps
        started, simulated = time.perf_counter(), 0.0
        for _ in range(steps):
            before = st.time
            st.step()
            simulated += max(0.0, st.time - before)
            if time.perf_counter() - started > STEP_BUDGET:  # cannot keep up: drop the backlog instead of spiralling
                self._acc = 0.0
                break
        return simulated


class RateMeter:
    """Frames per second and real-time factor, averaged over ``window`` seconds."""

    def __init__(self, window: float = 0.5):
        self.window = window
        self.fps = 0.0
        self.realtime = 0.0
        self._frames, self._sim, self._since = 0, 0.0, time.perf_counter()

    def tick(self, simulated: float, now: float | None = None) -> bool:
        """Count a frame; returns True when the averages were refreshed."""
        now = time.perf_counter() if now is None else now
        self._frames += 1
        self._sim += simulated
        if now - self._since < self.window:
            return False
        span = now - self._since
        self.fps, self.realtime = self._frames / span, self._sim / span
        self._frames, self._sim, self._since = 0, 0.0, now
        return True
