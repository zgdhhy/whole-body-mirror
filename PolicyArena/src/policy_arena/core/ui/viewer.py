"""Native MuJoCo window (passive viewer) for any stage, with PIL overlay panels.

The base class owns the window, the clock, the camera, the overlay thread and the keys every stage shares
(MuJoCo's viewer already binds every letter and the digit keys, so mostly non-letter keys are used):

  left / right   previous / next clip          PageUp / PageDown  previous / next motion source
  space          pause / resume                down               single step while paused
  Enter          restart the clip              - / =              slower / faster
  Home           camera follow on / off        End                at clip end: loop -> next -> stop
  O              layout side-by-side / overlay

Subclasses add their own panels (``overlay_items`` / ``overlay_extra``) and keys (``handle_key``).
"""

from __future__ import annotations

import collections
import threading
import time
from typing import ClassVar

import mujoco
import mujoco.viewer
import numpy as np

from policy_arena.core.clock import Clock, RateMeter
from policy_arena.core.display import Display
from policy_arena.core.stage import Stage
from policy_arena.core.ui.panels import GREEN, YELLOW, Panels, auto_font_size

KEY_SPACE, KEY_ENTER, KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 32, 257, 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN, KEY_HOME, KEY_END = 266, 267, 268, 269
KEY_MINUS, KEY_EQUAL, KEY_O, KEY_P, KEY_V = 45, 61, 79, 80, 86
FRAME_RATE = 60.0
OVERLAY_RATE = 15.0


def place(img: np.ndarray, vp, corner: str, margin: int):
    """The viewport rectangle for an overlay image in a corner, or None when it does not fit."""
    h, w = img.shape[:2]
    if w + 2 * margin > vp.width or h + 2 * margin > vp.height:
        return None
    left = vp.left + (margin if corner.endswith("left") else vp.width - w - margin)
    bottom = vp.bottom + (vp.height - h - margin if corner.startswith("top") else margin)
    return mujoco.MjrRect(left, bottom, w, h)


def clip_header(stage: Stage) -> list[tuple]:
    """Status rows naming the motion source, the clip and the playback time."""
    src = stage.source
    if src is None:
        return [("Motions", "none loaded")]
    return [
        ("Source", f"{src.label}  [{stage.src_idx + 1}/{len(stage.sources)}]"),
        ("Clip", f"{stage.clip_name}  [{stage.clip_idx + 1}/{len(src)}]"),
        ("Time", f"{stage.time:5.1f} / {stage.duration:.1f} s"),
    ]


class NativeViewer:
    KEY_GRID: ClassVar[list[list[tuple[str, str]]]] = [
        [("<- / ->", "clip"), ("PgUp / PgDn", "motion source"), ("space", "pause"), ("down", "step")],
        [("Enter", "restart"), ("- / =", "speed"), ("Home", "follow cam"), ("End", "at end")],
        [("O", "layout"), ("Tab", "MuJoCo UI")],
    ]

    def __init__(self, stage: Stage, font_size: int = 0, follow: bool = True):
        self.stage = stage
        self.panels = Panels(font_size or auto_font_size())
        self.clock = Clock(stage)
        self.meter = RateMeter()
        self.follow = follow
        self.keys: collections.deque[int] = collections.deque()
        self.display: Display | None = None

    # ------------------------------------------------------------------ keys

    def _on_key(self, key: int) -> None:  # viewer thread: just queue
        self.keys.append(key)

    def handle_key(self, k: int) -> bool:
        """Apply one key (main loop, viewer lock held); False when the key is not bound."""
        st, clock = self.stage, self.clock
        if k == KEY_SPACE:
            clock.toggle()
        elif k == KEY_RIGHT:
            st.next_clip(1)
        elif k == KEY_LEFT:
            st.next_clip(-1)
        elif k == KEY_PAGE_DOWN:
            st.next_source(1)
        elif k == KEY_PAGE_UP:
            st.next_source(-1)
        elif k == KEY_DOWN:
            if clock.paused:
                clock.pending += 1
        elif k == KEY_ENTER:
            st.restart()
        elif k == KEY_MINUS:
            clock.change_speed(-1)
        elif k == KEY_EQUAL:
            clock.change_speed(1)
        elif k == KEY_HOME:
            self.follow = not self.follow
        elif k == KEY_END:
            st.cycle_on_end()
        elif k == KEY_O:
            st.toggle_layout()
        else:
            return False
        return True

    def _handle_keys(self) -> None:
        while self.keys:
            self.handle_key(self.keys.popleft())

    # ------------------------------------------------------------------ overlay

    def status_rows(self) -> list[tuple]:
        st, clock, meter = self.stage, self.clock, self.meter
        return [
            ("Status", "PAUSED" if clock.paused else "RUNNING", YELLOW if clock.paused else GREEN),
            ("Speed", f"{clock.speed:g}x  (real {meter.realtime:.2f}x, {meter.fps:.0f} FPS)"),
            *clip_header(st),
            ("Layout", f"{st.cfg.layout}, at end: {st.cfg.on_end}"),
        ]

    def overlay_items(self) -> list[tuple[str, np.ndarray, str]]:
        """(name, image, corner) panels placed in the viewport corners (stage lock held)."""
        return [("status", self.panels.rows(self.status_rows()), "top-left"),
                ("keys", self.panels.keys(self.KEY_GRID), "bottom-left")]

    def overlay_extra(self, vp, placed: dict, images: list) -> None:
        """Panels positioned relative to the placed ones; default: actor errors below the status panel."""
        errs = [f"{a.name}: {a.error}" for a in self.stage.actors if a.error]
        top = placed.get("status")
        if not errs or top is None:
            return
        m = self.panels.pad
        img = self.panels.rows([(e[:110], "") for e in errs[:4]])
        if img.shape[1] + 2 * m < vp.width and top.bottom - img.shape[0] - m > vp.bottom:
            images.append((mujoco.MjrRect(vp.left + m, top.bottom - img.shape[0] - m, img.shape[1], img.shape[0]), img))

    def _overlay_images(self, viewer) -> list:
        vp = viewer.viewport
        images, placed = [], {}
        for name, img, corner in self.overlay_items():
            rect = place(img, vp, corner, self.panels.pad)
            if rect is not None:
                images.append((rect, img))
                placed[name] = rect
        self.overlay_extra(vp, placed, images)
        return images

    def _overlay(self, viewer) -> None:
        with self.stage.lock:  # snapshot the panels; the simulation steps under the same lock
            images = self._overlay_images(viewer)
        viewer.set_images(images)
        # The passive viewer only draws overlay images in frames that also carry overlay text.
        viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_TOPLEFT.value, "", ""))

    def _overlay_loop(self, viewer, stop: threading.Event) -> None:
        """set_images / set_texts block until the render thread picks them up (up to 1 s when the window is not
        presented, e.g. on a locked screen), so they run here and never stall the simulation."""
        while not stop.is_set() and viewer.is_running():
            t = time.perf_counter()
            try:
                self._overlay(viewer)
            except Exception as e:  # the window may close mid-call
                if viewer.is_running():
                    print(f"[{self.stage.log_tag}] overlay: {type(e).__name__}: {e}", flush=True)
            stop.wait(max(0.0, 1 / OVERLAY_RATE - (time.perf_counter() - t)))

    # ------------------------------------------------------------------ main loop

    def run(self, duration: float | None = None) -> None:
        """Run until the window is closed (or for ``duration`` seconds)."""
        st = self.stage
        self.display = display = Display(st)
        n = max(1, len(st.actors))
        side = st.cfg.layout == "side"
        with mujoco.viewer.launch_passive(display.model, display.data, key_callback=self._on_key,
                                          show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
                viewer.cam.distance = 3.0 + (0.6 * st.cfg.spacing * (n - 1) if side else 0.0)
                # Straight at the robots' fronts (they face +x; lanes run along y, across the view).
                viewer.cam.azimuth = 180.0
                viewer.cam.elevation = -12.0
                viewer.cam.lookat[:] = display.focus_point()
            stop = threading.Event()
            overlay = threading.Thread(target=self._overlay_loop, args=(viewer, stop), daemon=True)
            overlay.start()
            try:
                self._loop(viewer, duration)
            finally:
                stop.set()
                overlay.join(timeout=2.0)
                self.display = None  # the display model must not outlive the window (crash at interpreter exit)

    def _loop(self, viewer, duration: float | None) -> None:
        st, display = self.stage, self.display
        t_start = last = time.perf_counter()
        while viewer.is_running():
            now = time.perf_counter()
            if duration is not None and now - t_start > duration:
                break
            wall, last = now - last, now
            with viewer.lock():
                self._handle_keys()
            if display.stale():
                print(f"[{st.log_tag}] the set of actors changed; restart the native viewer to see it", flush=True)
                display.version = st.version
            self.meter.tick(self.clock.advance(wall), now)
            with viewer.lock(), st.lock:
                display.sync()
                if self.follow:
                    target = display.focus_point()
                    viewer.cam.lookat[:] = 0.9 * np.asarray(viewer.cam.lookat) + 0.1 * np.array([target[0], target[1], 0.75])
            viewer.sync()
            rest = 1 / FRAME_RATE - (time.perf_counter() - now)
            if rest > 0:
                time.sleep(rest)
