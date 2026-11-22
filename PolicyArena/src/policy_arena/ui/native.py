"""Native MuJoCo window for the policy arena: the shared viewer (core/ui/viewer.py) plus agent scores and plots.

Keys beyond the shared ones (see core/ui/viewer.py):

  P              reward plots                  V                  reference ghost
"""

from __future__ import annotations

from typing import ClassVar

import mujoco

from policy_arena.arena import Arena
from policy_arena.core.ui.panels import fmt, rgb255
from policy_arena.core.ui.viewer import (  # noqa: F401  (key codes re-exported for scripts driving the window)
    KEY_DOWN,
    KEY_END,
    KEY_ENTER,
    KEY_EQUAL,
    KEY_HOME,
    KEY_LEFT,
    KEY_MINUS,
    KEY_O,
    KEY_P,
    KEY_PAGE_DOWN,
    KEY_PAGE_UP,
    KEY_RIGHT,
    KEY_SPACE,
    KEY_V,
    NativeViewer,
)
from policy_arena.ui.common import STATE_COLORS, agent_row

PLOT_TITLES = {"reward": "reward (fraction of max)", "body_pos": "body position term", "anchor_pos": "anchor position term"}


class NativeUI(NativeViewer):
    KEY_GRID: ClassVar[list[list[tuple[str, str]]]] = [
        [("<- / ->", "clip"), ("PgUp / PgDn", "motion source"), ("space", "pause"), ("down", "step")],
        [("Enter", "restart"), ("- / =", "speed"), ("Home", "follow cam"), ("End", "at end")],
        [("P", "plots"), ("V", "ghost"), ("O", "layout"), ("Tab", "MuJoCo UI")],
    ]

    def __init__(self, arena: Arena, font_size: int = 0, plots: bool = False, follow: bool = True):
        super().__init__(arena, font_size, follow)
        self.arena = arena
        self.show_plots = plots

    def handle_key(self, k: int) -> bool:
        if k == KEY_P:
            self.show_plots = not self.show_plots
        elif k == KEY_V:
            if self.display is not None:
                self.display.show_ghost = not self.display.show_ghost
        else:
            return super().handle_key(k)
        return True

    def overlay_items(self) -> list:
        items = super().overlay_items()
        header = ["agent", "robot", "state", "reward 1s", "mean", "return", "body err"]
        rows = []
        for a in self.arena.agents:
            r = agent_row(a)
            sc = STATE_COLORS[r["state"]]
            rows.append((rgb255(a.color), [
                (r["name"], (240, 240, 240)), (r["robot"], (175, 180, 190)), (r["state_label"], sc),
                (fmt(r["reward_1s"]), (240, 240, 240)), (fmt(r["mean_reward"]), (240, 240, 240)),
                (fmt(r["normalized_return"]), (240, 240, 240)), (fmt(r["body_err_cm"], ".1f") + " cm", (240, 240, 240)),
            ]))
        if rows:
            items.append(("agents", self.panels.table(header, rows), "top-right"))
        return items

    def overlay_extra(self, vp, placed: dict, images: list) -> None:
        super().overlay_extra(vp, placed, images)
        ar = self.arena
        if not (self.show_plots and ar.agents):
            return
        m = self.panels.pad
        w, h = int(vp.width * 0.33), int(vp.height * 0.45)
        if w > 100 and h > 100:
            panels = [(PLOT_TITLES[k], [(list(a.metrics.hist[k]), rgb255(a.color)) for a in ar.agents if a.metrics], (0.0, 1.0))
                      for k in PLOT_TITLES]
            img = self.panels.plots(panels, w, h)
            images.append((mujoco.MjrRect(vp.left + vp.width - w - m, vp.bottom + m, w, h), img))
