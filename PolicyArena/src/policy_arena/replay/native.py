"""Native MuJoCo window for the motion replay: the shared viewer (core/ui/viewer.py) plus per-frame motion checks.

Keys beyond the shared ones (see core/ui/viewer.py):

  down / up      one frame forward / back (pauses)
"""

from __future__ import annotations

from typing import ClassVar

from policy_arena.core.ui.panels import GREEN, GREY, RED, YELLOW, fmt, rgb255
from policy_arena.core.ui.viewer import KEY_DOWN, KEY_UP, NativeViewer
from policy_arena.replay.stage import ReplayStage

TEXT, DIM = (240, 240, 240), (175, 180, 190)


def joint_cell(row: dict, unit: str, factor: float) -> str:
    """'ok', or how many joints are outside their range and the worst one."""
    if not row.get("joints_over"):
        return "ok"
    return f"{row['joints_over']}  {row['worst_joint'] or ''} +{row['joint_excess'] * factor:.1f} {unit}"


class ReplayViewer(NativeViewer):
    KEY_GRID: ClassVar[list[list[tuple[str, str]]]] = [
        [("<- / ->", "clip"), ("PgUp / PgDn", "motion source"), ("space", "pause"), ("down / up", "frame +/-")],
        [("Enter", "restart"), ("- / =", "speed"), ("Home", "follow cam"), ("End", "at end")],
        [("O", "layout"), ("Tab", "MuJoCo UI")],
    ]

    def __init__(self, stage: ReplayStage, font_size: int = 0, follow: bool = True):
        super().__init__(stage, font_size, follow)
        self.stage: ReplayStage = stage

    def handle_key(self, k: int) -> bool:
        if k in (KEY_DOWN, KEY_UP):
            self.clock.paused = True
            self.stage.step_by(1 if k == KEY_DOWN else -1)
            return True
        return super().handle_key(k)

    def status_rows(self) -> list[tuple]:
        rows = super().status_rows()
        fps = sorted({p.ref.fps for p in self.stage.puppets if p.ref is not None})
        if fps:
            rows.append(("Rate", ", ".join(f"{f:g}" for f in fps) + " Hz" + ("" if self.stage.cfg.fps else " (clip)")))
        return rows

    def overlay_items(self) -> list:
        items = super().overlay_items()
        rows_now, rows_clip = [], []
        for r, p in zip(self.stage.frame_rows(), self.stage.puppets):
            sw = rgb255(p.color)
            if r["error"]:
                rows_now.append((sw, [(r["name"], TEXT), ("ERROR", RED), ("", TEXT), ("", TEXT), ("", TEXT)]))
                continue
            if r["frame"] is None:
                rows_now.append((sw, [(r["name"], TEXT), ("no clip", GREY), ("", TEXT), ("", TEXT), ("", TEXT)]))
                continue
            unit, factor = p.joint_unit(r["worst_joint"])
            floor, own = r["floor_penetration"], r["self_pairs"]
            rows_now.append((sw, [
                (r["name"], TEXT), (f"{r['frame'] + 1}/{r['frames']}", DIM),
                (joint_cell(r, unit, factor), YELLOW if r["joints_over"] else GREEN),
                (f"{100 * floor:.1f} cm" if floor else "ok", YELLOW if floor else GREEN),
                (f"{own} pair(s)" if own else "ok", YELLOW if own else GREEN),
            ]))
            c = r["clip"]
            cu, cf = p.joint_unit(c["max_joint"])
            rows_clip.append((sw, [
                (r["name"], TEXT),
                (f"{c['joint_frames']}" + (f"  max {c['max_joint']} +{c['max_joint_excess'] * cf:.1f} {cu}" if c["joint_frames"] else ""),
                 YELLOW if c["joint_frames"] else GREEN),
                (f"{c['floor_frames']}" + (f"  max {100 * c['max_floor_penetration']:.1f} cm" if c["floor_frames"] else ""),
                 YELLOW if c["floor_frames"] else GREEN),
                (f"{c['self_frames']}", YELLOW if c["self_frames"] else GREEN),
                (f"{fmt(c['min_root_height'], '.2f')} - {fmt(c['max_root_height'], '.2f')} m", DIM),
            ]))
        if rows_now:
            items.append(("frame", self.panels.table(["robot", "frame", "over joint range", "floor penetration", "self collision"], rows_now), "top-right"))
        if rows_clip:
            items.append(("clip", self.panels.table(["whole clip", "frames over joint range", "frames in floor", "frames self-colliding", "root height"], rows_clip), "bottom-right"))
        return items
