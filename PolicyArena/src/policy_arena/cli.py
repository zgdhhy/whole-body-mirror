"""Run policy tracking with view, eval, info and snapshot; replay motions on robots without a policy with replay;
drive a policy from a camera through x2motion's real-time retargeting with show; the wall game with play.

Provide filesystem paths for policies, robots and motion clips or directories.
Use --policy PATH@ROBOT_PATH:VARIANT or PATH@:VARIANT to select a robot variant.
"""

from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import tyro

from policy_arena.arena import Arena, ArenaCfg
from policy_arena.play.cli import Play
from policy_arena.replay.cli import Replay
from policy_arena.show.cli import Show


def _split_policy(s: str) -> tuple[str, str | None]:
    if "@" in s:
        p, r = s.split("@", 1)
        return p, r
    return s, None


def _build(policies: list[str], motions: list[str], cfg: ArenaCfg, clip: str | int | None = None) -> Arena:
    """Agents first, then motion sources, then one clip selection (each selection maps the clip onto every agent)."""
    ar = Arena(cfg)
    for p in policies:
        ref, robot = _split_policy(p)
        ar.add_policy(ref, robot=robot)
    for m in motions:
        ar.sources.append(ar.open_motions(m))
        ar.log(f"motion source '{ar.sources[-1].label}': {len(ar.sources[-1])} clip(s)")
    if ar.sources:
        if isinstance(clip, str):
            if not ar.select_name(clip):
                raise SystemExit(f"clip {clip!r} not found")
        else:
            ar.select(0, clip or 0)
    return ar


@dataclass
class View:
    """Watch policies track reference clips (native MuJoCo window or browser)."""

    policy: list[str] = field(default_factory=list)
    """policy model / yaml / directory paths; optionally PATH@ROBOT_PATH[:VARIANT]"""
    motions: list[str] = field(default_factory=list)
    """motion directory / clip file paths"""
    clip: str | None = None
    """clip to start with (default: the first)"""
    ui: Literal["auto", "native", "web"] = "auto"
    layout: Literal["side", "overlay"] = "side"
    spacing: float = 1.5
    on_end: Literal["loop", "next", "stop"] = "loop"
    reset_on_fall: bool = False
    fall_height: float | None = None
    """override the robots' metrics.fall_height (m)"""
    fall_tilt: float | None = None
    """override the robots' metrics.fall_tilt"""
    port: int = 8080
    host: str = "127.0.0.1"
    """web dashboard bind address (default: this machine only); 0.0.0.0 or a LAN address to serve other machines,
    which can then browse and import files on this machine"""
    lang: Literal["zh", "en"] = "zh"
    """web UI language (can also be switched in the page)"""
    file_dialog: Literal["auto", "native", "web"] = "auto"
    """web UI import picker: the desktop's dialog (zenity / kdialog, on the arena machine) or an in-page browser"""
    font_size: int = 0
    plots: bool = False

    def run(self) -> None:
        cfg = ArenaCfg(layout=self.layout, spacing=self.spacing, on_end=self.on_end, reset_on_fall=self.reset_on_fall,
                       fall_height=self.fall_height, fall_tilt=self.fall_tilt)
        ar = _build(self.policy, self.motions, cfg, self.clip)
        ui = self.ui
        if ui == "auto":
            ui = "native" if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) else "web"
        if ui == "native":
            if not ar.agents:
                raise SystemExit("the native viewer needs at least one --policy (use --ui web to import at runtime)")
            from policy_arena.ui.native import NativeUI

            NativeUI(ar, font_size=self.font_size, plots=self.plots).run()
        else:
            from policy_arena.ui.web import WebUI

            WebUI(ar, host=self.host, port=self.port, lang=self.lang, file_dialog=self.file_dialog).run()


def _eval_clip(args) -> list[dict]:
    policies, motions, clip_idx, cfg = args
    ar = _build(policies, [motions], cfg, clip_idx)
    rows = []
    for a in ar.agents:
        failed = False
        if a.error is None:
            try:
                while not a.done:
                    a.step()
            except Exception as e:  # as Stage.step: this agent stops, the others and the table go on
                a.error, a.done, failed = f"{type(e).__name__}: {e}", True, True
                print(f"{ar.clip_name}: {a.name}: {a.error}", file=sys.stderr, flush=True)
        # A run that failed midway keeps its metrics up to the failure (the error column marks the row).
        s = a.metrics.summary() if a.metrics and a.metrics.steps and (a.error is None or failed) else {}
        rows.append({"clip": ar.clip_name, "agent": a.name, "frames": a.ref.T if a.ref else 0, "error": a.error or "",
                     "warning": (a.ref.warning or "") if a.ref else "", **s})
    return rows


@dataclass
class Eval:
    """Run every policy on every clip (deterministic, from the first frame) and write a comparison table."""

    policy: list[str]
    """policy paths, optionally PATH@ROBOT_PATH[:VARIANT]"""
    motions: str
    """motion directory / clip file path"""
    clips: list[str] | None = None
    limit: int | None = None
    workers: int = 1
    out: Path | None = None
    reset_on_fall: bool = False
    """stop a clip at the first fall (benchmark protocol: the remaining steps score zero)"""
    fall_height: float | None = None
    """override the robots' metrics.fall_height (m)"""
    fall_tilt: float | None = None

    def run(self) -> None:
        src = Arena().open_motions(self.motions)
        idx = [src.index(c) for c in self.clips] if self.clips else list(range(len(src)))
        if self.limit:
            idx = idx[: self.limit]
        cfg = ArenaCfg(reset_on_fall=self.reset_on_fall, fall_height=self.fall_height, fall_tilt=self.fall_tilt)
        jobs = [(self.policy, self.motions, i, cfg) for i in idx]
        rows: list[dict] = []
        t0 = time.time()
        if self.workers > 1:
            with ProcessPoolExecutor(self.workers) as ex:
                for k, r in enumerate(ex.map(_eval_clip, jobs)):
                    rows += r
                    print(f"[{k + 1}/{len(jobs)}] {r[0]['clip']}", flush=True)
        else:
            for k, j in enumerate(jobs):
                r = _eval_clip(j)
                rows += r
                print(f"[{k + 1}/{len(jobs)}] {r[0]['clip']}: " + "  ".join(f"{x['agent']}={x.get('normalized_return', float('nan')):.3f}" for x in r), flush=True)
        agents = list(dict.fromkeys(r["agent"] for r in rows))
        print(f"\n{len(idx)} clip(s) in {time.time() - t0:.0f} s")
        print(f"{'agent':40s} {'norm. return':>12s} {'frame-weighted':>14s} {'falls':>6s} {'body err cm':>11s}")
        for ag in agents:
            rs = [r for r in rows if r["agent"] == ag and not r["error"]]
            if not rs:
                print(f"{ag:40s} (no successful clip)")
                continue
            nr = np.array([r["normalized_return"] for r in rs])
            w = np.array([r["frames"] for r in rs], dtype=float)
            falls = sum(r["fell_at"] is not None for r in rs)
            be = np.mean([r.get("mean_body_pos_err", np.nan) for r in rs]) * 100
            print(f"{ag:40s} {nr.mean():12.3f} {np.sum(nr * w) / w.sum():14.3f} {falls:6d} {be:11.1f}")
        if self.out:
            keys = list(dict.fromkeys(k for r in rows for k in r))
            with open(self.out, "w", newline="") as f:
                wr = csv.DictWriter(f, keys)
                wr.writeheader()
                wr.writerows(rows)
            print("wrote", self.out)


def _describe_scale(a) -> str:
    s = a.spec.action.scale
    v = a.action_scale
    head = "auto (0.25 * effort / kp)" if s == "auto" else "given"
    return f"{head}: {', '.join(f'{x:.4g}' for x in v[:4])}{' ...' if len(v) > 4 else ''}"


@dataclass
class Info:
    """Load policies / robots and print their interface (observation layout vs model inputs, joints, actuators)."""

    policy: list[str] = field(default_factory=list)
    """policy paths, optionally PATH@ROBOT_PATH[:VARIANT]"""
    robot: list[str] = field(default_factory=list)
    """robot paths, optionally PATH:VARIANT"""
    motions: str | None = None
    """optional: also build the observations on the first clip and check them against the model"""

    def run(self) -> None:
        from policy_arena.agent import Agent
        from policy_arena.core.robot import load_robot, resolve_robot_path

        for ref in self.robot:
            path, var = resolve_robot_path(ref)
            rb = load_robot(path, var)
            m = rb.model
            print(f"robot {rb.name}: {rb.spec.mjcf}\n  timestep {m.opt.timestep}, {len(rb.joint_names)} joints, {m.nu} actuators "
                  f"({int(rb.actuator_is_position.sum())} position), root '{rb.root_body}', anchor '{rb.anchor_body}', "
                  f"{len(rb.tracked_body_names)} tracked bodies, total mass {m.body_subtreemass[rb.root_body_id]:.2f} kg")
            if rb.spec.policy:
                print(f"  policy defaults: {rb.spec.policy}")
            print(f"  metrics: {rb.metrics}")
            if rb.spec.variants:
                print(f"  variants: {', '.join(f'{k} {v}' for k, v in rb.spec.variants.items())}")
        clip_src = Arena().open_motions(self.motions) if self.motions else None
        for p in self.policy:
            ref, robot = _split_policy(p)
            run, var = resolve_robot_path(robot) if robot else (None, None)
            a = Agent.from_policy(ref, robot=run, variant=var)
            s = a.spec
            on = a.robot.name if a.home is a.robot else f"{a.robot.name} (interface of {a.home.name})"
            print(f"policy {s.name} [{s.format}] {s.model or s.source}\n  robot {on}: control_dt {s.control_dt} (decimation {a.decimation}), "
                  f"{len(a.joint_names)} joints, control {a.control}")
            print(f"  action scale {_describe_scale(a)}")
            print(f"  inputs: {'listed' if s.inputs is not None else f'layout {s.layout}'}")
            if clip_src is not None:
                clip = clip_src.clip(0, a.robot.root_body)
                a.set_clip(clip)
                if a.error:
                    print(f"  clip {clip.name}: {a.error}")
                    continue
                if a.ref.warning:
                    print(f"  {a.ref.warning}")
                shapes = getattr(a.backend, "input_shapes", {})
                for k, g in a.groups.items():
                    terms = ", ".join(f"{n}:{d}" for n, d in g.describe(a))
                    print(f"  input {k}: {a.inputs[k].shape[-1]} (model {shapes.get(k, '?')}) = {terms}")
                act = a.backend(a.inputs, a)
                print(f"  first action: |a| max {np.abs(act).max():.3f}, mean {np.abs(act).mean():.3f}")
            else:
                for k, g in a.groups.items():
                    print(f"  input {k}: history {g.history}, terms {[t[0] if not t[2] else f'{t[0]}{t[2]}' for t in g.terms]}")


@dataclass
class Snapshot:
    """Render still images of the arena after some seconds of play (offscreen; MUJOCO_GL=egl without a display)."""

    policy: list[str] = field(default_factory=list)
    motions: list[str] = field(default_factory=list)
    clip: str | None = None
    at: list[float] = field(default_factory=lambda: [3.0])
    """times (s) to capture"""
    out: Path = Path("snapshot.png")
    """output file; with several times, ``_t<seconds>`` is appended"""
    layout: Literal["side", "overlay"] = "side"
    spacing: float = 1.5
    width: int = 1280
    height: int = 720
    azimuth: float | None = None
    elevation: float = -12.0
    distance: float | None = None

    def run(self) -> None:
        import mujoco
        from PIL import Image

        from policy_arena.core.display import Display

        ar = _build(self.policy, self.motions, ArenaCfg(layout=self.layout, spacing=self.spacing, on_end="stop"),
                    self.clip)
        d = Display(ar)
        r = mujoco.Renderer(d.model, self.height, self.width)
        cam = mujoco.MjvCamera()
        n = len(ar.agents)
        side = self.layout == "side" and n > 1
        cam.azimuth = self.azimuth if self.azimuth is not None else (160.0 if side else 135.0)
        cam.elevation = self.elevation
        cam.distance = self.distance or (3.0 + (0.6 * self.spacing * (n - 1) if side else 0.0))
        for t in sorted(self.at):
            while ar.time + 1e-9 < t and not ar.all_done:
                ar.step()
            d.sync()
            p = d.focus_point()
            cam.lookat[:] = [p[0], p[1], 0.75]
            r.update_scene(d.data, cam)
            out = self.out if len(self.at) == 1 else self.out.with_name(f"{self.out.stem}_t{t:g}{self.out.suffix}")
            Image.fromarray(r.render()).save(out)
            print(f"t={ar.time:.2f}s -> {out}  " + "  ".join(f"{a.name}: {a.metrics.mean_reward:.3f}" for a in ar.agents if a.metrics))


def main() -> None:
    cmd = tyro.extras.subcommand_cli_from_dict(
        {"view": View, "eval": Eval, "info": Info, "snapshot": Snapshot, "replay": Replay, "show": Show, "play": Play},
        description=__doc__,
    )
    cmd.run()


if __name__ == "__main__":
    sys.exit(main())
