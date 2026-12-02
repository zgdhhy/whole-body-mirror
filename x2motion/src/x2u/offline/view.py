"""Play clip npz files (docs/contracts/clip_npz.md) in the MuJoCo viewer, one after another,
on the same visual model, floor grid and root trail as the live preview."""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace


def clip_files(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        out.extend(sorted(p.rglob("*.npz")) if p.is_dir() else [p])
    if not out:
        raise SystemExit(f"no .npz files in {paths}")
    return out


def view_clips(paths: list[str], *, speed: float = 1.0, loop: bool = False, pause_s: float = 0.5) -> None:
    from x2u.core.motion import load_clip
    from x2u.core.robot import load_robot
    from x2u.live.run import Preview

    files = clip_files(paths)
    names = load_robot().joint_names
    preview = Preview()
    try:
        while True:
            for i, path in enumerate(files, 1):
                clip = load_clip(path, names)
                fps = float(clip["fps"][0])
                n = len(clip["joint_pos"])
                print(f"[{i}/{len(files)}] {path.name}  {n / fps:.1f} s", flush=True)
                preview.trail = []
                t0 = time.monotonic()
                for t in range(n):
                    if not preview.viewer.is_running():
                        return
                    preview(SimpleNamespace(root_pos_w=clip["root_pos_w"][t], root_quat_w=clip["root_quat_w"][t],
                                            joint_pos=clip["joint_pos"][t]))
                    time.sleep(max(0.0, t0 + (t + 1) / (fps * speed) - time.monotonic()))
                time.sleep(pause_s)
            if not loop:
                return
    finally:
        preview.close()
