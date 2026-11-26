"""The hole library: poses cut into walls, one folder per level.

``<root>/<level>/<name>.npz`` holds the hole (``mask``, the dilated silhouette), the pose's own ``silhouette``, the
dilation, the grid and the pose (``qpos`` of the robot, canonical: over the origin facing +x); ``<name>.png`` next
to it is the wall image (the hole transparent) the pages show.
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy_arena.play import silhouette as sil

LEVELS = ("easy", "normal", "hard")
NAME = re.compile(r"^[\w\-]{1,64}$")


@dataclass
class Hole:
    level: str
    name: str
    mask: np.ndarray  # bool (ROWS, COLS): the hole
    figure: np.ndarray  # bool: the pose's silhouette (not dilated)
    dilate_cm: float
    path: Path

    @property
    def id(self) -> str:
        return f"{self.level}/{self.name}"


def png_bytes(image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG", optimize=False)
    return out.getvalue()


class HoleStore:
    def __init__(self, root: Path):
        self.root = Path(root).expanduser().resolve()
        self._cache: dict[str, Hole] = {}
        self.items: list[dict] = []
        self.refresh()

    def refresh(self) -> list[dict]:
        """Rescan the folders: ``items`` (``{id, level, name, dilate_cm}``, by level then name)."""
        items = []
        for level in LEVELS:
            for f in sorted((self.root / level).glob("*.npz")):
                items.append({"id": f"{level}/{f.stem}", "level": level, "name": f.stem, "mtime": f.stat().st_mtime})
        self.items = items
        known = {i["id"] for i in items}
        self._cache = {k: v for k, v in self._cache.items() if k in known}
        return items

    def ids(self, level: str | None = None) -> list[str]:
        return [i["id"] for i in self.items if level in (None, "all", i["level"])]

    def _path(self, hole_id: str) -> Path:
        level, _, name = str(hole_id).partition("/")
        if level not in LEVELS or not NAME.match(name):
            raise ValueError(f"找不到空隙：{hole_id}")
        return self.root / level / f"{name}.npz"

    def load(self, hole_id: str) -> Hole:
        if hole_id in self._cache:
            return self._cache[hole_id]
        path = self._path(hole_id)
        if not path.is_file():
            raise ValueError(f"找不到空隙：{hole_id}")
        with np.load(path) as z:
            mask, figure = z["mask"].astype(bool), z["silhouette"].astype(bool)
            dilate_cm = float(z["dilate_cm"])
            if mask.shape != (sil.ROWS, sil.COLS) or abs(float(z["res"]) - sil.RES) > 1e-9:
                raise ValueError(f"{hole_id} 的墙面网格和当前版本不同")
        level, _, name = hole_id.partition("/")
        hole = Hole(level, name, mask, figure, dilate_cm, path)
        self._cache[hole_id] = hole
        return hole

    def image(self, hole_id: str) -> bytes:
        png = self._path(hole_id).with_suffix(".png")
        if png.is_file():
            return png.read_bytes()
        hole = self.load(hole_id)
        return png_bytes(sil.hole_image(hole.mask))

    def save(self, level: str, qpos: np.ndarray, figure: np.ndarray, dilate_cm: float, robot: str,
             name: str | None = None, extra: dict | None = None) -> str:
        if level not in LEVELS:
            raise ValueError("等级只能是 easy / normal / hard。")
        folder = self.root / level
        folder.mkdir(parents=True, exist_ok=True)
        name = name or time.strftime("pose-%Y%m%d-%H%M%S")
        if not NAME.match(name):
            raise ValueError("空隙名只能包含字母、数字、- 和 _。")
        stem, n = name, 1
        while (folder / f"{stem}.npz").exists():
            n += 1
            stem = f"{name}-{n}"
        mask = sil.dilate(figure, dilate_cm)
        np.savez_compressed(folder / f"{stem}.npz", mask=mask, silhouette=figure, dilate_cm=float(dilate_cm),
                            res=sil.RES, wall_w=sil.WALL_W, wall_h=sil.WALL_H, qpos=np.asarray(qpos, np.float64),
                            robot=robot, created=time.time(), **(extra or {}))
        sil.hole_image(mask).save(folder / f"{stem}.png")
        self.refresh()
        return f"{level}/{stem}"

    def delete(self, hole_id: str) -> None:
        path = self._path(hole_id)
        if not path.is_file():
            raise ValueError(f"找不到空隙：{hole_id}")
        path.unlink()
        path.with_suffix(".png").unlink(missing_ok=True)
        self.refresh()

    def set_level(self, hole_id: str, level: str) -> str:
        """Move a hole to another level's folder."""
        if level not in LEVELS:
            raise ValueError("等级只能是 easy / normal / hard。")
        path = self._path(hole_id)
        if not path.is_file():
            raise ValueError(f"找不到空隙：{hole_id}")
        folder = self.root / level
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / path.name
        if target.exists():
            raise ValueError(f"{level} 里已经有同名空隙 {path.stem}。")
        path.replace(target)
        png = path.with_suffix(".png")
        if png.is_file():
            png.replace(target.with_suffix(".png"))
        self.refresh()
        return f"{level}/{path.stem}"
