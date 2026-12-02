"""The hole library: poses cut into walls, one folder per level.

``<root>/<level>/<name>.npz`` holds the hole (``mask``, the dilated silhouette), the pose's own ``silhouette``, the
dilation, the grid and the pose (``qpos`` of the robot, canonical: over the origin facing +x); ``<name>.png`` next
to it is the wall image (the hole transparent) the pages show.

Ranked play: ``<root>/ranked.json`` is the set every ranked round plays (``{"holes": [ids, in order], "speed"}``);
``<root>/leaderboard.json`` the finished ranked rounds (``{"entries": [{name, total, scores, set, at}]}``). A board
belongs to a set: its signature (the holes' ids in order and the speed) changes with the set, so a changed set
starts a new board and the old entries stay in the file (a hole moved to another level takes its board along).
Boards from before the ids were signed (names only, ``legacy_signature``) are still read. Both files are read
leniently: a wrong shape is an empty set or board, a malformed entry is skipped (warned once).

Hole names are unique across the levels (``save`` suffixes a taken one).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from policy_arena.play import silhouette as sil

LEVELS = ("easy", "normal", "hard")
NAME = re.compile(r"^[\w\-]{1,64}$")
RANKED_SPEEDS = ("slow", "normal", "fast")
MAX_RANKED = 20
MAX_PLAYER = 16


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
        self._warned: set[str] = set()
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
        try:
            with np.load(path) as z:
                mask, figure = z["mask"].astype(bool), z["silhouette"].astype(bool)
                dilate_cm = float(z["dilate_cm"])
                grid_ok = mask.shape == (sil.ROWS, sil.COLS) and abs(float(z["res"]) - sil.RES) <= 1e-9
        except Exception as error:  # a broken file (zip, zlib, missing keys ...): all one answer
            raise ValueError(f"空隙 {hole_id} 的文件读不出来（{type(error).__name__}）") from error
        if not grid_ok:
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
        while any((self.root / lv / f"{stem}.npz").exists() for lv in LEVELS):  # unique across the levels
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
        raw = self._raw_ranked()
        if hole_id in raw["holes"]:
            self._write_ranked([h for h in raw["holes"] if h != hole_id], raw["speed"])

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
        new_id = f"{level}/{path.stem}"
        raw = self._raw_ranked()  # as written: the moved id is no longer in the library
        if hole_id in raw["holes"]:  # the same pose: the ranked set (and its board) keep it
            holes = [new_id if h == hole_id else h for h in raw["holes"]]
            self._write_ranked(holes, raw["speed"])
            # signed as ranked() signs: the holes still in the library (the moved one counted under both ids)
            known = set(self.ids()) | {hole_id}
            old = [h for h in raw["holes"] if h in known]
            new = [new_id if h == hole_id else h for h in old]
            self._move_board(self.signature(old, raw["speed"]), self.signature(new, raw["speed"]))
        return new_id

    # ------------------------------------------------------------------ ranked play

    def _read(self, name: str, default):
        try:
            return json.loads((self.root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return default

    def _warn(self, message: str) -> None:
        """Once per message (the files are read with every snapshot)."""
        if message not in self._warned:
            self._warned.add(message)
            print(f"[play] warning: {message}", flush=True)

    def _write(self, name: str, value) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.root / f".{name}.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.root / name)

    def _raw_ranked(self) -> dict:
        raw = self._read("ranked.json", {})
        if not isinstance(raw, dict):
            self._warn("ranked.json is not an object: no ranked set")
            raw = {}
        holes = raw.get("holes", [])
        if not isinstance(holes, list):
            self._warn("ranked.json: holes is not a list: no ranked set")
            holes = []
        speed = raw.get("speed")
        speed = speed if isinstance(speed, str) and speed in RANKED_SPEEDS else "normal"
        return {"holes": [h for h in holes if isinstance(h, str)], "speed": speed}

    def ranked(self) -> dict:
        """The ranked set: ``{holes, speed, sig, legacy}`` (holes no longer in the library are left out; ``legacy``:
        the signature its board had before the ids were signed)."""
        raw = self._raw_ranked()
        known = set(self.ids())
        holes = [h for h in raw["holes"] if h in known]
        return {"holes": holes, "speed": raw["speed"], "sig": self.signature(holes, raw["speed"]),
                "legacy": self.legacy_signature(holes, raw["speed"])}

    @staticmethod
    def signature(holes: list[str], speed: str) -> str:
        return hashlib.sha1(json.dumps(["ids", list(holes), speed]).encode()).hexdigest()[:12]

    @staticmethod
    def legacy_signature(holes: list[str], speed: str) -> str:
        """The old one: names only (a name in two levels shared a board)."""
        names = [h.partition("/")[2] for h in holes]
        return hashlib.sha1(json.dumps([names, speed]).encode()).hexdigest()[:12]

    def _write_ranked(self, holes: list[str], speed: str) -> None:
        self._write("ranked.json", {"holes": holes, "speed": speed})

    def set_ranked(self, holes, speed) -> dict:
        if not isinstance(holes, list) or not all(isinstance(h, str) for h in holes):
            raise ValueError("排位关卡格式不对。")
        if len(holes) > MAX_RANKED:
            raise ValueError(f"排位关卡最多 {MAX_RANKED} 面墙。")
        if speed not in RANKED_SPEEDS:
            raise ValueError("速度只能是慢 / 中 / 快。")
        known = set(self.ids())
        missing = [h for h in holes if h not in known]
        if missing:
            raise ValueError(f"找不到空隙：{missing[0]}")
        self._write_ranked(list(holes), speed)
        return self.ranked()

    @staticmethod
    def check_player(name) -> str:
        name = name.strip() if isinstance(name, str) else ""
        if not name or len(name) > MAX_PLAYER or any(c in name for c in "\n\r\t"):
            raise ValueError(f"请填写玩家名字（最多 {MAX_PLAYER} 个字）。")
        return name

    def _raw_entries(self) -> list[dict] | None:
        """leaderboard.json's entries as written (dicts only); None: the file is there but not a board."""
        path = self.root / "leaderboard.json"
        raw = self._read("leaderboard.json", None)
        rows = raw.get("entries", []) if isinstance(raw, dict) else None
        if not isinstance(rows, list):
            if raw is not None or path.exists():
                self._warn("leaderboard.json is not a board: read as empty")
            return None
        return [e for e in rows if isinstance(e, dict)]

    @staticmethod
    def _number(value) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return None
        return float(value)

    def entries(self, sig: str, legacy: str | None = None) -> list[dict]:
        """The board of a ranked set, best first (ties: earlier first); ``legacy``: its old signature's entries too.
        Entries without a name or a numeric total are skipped."""
        sets = {sig} | ({legacy} if legacy else set())
        rows, bad = [], 0
        for e in self._raw_entries() or []:
            if e.get("set") not in sets:
                continue
            total = self._number(e.get("total"))
            if total is None or not isinstance(e.get("name"), str):
                bad += 1
                continue
            rows.append({**e, "total": total, "at": self._number(e.get("at")) or 0.0})
        if bad:
            self._warn(f"leaderboard.json: {bad} malformed entr{'y' if bad == 1 else 'ies'} skipped")
        return sorted(rows, key=lambda e: (-e["total"], e["at"]))

    def _move_board(self, old: str, new: str) -> None:
        """A ranked set's board under its new signature (a hole of the set moved to another level)."""
        rows = self._raw_entries()
        if old == new or not rows or not any(e.get("set") == old for e in rows):
            return
        self._write("leaderboard.json", {"entries": [{**e, "set": new} if e.get("set") == old else e for e in rows]})

    def add_entry(self, name: str, total: float, scores: list[float], sig: str, legacy: str | None = None) -> dict:
        """Record a finished ranked round: its place on the board and the player's best before it."""
        before = [e for e in self.entries(sig, legacy) if e["name"] == name]
        best_before = max((e["total"] for e in before), default=None)
        entry = {"name": name, "total": round(float(total), 1), "scores": [round(float(x), 1) for x in scores],
                 "set": sig, "at": time.time()}
        rows = self._raw_entries()
        if rows is None and (self.root / "leaderboard.json").exists():  # not a board: kept aside, not overwritten
            (self.root / "leaderboard.json").replace(self.root / f"leaderboard.bad-{time.strftime('%Y%m%d-%H%M%S')}.json")
        self._write("leaderboard.json", {"entries": [*(rows or []), entry]})
        # the place among the players (each by their best round), this round counted as this player's
        others = {}
        for e in self.entries(sig, legacy):
            if e["name"] != name:
                others[e["name"]] = max(others.get(e["name"], float("-inf")), e["total"])
        rank = 1 + sum(1 for best in others.values() if best > entry["total"])
        return {"rank": rank, "of": len(others) + 1, "best_before": best_before,
                "record": best_before is None or entry["total"] > best_before, "at": entry["at"]}

    def board(self, sig: str, top: int = 10, legacy: str | None = None) -> list[dict]:
        """The best round of each player, best first (a player's other rounds do not take places)."""
        seen, out = set(), []
        for e in self.entries(sig, legacy):
            if e["name"] in seen:
                continue
            seen.add(e["name"])
            out.append({"name": e["name"], "total": e["total"], "at": e["at"]})
            if len(out) >= top:
                break
        return out
