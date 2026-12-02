"""Manifests are JSONL files under <repo>/manifests (tracked in git); data stays in output_root / cache_root."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from x2u.core.config import REPO_ROOT

MANIFEST_DIR = REPO_ROOT / "manifests"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(path)


def source_manifest(source: str) -> Path:
    return MANIFEST_DIR / "sources" / f"{source}.jsonl"


def clip_manifest(collection: str) -> Path:
    return MANIFEST_DIR / "clips" / f"{collection}.jsonl"


def sets_manifest_dir() -> Path:
    """Tracked copies of published training-set manifests (<name>-vN.json)."""
    return MANIFEST_DIR / "sets"


def read_list(name: str) -> set[str]:
    path = MANIFEST_DIR / "lists" / f"{name}.txt"
    if not path.exists():
        return set()
    return {
        line.split("#", 1)[0].strip()
        for line in path.read_text().splitlines()
        if line.split("#", 1)[0].strip()
    }
