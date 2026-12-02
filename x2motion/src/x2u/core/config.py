"""Machine paths from config/paths.yaml, overridden by config/local.yaml and X2U_* env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = REPO_ROOT / "config"
CALIB_DIR = REPO_ROOT / "calibration"  # the site's calibration: camera/ (camera.yaml, intrinsics, persons), actor_zone/


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def resolve_path(value: str | os.PathLike) -> Path:
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() else (REPO_ROOT / path)


@dataclass(frozen=True)
class Config:
    raw: dict[str, Any]

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, dotted: str) -> Path:
        value = self.get(dotted)
        if value is None:
            raise KeyError(f"config key {dotted!r} is not set (config/paths.yaml)")
        return resolve_path(value)

    @property
    def output_root(self) -> Path:
        """Deliverables: training sets, live-session recordings."""
        return self.path("output_root")

    @property
    def cache_root(self) -> Path:
        """Regenerable intermediates: per-stage results, compiled robot model."""
        return self.path("cache_root")

    def clip_file(self, row: dict) -> Path:
        """Absolute path of a clip-manifest row (clip_path is relative to its clip_root)."""
        root = {"cache": self.cache_root, "output": self.output_root}[row["clip_root"]]
        return root / row["clip_path"]


@lru_cache(maxsize=1)
def load_config() -> Config:
    raw = yaml.safe_load((CONFIG_DIR / "paths.yaml").read_text()) or {}
    local = CONFIG_DIR / "local.yaml"
    if local.exists():
        raw = _merge(raw, yaml.safe_load(local.read_text()) or {})
    # X2U_OUTPUT_ROOT -> output_root, X2U_ROBOT__MJCF -> robot.mjcf
    for key, value in os.environ.items():
        if not key.startswith("X2U_") or key == "X2U_CONFIG":
            continue
        parts = key[4:].lower().split("__")
        node = raw
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(raw)
