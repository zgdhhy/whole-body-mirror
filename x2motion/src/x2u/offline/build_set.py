"""Build an immutable, versioned training set (docs/contracts/training_set.md)."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from x2u.core.config import load_config
from x2u.core.motion import FRAME_FIELDS, load_clip
from x2u.core.robot import load_robot

from . import qc
from .manifest import clip_manifest, read_jsonl, read_list, sets_manifest_dir


def select(collection: str, thresholds: dict) -> tuple[list[dict], list[dict]]:
    allow, deny = read_list("allow"), read_list("deny")
    chosen, rejected = [], []
    for row in read_jsonl(clip_manifest(collection)):
        cid = row["clip_id"]
        if row.get("status") != "ok":
            rejected.append({"clip_id": cid, "reasons": [row.get("error", "not processed")]})
            continue
        reasons = qc.failures(row["qc"], thresholds)
        if cid in deny:
            reasons = ["deny list"]
        elif cid in allow:
            reasons = []
        (rejected if reasons else chosen).append(
            row if not reasons else {"clip_id": cid, "reasons": reasons}
        )
    return chosen, rejected


def next_version(name: str, *dirs: Path) -> int:
    """One past the highest version of ``name`` in any of ``dirs`` (output/sets/<name>-vN/,
    manifests/sets/<name>-vN.json): a fresh output root never reissues a tracked version."""
    pattern = re.compile(rf"^{re.escape(name)}-v(\d+)(?:\.json)?$")
    versions = [int(m.group(1)) for d in dirs for p in d.glob(f"{name}-v*")
                if (m := pattern.match(p.name))]
    return max(versions, default=0) + 1


def stale_specs(chosen: list[dict]) -> dict[str, int]:
    """spec_digest -> clip count for chosen clips not built from the current task definition."""
    from x2u.retarget.task import RetargetSpec

    current: dict[str, str] = {}
    stale: dict[str, int] = {}
    for r in chosen:
        adapter = r["adapter"]
        if adapter not in current:
            current[adapter] = RetargetSpec.load(adapter).digest
        if r["spec_digest"] != current[adapter]:
            stale[r["spec_digest"]] = stale.get(r["spec_digest"], 0) + 1
    return stale


def load_chosen(chosen: list[dict], cfg, joint_names) -> tuple[dict[str, list], list[int]]:
    """Every chosen clip file, loaded and validated; raises listing the missing/invalid ones."""
    fields: dict[str, list[np.ndarray]] = {f: [] for f in FRAME_FIELDS}
    lengths, bad = [], []
    for row in chosen:
        path = cfg.clip_file(row)
        try:
            clip = load_clip(path, joint_names)
        except FileNotFoundError:
            bad.append(f"{row['clip_id']}: missing {path}")
            continue
        except Exception as exc:
            bad.append(f"{row['clip_id']}: {type(exc).__name__}: {exc}")
            continue
        for f in FRAME_FIELDS:
            fields[f].append(clip[f])
        lengths.append(len(clip["joint_pos"]))
    if bad:
        raise SystemExit(f"{len(bad)} of {len(chosen)} chosen clip files are missing or invalid "
                         "(re-run `x2u offline run` to rebuild the cache); nothing written:\n  "
                         + "\n  ".join(bad[:20]) + ("\n  ..." if len(bad) > 20 else ""))
    return fields, lengths


def build_set(name: str, collection: str, *, dry_run: bool = False,
              allow_stale: bool = False) -> dict:
    cfg = load_config()
    robot = load_robot()
    thresholds = qc.load_thresholds()
    chosen, rejected = select(collection, thresholds)
    if not chosen:
        raise SystemExit(f"no clips in {collection} pass QC; nothing to build")
    stale = [r["clip_id"] for r in chosen if r["robot_sha256"] != robot.sha256]
    if stale:
        raise SystemExit(f"{len(stale)} clips were built for another robot model, re-run: {stale[:5]}")
    old_specs = stale_specs(chosen)
    if old_specs:
        counts = ", ".join(f"{d}: {n}" for d, n in sorted(old_specs.items()))
        msg = (f"{sum(old_specs.values())} of {len(chosen)} chosen clips were retargeted with "
               f"another task definition (spec_digest {counts})")
        if not allow_stale:
            raise SystemExit(f"{msg}; re-run `x2u offline run`, or pass --allow-stale to pack them")
        print(f"x2u: warning: {msg}; packing them (--allow-stale)", file=sys.stderr)

    sets_dir = cfg.output_root / "sets"
    tracked_dir = sets_manifest_dir()
    version = next_version(name, sets_dir, tracked_dir)
    set_dir = sets_dir / f"{name}-v{version}"
    tracked = tracked_dir / f"{name}-v{version}.json"
    manifest = {
        "name": name,
        "version": version,
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "collection": collection,
        "robot_mjcf": str(robot.mjcf),
        "robot_sha256": robot.sha256,
        "spec_digests": sorted({r["spec_digest"] for r in chosen}),
        "joint_names": list(robot.joint_names),
        "fps": 50,
        "qc_thresholds": thresholds,
        "allow_list": sorted(read_list("allow")),
        "deny_list": sorted(read_list("deny")),
        "num_clips": len(chosen),
        "num_rejected": len(rejected),
        "clips": [
            {k: r[k] for k in ("clip_id", "source", "source_path", "source_sha256", "backend",
                               "adapter", "spec_digest", "convert_key", "frames", "qc")}
            for r in chosen
        ],
        "rejected": rejected,
    }
    fields, lengths = load_chosen(chosen, cfg, robot.joint_names)  # before anything is written
    manifest["total_frames"] = int(sum(lengths))
    if dry_run:
        return manifest
    for path in (set_dir, tracked):
        if path.exists():  # immutable: never reuse or overwrite a version
            raise SystemExit(f"{path} already exists; refusing to overwrite a published set")

    # Build in a hidden temp dir and rename it into place: a failure leaves no version dir.
    sets_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}-v{version}.", dir=sets_dir))
    try:
        packed = tmp / "packed"
        packed.mkdir()
        (packed / "joint_names.json").write_text(json.dumps(list(robot.joint_names)))
        (packed / "motion_names.json").write_text(json.dumps([r["clip_id"] for r in chosen]))
        np.save(packed / "motion_ends.npy", np.cumsum(np.array(lengths, dtype=np.int64)))
        for f, parts in fields.items():
            np.save(packed / f"{f}.npy", np.concatenate(parts, axis=0))
        text = json.dumps(manifest, indent=1, sort_keys=False)
        (tmp / "manifest.json").write_text(text)
        for p in [*packed.iterdir(), packed, tmp / "manifest.json"]:
            p.chmod(p.stat().st_mode & ~0o222)  # read-only: published sets don't change
        tmp.chmod(0o755)
        os.rename(tmp, set_dir)
    except BaseException:
        _rmtree(tmp)
        raise
    tracked.parent.mkdir(parents=True, exist_ok=True)
    with open(tracked, "x") as f:  # exclusive: never overwrite a tracked manifest
        f.write(text)
    return manifest


def _rmtree(path: Path) -> None:
    for p in [path, *path.rglob("*")]:  # read-only dirs block deleting their entries
        if p.is_dir():
            p.chmod(0o755)
    shutil.rmtree(path, ignore_errors=True)
