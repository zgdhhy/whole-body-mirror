"""Export clips of a collection as individual npz files for inspection (not a training set).

The files are the clip contract (docs/contracts/clip_npz.md), copied from the cache, under
<output_root>/samples/<name>/{pass,rejected}/<clip_id>.npz with index.json / index.csv listing
source, QC verdict and the main metrics. View them with ``x2u clip view``.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import shutil
from pathlib import Path

import numpy as np

from x2u.core.config import load_config

from . import qc
from .manifest import clip_manifest, read_jsonl, read_list

INDEX_METRICS = ("seconds", "limb_angle_error_mean_deg", "limb_angle_error_p95_deg", "link_error_p95_m",
                 "foot_error_p95_m", "max_limit_dwell_s", "rate_clipped_fraction", "self_collision_fraction",
                 "stance_float_m")


def export_clips(collection: str, *, fraction: float = 1 / 3, seed: int = 0, name: str | None = None,
                 out_root: Path | None = None) -> dict:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    cfg = load_config()
    rows = [r for r in read_jsonl(clip_manifest(collection)) if r.get("status") == "ok"]
    if not rows:
        raise SystemExit(f"no processed clips in {collection}; run `x2u offline run` first")
    rng = np.random.default_rng(seed)
    n = max(1, int(round(len(rows) * fraction)))
    picked = sorted((rows[i] for i in rng.choice(len(rows), n, replace=False)), key=lambda r: r["clip_id"])
    name = name or f"{collection}-{dt.date.today():%Y%m%d}-{round(fraction * 100)}pct-seed{seed}"
    out = (out_root or cfg.output_root / "samples") / name
    out.mkdir(parents=True, exist_ok=False)  # never mix two exports
    th = qc.load_thresholds()
    allow, deny = read_list("allow"), read_list("deny")
    index = []
    for r in picked:
        reasons = qc.failures(r["qc"], th)
        if r["clip_id"] in deny:
            reasons = ["deny list"]
        elif r["clip_id"] in allow:
            reasons = []
        sub = "rejected" if reasons else "pass"
        dst = out / sub / f"{r['clip_id']}.npz"
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(cfg.clip_file(r), dst)
        dwell, dwell_joint = qc.checked_limit_dwell(r["qc"], th)  # exempt joints left out
        index.append({"clip_id": r["clip_id"], "file": f"{sub}/{dst.name}", "qc_pass": not reasons,
                      "reasons": reasons, "source_path": r["source_path"], "frames": r["frames"],
                      **{k: r["qc"].get(k) for k in INDEX_METRICS},
                      "max_limit_dwell_s": dwell, "max_limit_dwell_joint": dwell_joint if dwell else None})
    meta = {"collection": collection, "fraction": fraction, "seed": seed, "num_clips": len(index),
            "num_pass": sum(e["qc_pass"] for e in index), "of_processed": len(rows),
            "spec_digests": sorted({r["spec_digest"] for r in picked}), "qc_thresholds": th,
            "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "clips": index}
    (out / "index.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "file", "qc_pass", "reasons", "source_path", "frames",
                                          *INDEX_METRICS, "max_limit_dwell_joint"])
        w.writeheader()
        for e in index:
            w.writerow({**e, "reasons": "; ".join(e["reasons"])})
    return {**{k: v for k, v in meta.items() if k != "clips"}, "dir": str(out)}
