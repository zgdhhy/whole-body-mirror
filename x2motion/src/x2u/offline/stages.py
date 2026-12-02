"""Offline stages with per-clip hash-keyed caching.

  ingest   dataset -> manifests/sources/<source>.jsonl
  retarget source clip -> <cache>/retarget/<key>.npz
  convert  retarget    -> <cache>/convert/<key>.npz    (clip contract) + report
  qc       clip        -> <cache>/qc/<key>.json
Each key hashes the stage's inputs: the previous stage's key (retarget: source sha256, task
definition + adapter digest, MJCF sha256, joint names), the robot config the stage reads
(foot_bodies), a digest of the stage's source code (STAGE_CODE) and a manual bump constant.
The clip manifest manifests/clips/<collection>.jsonl records which cache entries are current.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import multiprocessing
import os
import sys
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from x2u.core.config import load_config
from x2u.core.motion import CLIP_FPS, load_clip, save_clip
from x2u.core.postprocess import finalize_clip
from x2u.core.robot import X2Robot, load_robot, sha256_file

from . import qc
from .manifest import clip_manifest, read_jsonl, source_manifest, write_jsonl

# Manual bumps for changes the code digest can't see (data files, external libraries).
RETARGET_VERSION = 3  # 3: native SOMA bones, soma-derived task, root init (ADR 0006)
CONVERT_VERSION = 2  # 2: clamp to the operating limits (ADR 0005)

# Limb segments compared against the person (angle between robot and human segment
# directions): independent of body proportions, so it measures imitation, not scaling.
#   name, robot start (joint anchor or body), robot end body, human start kp, human end kp
LIMB_SEGMENTS = [
    (f"{s}_{seg}", a, b, ha, hb)
    for s in ("left", "right")
    for seg, a, b, ha, hb in (
        ("upper_arm", f"joint:{s}_shoulder_roll_joint", f"{s}_elbow_link", f"{s}_shoulder", f"{s}_elbow"),
        ("forearm", f"{s}_elbow_link", f"{s}_wrist_roll_link", f"{s}_elbow", f"{s}_wrist"),
        ("thigh", f"{s}_hip_roll_link", f"{s}_knee_link", f"{s}_hip", f"{s}_knee"),
        ("shin", f"{s}_knee_link", f"{s}_ankle_roll_link", f"{s}_knee", f"{s}_ankle"),
    )
]


def segment_angle_errors(model, data, frame) -> np.ndarray:
    def robot_point(ref):
        if ref.startswith("joint:"):
            return data.xanchor[model.joint(ref[6:]).id]
        return data.xpos[model.body(ref).id]

    out = np.empty(len(LIMB_SEGMENTS))
    for i, (_, a, b, ha, hb) in enumerate(LIMB_SEGMENTS):
        r = robot_point(b) - robot_point(a)
        h = np.asarray(frame[hb][0]) - np.asarray(frame[ha][0])
        cos = np.dot(r, h) / (np.linalg.norm(r) * np.linalg.norm(h) + 1e-9)
        out[i] = np.arccos(np.clip(cos, -1.0, 1.0))
    return out


SOURCES = {"bones_seed": {"dataset": "datasets.bones_seed", "glob": "**/*.bvh", "adapter": "bones_seed"}}


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:20]


_SRC = Path(__file__).resolve().parents[1]  # src/x2u
# Source each stage's output depends on (files relative to src/x2u, or "stages.<function>" /
# "stages.<constant>" for parts of this module); a stage key also chains the previous stage's.
STAGE_CODE = {
    "retarget": ("retarget/task.py", "retarget/limbs.py", "retarget/gmr/*.py",
                 "retarget/sources/bones_seed.py", "core/robot.py", "core/rotations.py",
                 "stages.retarget_clip", "stages.segment_angle_errors", "stages.LIMB_SEGMENTS"),
    "convert": ("core/postprocess.py", "core/motion.py", "core/robot.py", "core/rotations.py",
                "stages.convert_clip"),
    "qc": ("offline/qc.py", "core/motion.py", "core/robot.py", "stages.qc_clip"),
}


@lru_cache(maxsize=None)
def code_digest(stage: str) -> str:
    h = hashlib.sha256()
    for dep in STAGE_CODE[stage]:
        h.update(dep.encode())
        if dep.startswith("stages."):
            obj = globals()[dep[7:]]
            h.update((inspect.getsource(obj) if callable(obj) else repr(obj)).encode())
            continue
        files = sorted(_SRC.glob(dep))
        if not files:
            raise FileNotFoundError(f"STAGE_CODE[{stage!r}]: no file matches {dep}")
        for f in files:
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def stage_key(stage: str, robot: X2Robot, *parts) -> str:
    """Cache key of one stage; ``parts`` are its data inputs (previous key, spec digest, ...)."""
    bump = {"retarget": RETARGET_VERSION, "convert": CONVERT_VERSION, "qc": qc.QC_VERSION}[stage]
    robot_cfg = {"retarget": (robot.sha256, robot.joint_names),
                 "convert": (robot.foot_bodies,), "qc": (robot.foot_bodies,)}[stage]
    return _key(stage, *parts, *robot_cfg, bump, code_digest(stage))


# ---------------------------------------------------------------- ingest


def ingest(source: str = "bones_seed") -> list[dict]:
    cfg = load_config()
    spec = SOURCES[source]
    root = cfg.path(spec["dataset"])
    previous = {r["path"]: r for r in read_jsonl(source_manifest(source))}
    rows, seen = [], {}
    for path in sorted(root.glob(spec["glob"])):
        rel = path.relative_to(root).as_posix()
        stat = path.stat()
        old = previous.get(rel)
        if old and old["size"] == stat.st_size and old["mtime"] == int(stat.st_mtime):
            row = old
        else:
            from x2u.retarget.sources.bones_seed import read_bvh

            *_, local_pos, _, frame_time = read_bvh(path)
            row = {
                "path": rel,
                "sha256": sha256_file(path),
                "size": stat.st_size,
                "mtime": int(stat.st_mtime),
                "fps": int(round(1.0 / frame_time)),
                "frames": int(local_pos.shape[0]),
            }
        clip_id = path.stem
        if clip_id in seen:  # same stem in two date folders
            clip_id = f"{Path(rel).parent.name}_{path.stem}"
        seen[clip_id] = rel
        rows.append({**row, "clip_id": clip_id, "source": source})
    write_jsonl(source_manifest(source), rows)
    return rows


# ---------------------------------------------------------------- per-clip processing


@dataclass(frozen=True)
class Job:
    source: str
    row: dict
    adapter: str
    cache_root: str
    dataset_root: str


_ROBOT: X2Robot | None = None


def _robot() -> X2Robot:
    global _ROBOT
    if _ROBOT is None:
        _ROBOT = load_robot()
    return _ROBOT


def retarget_clip(job: Job, spec, robot: X2Robot) -> tuple[str, Path]:
    from x2u.retarget.sources.bones_seed import load_bones_seed, resample_motion
    from x2u.retarget.task import X2Retargeter, keypoint_frame

    key = stage_key("retarget", robot, job.row["sha256"], spec.digest, CLIP_FPS)
    out = Path(job.cache_root) / "retarget" / f"{key}.npz"
    if out.exists():
        return key, out
    motion = resample_motion(load_bones_seed(Path(job.dataset_root) / job.row["path"]), CLIP_FPS)
    rt = X2Retargeter(robot, spec, motion.human_height)
    frames = [keypoint_frame(spec, motion.frame(t)) for t in range(motion.num_frames)]
    rt.prepare_sequence(frames)
    links = list(spec.task["links"])
    body_ids = [robot.model.body(link).id for link in links]
    data = robot.new_data()
    qpos = np.empty((motion.num_frames, robot.model.nq))
    err = np.empty((motion.num_frames, len(links)), np.float32)
    seg_err = np.empty((motion.num_frames, len(LIMB_SEGMENTS)), np.float32)
    import mujoco

    for t, frame in enumerate(frames):
        qpos[t] = rt.step(frame, 1.0 / CLIP_FPS)
        targets = rt.scaled_targets()
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(robot.model, data)
        for i, (link, bid) in enumerate(zip(links, body_ids)):
            err[t, i] = np.linalg.norm(data.xpos[bid] - targets[spec.task["links"][link]][0])
        seg_err[t] = segment_angle_errors(robot.model, data, frame)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp.npz")
    np.savez(tmp, qpos=qpos, link_err=err, link_names=np.array(links), seg_err=seg_err,
             seg_names=np.array([n for n, *_ in LIMB_SEGMENTS]), fps=CLIP_FPS,
             human_height=np.nan if motion.human_height is None else motion.human_height,
             rate_clipped=rt.rate_clipped_frames)
    tmp.replace(out)
    return key, out


def convert_clip(job: Job, rkey: str, rpath: Path, robot: X2Robot, spec) -> tuple[str, Path, dict]:
    key = stage_key("convert", robot, rkey)
    out = Path(job.cache_root) / "convert" / f"{key}.npz"
    report_path = out.with_suffix(".json")
    if out.exists() and report_path.exists():
        return key, out, json.loads(report_path.read_text())
    with np.load(rpath) as r:
        qpos = r["qpos"]
    # GMR qpos: root pos, root quat wxyz (mujoco), joints in model order == robot.joint_names.
    clip, report = finalize_clip(robot, qpos[:, :3], qpos[:, 3:7], qpos[:, 7:], fps=CLIP_FPS,
                                 joint_ranges=spec.joint_ranges(robot))
    save_clip(out, clip, robot.joint_names)
    rep = {"z_shift_m": round(report.z_shift_m, 4), "clamped_deg": report.clamped_deg}
    report_path.write_text(json.dumps(rep))
    return key, out, rep


def qc_clip(job: Job, ckey: str, cpath: Path, rpath: Path, report: dict, robot, spec) -> dict:
    out = Path(job.cache_root) / "qc" / f"{stage_key('qc', robot, ckey)}.json"
    if out.exists():
        return json.loads(out.read_text())
    clip = load_clip(cpath, robot.joint_names)
    with np.load(rpath) as r:
        link_err, link_names, clipped = r["link_err"], [str(x) for x in r["link_names"]], int(r["rate_clipped"])
        seg_err, seg_names = r["seg_err"], [str(x) for x in r["seg_names"]]
    # Every link the task tracks by position: LimbRebuild puts limb and torso targets on X2's
    # own link origins, so their distance is a tracking error.
    stage2 = spec.task["stage2"]
    keep = [i for i, n in enumerate(link_names) if stage2[n][0] > 0]
    metrics = qc.clip_metrics(robot, clip, link_err[:, keep], [link_names[i] for i in keep],
                              clipped, report["clamped_deg"], joint_ranges=spec.joint_ranges(robot))
    p95 = np.rad2deg(np.percentile(seg_err, 95, axis=0))
    metrics["limb_angle_error_mean_deg"] = round(float(np.rad2deg(seg_err.mean())), 2)
    metrics["limb_angle_error_p95_deg"] = round(float(p95.max()), 2)
    metrics["limb_angle_error_p95_worst"] = seg_names[int(p95.argmax())]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics))
    return metrics


def process(job: Job) -> dict:
    """Run retarget -> convert -> qc for one clip; returns its clip-manifest row."""
    from x2u.retarget.task import RetargetSpec

    robot = _robot()
    spec = RetargetSpec.load(job.adapter)
    row = job.row
    base = {"clip_id": row["clip_id"], "source": job.source, "source_path": row["path"],
            "source_sha256": row["sha256"], "backend": "gmr", "adapter": job.adapter,
            "spec_digest": spec.digest, "robot_sha256": robot.sha256}
    try:
        rkey, rpath = retarget_clip(job, spec, robot)
        ckey, cpath, report = convert_clip(job, rkey, rpath, robot, spec)
        metrics = qc_clip(job, ckey, cpath, rpath, report, robot, spec)
    except Exception as exc:  # recorded, not fatal for the batch
        return {**base, "status": "error", "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(limit=3)}
    return {**base, "status": "ok", "retarget_key": rkey, "convert_key": ckey,
            "clip_root": "cache", "clip_path": cpath.relative_to(job.cache_root).as_posix(),
            "frames": int(round(metrics["seconds"] * CLIP_FPS)), "convert": report, "qc": metrics}


FLUSH_S = 30.0  # rewrite the clip manifest at least this often during a run


def _check_source(root: Path, row: dict) -> dict:
    """``row`` with sha256 re-hashed when the file's size or mtime differs from ingest's."""
    path = root / row["path"]
    try:
        stat = path.stat()
    except FileNotFoundError:
        return row  # process() records the error
    if row.get("size") == stat.st_size and row.get("mtime") == int(stat.st_mtime):
        return row
    print(f"x2u: source changed since ingest, re-hashing: {row['path']} "
          "(`x2u offline ingest` refreshes the manifest)", file=sys.stderr)
    return {**row, "sha256": sha256_file(path), "size": stat.st_size, "mtime": int(stat.st_mtime)}


def _failed(job: Job, error: str) -> dict:
    row = job.row
    return {"clip_id": row["clip_id"], "source": job.source, "source_path": row["path"],
            "source_sha256": row["sha256"], "status": "error", "error": error}


def _outcome(fut, job: Job) -> dict:
    exc = fut.exception()
    return fut.result() if exc is None else _failed(job, f"{type(exc).__name__}: {exc}")


def _run_pool(jobs: list[Job], workers: int, done) -> None:
    """``process`` over ``jobs`` in spawned workers, at most ``workers`` clips in flight. A worker
    that dies (segfault, OOM kill) breaks the pool: the clips in flight are recorded as failed
    and a fresh pool continues with the rest."""
    # spawn + single-threaded BLAS: forked workers inheriting BLAS/OpenMP thread pools
    # crash or thrash (32 threads per worker).
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    ctx = multiprocessing.get_context("spawn")
    queue = deque(jobs)
    while queue:
        pool = ProcessPoolExecutor(workers, mp_context=ctx)
        inflight: dict = {}
        try:
            while queue or inflight:
                while queue and len(inflight) < workers:
                    job = queue.popleft()
                    inflight[pool.submit(process, job)] = job
                finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
                if not any(isinstance(f.exception(), BrokenProcessPool) for f in finished):
                    for fut in finished:
                        done(_outcome(fut, inflight.pop(fut)))
                    continue
                wait(inflight)  # the pool fails every clip still in flight
                n = len(inflight)
                for fut, job in inflight.items():
                    if isinstance(fut.exception(), BrokenProcessPool):
                        done(_failed(job, f"worker crashed (segfault or OOM kill?) with {n} clip(s) "
                                          "in flight, this one among them; re-run to retry"))
                    else:
                        done(_outcome(fut, job))
                inflight.clear()
                break
        except BaseException:
            for proc in list((getattr(pool, "_processes", None) or {}).values()):
                proc.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown()


def run(collection: str, source: str = "bones_seed", *, limit: int | None = None,
        only: set[str] | None = None, workers: int | None = None,
        progress: bool = True) -> list[dict]:
    """Process the source's clips and merge their rows into the collection manifest. The
    manifest is also written on Ctrl+C (KeyboardInterrupt is re-raised) and every FLUSH_S."""
    from x2u.core.progress import bar

    if limit is not None and limit < 1:
        raise SystemExit(f"--limit must be >= 1 (got {limit})")
    if workers is not None and workers < 1:
        raise SystemExit(f"--workers must be >= 1 (got {workers})")
    cfg = load_config()
    rows = read_jsonl(source_manifest(source)) or ingest(source)
    if only:
        unknown = sorted(set(only) - {r["clip_id"] for r in rows})
        if unknown:
            raise SystemExit(f"unknown clip id(s), not in manifests/sources/{source}.jsonl: "
                             + ", ".join(unknown))
        rows = [r for r in rows if r["clip_id"] in only]
    if limit is not None:
        rows = rows[:limit]
    root = cfg.path(SOURCES[source]["dataset"])
    rows = [_check_source(root, r) for r in rows]
    jobs = [Job(source, r, SOURCES[source]["adapter"], str(cfg.cache_root), str(root)) for r in rows]
    workers = workers or min(8, max(1, (os.cpu_count() or 2) - 1))  # ~1 GB per worker
    results: dict[str, dict] = {}
    pbar = bar(len(jobs), desc=f"retarget {collection}", unit="clip", enabled=progress)
    errors = 0
    last_flush = time.monotonic()

    def flush():
        # Merge into the collection manifest (clips not processed this run keep their rows).
        merged = {r["clip_id"]: r for r in read_jsonl(clip_manifest(collection))}
        merged.update(results)
        write_jsonl(clip_manifest(collection), [merged[k] for k in sorted(merged)])

    def done(res: dict):
        nonlocal errors, last_flush
        results[res["clip_id"]] = res
        errors += res["status"] != "ok"
        pbar.update()
        pbar.set_postfix_str(f"err={errors} last={res['clip_id']}", refresh=False)
        if time.monotonic() - last_flush > FLUSH_S:
            flush()
            last_flush = time.monotonic()

    try:
        if workers == 1:
            for job in jobs:
                done(process(job))
        else:
            _run_pool(jobs, workers, done)
    finally:
        pbar.close()
        flush()  # also after Ctrl+C: finished clips are kept
    return [results[j.row["clip_id"]] for j in jobs]
