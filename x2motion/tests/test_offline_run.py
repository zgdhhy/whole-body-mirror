"""offline run: argument checks, crash/Ctrl+C handling, re-hashing changed sources, cache keys.

The per-clip work is replaced by fakes; manifests/, the dataset and the cache live in tmp_path."""

import dataclasses
import hashlib
import os
import shutil
import time
from pathlib import Path

import pytest

from x2u.core import config as cfg_mod
from x2u.core.robot import load_robot
from x2u.offline import manifest, stages

IDS = ["a", "boom", "c", "d", "e", "f"]


def fake_process(job):
    """Stand-in for stages.process (module level: spawned workers import it by name)."""
    cid, marker = job.row["clip_id"], os.environ.get("X2U_TEST_BOOM_MARKER")
    if cid == "boom":
        if marker:
            Path(marker).touch()
        os._exit(1)  # a segfault / OOM kill: no exception, the worker is just gone
    if marker and cid > "boom":  # clips queued behind "boom" wait until it has started
        deadline = time.monotonic() + 20
        while not Path(marker).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        # ... and until its death has broken the pool (it exits right after the marker), so the clip in
        # flight with it is the only other casualty and the later ones ("f") run in the fresh pool
        time.sleep(0.5)
    return {"clip_id": cid, "status": "ok", "sha": job.row["sha256"]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    rows = []
    for cid in IDS:
        path = data / f"{cid}.bvh"
        path.write_text(f"motion {cid}\n")
        st = path.stat()
        rows.append({"clip_id": cid, "source": "bones_seed", "path": path.name,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "size": st.st_size, "mtime": int(st.st_mtime), "fps": 120, "frames": 1})
    monkeypatch.setattr(manifest, "MANIFEST_DIR", tmp_path / "manifests")
    manifest.write_jsonl(manifest.source_manifest("bones_seed"), rows)
    monkeypatch.setenv("X2U_DATASETS__BONES_SEED", str(data))
    monkeypatch.setenv("X2U_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setattr(stages, "process", fake_process)
    cfg_mod.load_config.cache_clear()
    yield data
    cfg_mod.load_config.cache_clear()


def _manifest(collection="t"):
    return {r["clip_id"]: r for r in manifest.read_jsonl(manifest.clip_manifest(collection))}


def test_run_rejects_bad_arguments(env):
    with pytest.raises(SystemExit, match="--limit must be >= 1"):
        stages.run("t", limit=0, progress=False)
    with pytest.raises(SystemExit, match="--workers must be >= 1"):
        stages.run("t", workers=0, progress=False)
    with pytest.raises(SystemExit, match="unknown clip id.*nope, zzz"):
        stages.run("t", only={"a", "zzz", "nope"}, progress=False)
    assert not manifest.clip_manifest("t").exists()


def test_run_limit_and_only(env):
    res = stages.run("t", only={"c", "d"}, limit=1, workers=1, progress=False)
    assert [r["clip_id"] for r in res] == ["c"]


def test_worker_crash_is_recorded_and_the_run_continues(env, tmp_path, monkeypatch):
    monkeypatch.setenv("X2U_TEST_BOOM_MARKER", str(tmp_path / "boom-started"))
    res = stages.run("t", workers=2, progress=False)
    rows = _manifest()
    assert sorted(rows) == IDS and [r["clip_id"] for r in res] == IDS
    assert rows["boom"]["status"] == "error" and "worker crashed" in rows["boom"]["error"]
    # At most one other clip was in flight with "boom" (recorded as crashed too); the clips
    # still queued ran in a fresh pool.
    failed = [c for c, r in rows.items() if r["status"] != "ok"]
    assert len(failed) <= 2 and all("worker crashed" in rows[c]["error"] for c in failed)
    assert rows["f"]["status"] == "ok"


def test_ctrl_c_keeps_finished_clips(env, monkeypatch):
    def interrupted(job):
        if job.row["clip_id"] == "c":
            raise KeyboardInterrupt
        return {"clip_id": job.row["clip_id"], "status": "ok"}

    monkeypatch.setattr(stages, "process", interrupted)
    manifest.write_jsonl(manifest.clip_manifest("t"), [{"clip_id": "old", "status": "ok"}])
    with pytest.raises(KeyboardInterrupt):
        stages.run("t", workers=1, progress=False)
    assert sorted(_manifest()) == ["a", "boom", "old"]


def test_source_changed_since_ingest_is_rehashed(env, capsys):
    path = env / "a.bvh"
    path.write_text("motion a, edited in place\n")
    res = stages.run("t", only={"a", "c"}, workers=1, progress=False)
    assert res[0]["sha"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rows = {r["clip_id"]: r for r in manifest.read_jsonl(manifest.source_manifest("bones_seed"))}
    assert res[1]["sha"] == rows["c"]["sha256"]
    err = capsys.readouterr().err
    assert "source changed since ingest, re-hashing: a.bvh" in err and "c.bvh" not in err


# ---------------------------------------------------------------- cache keys


def test_stage_keys_cover_robot_config():
    robot = load_robot()
    other_feet = dataclasses.replace(robot, foot_bodies=("left_ankle_roll_link",))
    other_joints = dataclasses.replace(robot, joint_names=robot.joint_names + ("head_yaw_joint",))
    for stage in ("convert", "qc"):
        assert stages.stage_key(stage, robot, "k") != stages.stage_key(stage, other_feet, "k")
    assert stages.stage_key("retarget", robot, "k") != stages.stage_key("retarget", other_joints, "k")
    assert stages.stage_key("retarget", robot, "k") != stages.stage_key("convert", robot, "k")


def test_code_digest_follows_stage_sources(tmp_path, monkeypatch):
    src = tmp_path / "x2u"
    shutil.copytree(stages._SRC, src, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(stages, "_SRC", src)

    def digests():
        stages.code_digest.cache_clear()
        return {s: stages.code_digest(s) for s in stages.STAGE_CODE}

    try:
        before = digests()
        (src / "retarget/limbs.py").write_text((src / "retarget/limbs.py").read_text() + "\n# edit\n")
        after = digests()
        assert after["retarget"] != before["retarget"] and after["qc"] == before["qc"]
        (src / "offline/qc.py").write_text((src / "offline/qc.py").read_text() + "\n# edit\n")
        assert digests()["qc"] != after["qc"]
        monkeypatch.setattr(stages, "LIMB_SEGMENTS", stages.LIMB_SEGMENTS[:-1])
        assert digests()["retarget"] != after["retarget"]
    finally:
        stages.code_digest.cache_clear()
