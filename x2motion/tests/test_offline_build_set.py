"""build-set: versions never reused, nothing written on failure, stale task definitions refused.

Everything runs against a tmp manifests/ and output root; the repo's are never touched."""

import json

import numpy as np
import pytest

from x2u.core import config as cfg_mod
from x2u.core.motion import save_clip
from x2u.core.postprocess import finalize_clip
from x2u.core.robot import load_robot
from x2u.offline import build_set as bs
from x2u.offline import manifest
from x2u.retarget.task import RetargetSpec


@pytest.fixture
def env(tmp_path, monkeypatch):
    robot = load_robot()
    monkeypatch.setattr(manifest, "MANIFEST_DIR", tmp_path / "manifests")
    monkeypatch.setenv("X2U_OUTPUT_ROOT", str(tmp_path / "output"))
    cfg_mod.load_config.cache_clear()
    yield tmp_path, robot
    cfg_mod.load_config.cache_clear()


def _clip(robot, frames=20):
    pos = np.tile([0.0, 0.0, 0.7], (frames, 1))
    quat = np.tile([1.0, 0, 0, 0], (frames, 1))
    return finalize_clip(robot, pos, quat, np.zeros((frames, robot.num_joints)))[0]


def _collection(tmp_path, robot, ids, *, spec_digest=None, write=True):
    digest = RetargetSpec.load("bones_seed").digest
    rows = []
    for cid in ids:
        rel = f"clips/{cid}.npz"
        if write:
            (tmp_path / "output" / "clips").mkdir(parents=True, exist_ok=True)
            save_clip(tmp_path / "output" / rel, _clip(robot), robot.joint_names)
        rows.append({"clip_id": cid, "status": "ok", "qc": {"seconds": 2.0},
                     "robot_sha256": robot.sha256, "spec_digest": (spec_digest or {}).get(cid, digest),
                     "source": "bones_seed", "source_path": f"{cid}.bvh", "source_sha256": "0" * 64,
                     "backend": "gmr", "adapter": "bones_seed", "convert_key": cid, "frames": 20,
                     "clip_root": "output", "clip_path": rel})
    manifest.write_jsonl(manifest.clip_manifest("c"), rows)


def _set_entries(tmp_path):
    d = tmp_path / "output" / "sets"
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def test_next_version_spans_output_and_tracked_manifests(tmp_path):
    out, tracked = tmp_path / "out", tmp_path / "tracked"
    (out / "s-v2").mkdir(parents=True)
    tracked.mkdir()
    (tracked / "s-v5.json").write_text("{}")
    (tracked / "other-v9.json").write_text("{}")
    (out / ".s-v7.tmp").mkdir()  # an unfinished build is not a version
    assert bs.next_version("s", out, tracked) == 6
    assert bs.next_version("s", tmp_path / "empty", tmp_path / "none") == 1


def test_fresh_output_does_not_reissue_a_tracked_version(env):
    tmp_path, robot = env
    _collection(tmp_path, robot, ["a", "b"])
    tracked = manifest.sets_manifest_dir() / "s-v1.json"
    tracked.parent.mkdir(parents=True)
    tracked.write_text("published v1")
    m = bs.build_set("s", "c")
    assert m["version"] == 2 and m["total_frames"] == 40
    assert tracked.read_text() == "published v1"
    assert json.loads((manifest.sets_manifest_dir() / "s-v2.json").read_text())["num_clips"] == 2
    packed = tmp_path / "output" / "sets" / "s-v2" / "packed"
    assert json.loads((packed / "motion_names.json").read_text()) == ["a", "b"]
    assert _set_entries(tmp_path) == ["s-v2"]  # no temp dir left behind


def test_existing_tracked_manifest_is_never_overwritten(env, monkeypatch):
    tmp_path, robot = env
    _collection(tmp_path, robot, ["a"])
    tracked = manifest.sets_manifest_dir() / "s-v1.json"
    tracked.parent.mkdir(parents=True)
    tracked.write_text("published v1")
    monkeypatch.setattr(bs, "next_version", lambda *a: 1)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        bs.build_set("s", "c")
    assert tracked.read_text() == "published v1"
    assert _set_entries(tmp_path) == []


def test_missing_clip_files_fail_before_anything_is_written(env):
    tmp_path, robot = env
    _collection(tmp_path, robot, ["a", "b"])
    (tmp_path / "output" / "clips" / "b.npz").unlink()
    for dry_run in (True, False):
        with pytest.raises(SystemExit, match=r"1 of 2 chosen clip files are missing.*\n  b: missing"):
            bs.build_set("s", "c", dry_run=dry_run)
    assert _set_entries(tmp_path) == []
    assert not manifest.sets_manifest_dir().exists()
    # The version was not burnt.
    _collection(tmp_path, robot, ["a", "b"])
    assert bs.build_set("s", "c")["version"] == 1


def test_failure_while_packing_leaves_no_version_dir(env, monkeypatch):
    tmp_path, robot = env
    _collection(tmp_path, robot, ["a"])

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(bs.np, "save", boom)
    with pytest.raises(OSError, match="disk full"):
        bs.build_set("s", "c")
    assert _set_entries(tmp_path) == []
    assert not manifest.sets_manifest_dir().exists()


def test_stale_task_definition_is_refused_unless_allowed(env, capsys):
    tmp_path, robot = env
    _collection(tmp_path, robot, ["a", "b", "c"], spec_digest={"b": "oldspec"})
    with pytest.raises(SystemExit, match=r"1 of 3 chosen clips .*spec_digest oldspec: 1.*--allow-stale"):
        bs.build_set("s", "c", dry_run=True)
    m = bs.build_set("s", "c", allow_stale=True)
    assert "oldspec" in m["spec_digests"] and m["num_clips"] == 3
    assert "--allow-stale" in capsys.readouterr().err
