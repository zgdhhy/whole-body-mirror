"""tools/x2u picks the env per module: .venv for offline/clip (falling back to .venv-live),
.venv-live for video/camera, X2U_VENV relative to the repo or absolute."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "tools" / "x2u"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _env(root: Path, name: str) -> Path:
    exe = root / name / "bin" / "x2u"
    exe.parent.mkdir(parents=True)
    exe.write_text(f'#!/bin/sh\necho "{name} $* venv=${{X2U_VENV-unset}}"\n')
    exe.chmod(0o755)
    return exe


def _run(repo: Path, *args, **env):
    full = {k: v for k, v in os.environ.items() if k != "X2U_VENV"} | env
    return subprocess.run(["bash", str(repo / "tools" / "x2u"), *args], env=full,
                          capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "tools").mkdir()
    shutil.copy2(LAUNCHER, tmp_path / "tools" / "x2u")
    return tmp_path


def test_offline_falls_back_to_venv_live(repo):
    _env(repo, ".venv-live")
    r = _run(repo, "offline", "run")
    assert r.returncode == 0 and r.stdout.strip() == ".venv-live offline run venv=unset"
    assert r.stderr.count("using .venv-live") == 1
    r = _run(repo, "camera", "retarget")
    assert r.stdout.startswith(".venv-live camera") and r.stderr == ""


def test_offline_prefers_venv(repo):
    _env(repo, ".venv-live")
    _env(repo, ".venv")
    r = _run(repo, "clip", "view")
    assert r.stdout.startswith(".venv clip view") and r.stderr == ""


def test_x2u_venv_relative_or_absolute(repo, tmp_path_factory):
    _env(repo, ".venv")
    _env(repo, ".venv-live")
    r = _run(repo, "offline", "report", X2U_VENV=".venv-live")
    assert r.stdout.strip() == ".venv-live offline report venv=unset"
    other = tmp_path_factory.mktemp("elsewhere")
    _env(other, "myenv")
    r = _run(repo, "offline", "report", X2U_VENV=str(other / "myenv"))
    assert r.returncode == 0 and r.stdout.startswith("myenv offline report")


def test_missing_env_is_reported(repo):
    r = _run(repo, "offline", "run")
    assert r.returncode == 1 and ".venv/bin/x2u not found" in r.stderr
