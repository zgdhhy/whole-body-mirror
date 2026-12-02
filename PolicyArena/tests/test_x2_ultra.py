"""AgiBot X2 Ultra package (assets/agibot-x2-ultra): the robot x2motion retargets to and supermimic trains on.

``scene.xml`` is exported from the mjlab training scene by supermimic's ``scripts/export_arena_robot.py``; its
``robot.yaml`` records the sha256 of the source ``x2_ultra.xml``. The cross-project checks run when the sibling
projects are present and fail on drift: re-export (and re-copy into x2motion) after the model changes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from policy_arena.core.robot import Robot, load_robot_spec
from policy_arena.replay.stage import ReplayStage

X2 = Path(__file__).resolve().parents[1] / "assets" / "agibot-x2-ultra"
DESKTOP = Path(__file__).resolve().parents[2]
X2ULTRA = DESKTOP / "x2motion"
X2ULTRA_MODEL = X2ULTRA / "assets" / "robot" / "x2_ultra"
SUPERMIMIC_MODEL = DESKTOP / "supermimic_ws/mjlab_research/src/mjlab/asset_zoo/robots/agibot_x2/xmls"


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load((X2 / "robot.yaml").read_text())


@pytest.fixture(scope="module")
def robot() -> Robot:
    return Robot(load_robot_spec(X2))


def test_training_layout(robot, cfg):
    assert len(robot.joint_names) == 29 and robot.model.nu == 29
    assert not any(n.startswith("head_") for n in robot.joint_names)  # welded, as in training
    assert cfg["policy"]["control_dt"] == pytest.approx(0.02)
    # The explicit training scale is mjlab's 0.25 * effort / kp, as float32.
    exact = np.array([cfg["policy"]["action"]["scale"][n] for n in robot.joint_names])
    assert np.allclose(robot.auto_action_scale(robot.joint_names), exact, rtol=1e-6)


def test_clips_match_the_joint_order_and_limits():
    st = ReplayStage()
    st.add_motions(X2 / "motions" / "test")
    p = st.puppets[0]
    for i in range(len(st.source)):
        st.select(clip_idx=i)
        assert p.error is None, p.error
        s = p.check.summary()
        assert s["joint_frames"] == 0 and s["floor_frames"] == 0, s


@pytest.mark.skipif(not X2ULTRA_MODEL.is_dir(), reason="x2motion not present")
def test_same_model_as_x2motion(cfg):
    src = cfg["source"]["sha256"]
    assert _sha256(X2ULTRA_MODEL / "x2_ultra.xml") == src
    assert yaml.safe_load((X2ULTRA / "config" / "paths.yaml").read_text())["robot"]["sha256"] == src
    meshes = sorted((X2 / "assets").iterdir())
    assert meshes and all(m.read_bytes() == (X2ULTRA_MODEL / "assets" / m.name).read_bytes() for m in meshes)


@pytest.mark.skipif(not SUPERMIMIC_MODEL.is_dir(), reason="supermimic_ws not present")
def test_same_model_as_supermimic_training(cfg):
    assert _sha256(SUPERMIMIC_MODEL / "x2_ultra.xml") == cfg["source"]["sha256"]
