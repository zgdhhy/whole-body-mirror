"""Local robot configuration, interface inference, observation layouts and variants. The first tests use a tiny self-contained robot; the last one checks the real G1
package against the explicit interface SuperMimic exported (skipped without local data)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from policy_arena.arena import Arena, ArenaCfg
from policy_arena.policy import supermimic_layout

ROBOT_XML = """
<mujoco model="biped4">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05"/>
    <body name="base" pos="0 0 0.6">
      <freejoint/>
      <geom type="box" size="0.1 0.1 0.05" mass="2"/>
      <body name="thigh_l" pos="0 0.08 -0.05">
        <joint name="hip_l" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.5"/>
        <body name="shin_l" pos="0 0 -0.25">
          <joint name="knee_l" type="hinge" axis="0 1 0" range="0 2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.3"/>
        </body>
      </body>
      <body name="thigh_r" pos="0 -0.08 -0.05">
        <joint name="hip_r" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.5"/>
        <body name="shin_r" pos="0 0 -0.25">
          <joint name="knee_r" type="hinge" axis="0 1 0" range="0 2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.25" size="0.03" mass="0.3"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="hip_l" kp="50" kv="2" forcerange="-20 20" forcelimited="true"/>
    <position joint="knee_l" kp="80" kv="2" forcerange="-40 40" forcelimited="true"/>
    <position joint="hip_r" kp="50" kv="2" forcerange="-20 20" forcelimited="true"/>
    <position joint="knee_r" kp="80" kv="2" forcerange="-40 40" forcelimited="true"/>
  </actuator>
</mujoco>
"""
JOINTS = ["hip_l", "knee_l", "hip_r", "knee_r"]
J = len(JOINTS)
H, K = 2, 3  # history / future frames of the test policy
OBS_DIMS = {"obs_hist": H * (3 * J + 6), "goal": K * (2 * J + 10) + 9}  # with the anchor terms

PLUGIN = '''
import numpy as np

class Zero:
    """Zero actions (hold the default pose); records the input shapes it was given."""

    def __init__(self, spec, robot):
        self.shapes = None

    def act(self, inputs, agent):
        self.shapes = {k: v.shape for k, v in inputs.items()}
        return np.zeros(len(agent.joint_names))
'''


def _clip(T: int = 61, fps: float = 30.0):
    t = np.arange(T) / fps
    jp = np.tile([0.1, 0.2, 0.1, 0.2], (T, 1)) + 0.05 * np.sin(2 * np.pi * t)[:, None]
    return np.tile([0, 0, 0.55], (T, 1)), np.tile([1.0, 0, 0, 0], (T, 1)), jp


@pytest.fixture()
def lib(tmp_path: Path) -> Path:
    """<tmp>/lib/biped: robot package with a plugin policy, a bare-model-style policy dir, motions and clips."""
    pkg = tmp_path / "lib" / "biped"
    (pkg / "policies" / "zero").mkdir(parents=True)
    (pkg / "motions" / "stand").mkdir(parents=True)
    (pkg / "robot.xml").write_text(ROBOT_XML)
    (pkg / "robot.yaml").write_text(yaml.safe_dump({
        "name": "biped",
        "mjcf": "robot.xml",
        "default_joint_pos": {"knee_.": 0.2, "hip_.": 0.1},
        "policy": {"control_dt": 0.02, "layout": "supermimic", "action": {"scale": "auto"}},
        "metrics": {"fall_height": 0.4, "fall_tilt": 0.9},
        "variants": {"heavy": {"mass_scale": 1.5}, "soft": {"actuator_kp": {"knee_.": 20.0}},
                     "slow": {"policy": {"control_dt": 0.04}, "metrics": {"fall_height": 0.1}}},
    }))
    (pkg / "policies" / "zero" / "zero.py").write_text(PLUGIN)
    (pkg / "policies" / "zero" / "policy.yaml").write_text(yaml.safe_dump(
        {"format": "plugin", "plugin": "zero.py:Zero", "obs_dims": OBS_DIMS}))
    # a second policy given as a single yaml spec, overriding the robot defaults
    (pkg / "policies" / "zero_scaled.yaml").write_text(yaml.safe_dump(
        {"format": "plugin", "plugin": "zero/zero.py:Zero", "obs_dims": OBS_DIMS, "action": {"scale": 0.3}, "name": "scaled"}))
    rp, rq, jp = _clip()
    np.savez(pkg / "motions" / "stand" / "stand.npz", fps=30.0, root_pos=rp, root_quat=rq, joint_pos=jp, joint_names=np.array(JOINTS))
    return tmp_path / "lib"


def test_interface_from_robot_package(lib: Path):
    ar = Arena()
    a = ar.add_policy(lib / "biped" / "policies" / "zero")
    spec = a.spec
    assert spec.robot == lib / "biped" and spec.name == "zero" and spec.layout == "supermimic"
    assert a.joint_names == JOINTS and np.allclose(a.default_joint_pos, [0.1, 0.2, 0.1, 0.2])
    assert np.allclose(a.action_scale, 0.25 * np.array([20, 40, 20, 40]) / np.array([50, 80, 50, 80]))  # auto
    # supermimic layout derived from the input sizes: H = 2, K = 3, anchor terms present
    assert a.input_spec["obs_hist"]["history"] == H
    assert a.input_spec["goal"]["terms"][0]["frames"] == K and a.input_spec["goal"]["terms"][1:] == ["motion_anchor_pos_b", "motion_anchor_ori_b"]
    ar.add_motions(lib / "biped" / "motions" / "stand")
    assert a.error is None
    assert {k: v.shape[-1] for k, v in a.inputs.items()} == OBS_DIMS
    a.step()
    assert a.backend.obj.shapes == {k: (1, v) for k, v in OBS_DIMS.items()}
    # robot metrics feed the fall detection; the arena config overrides them
    assert (a.fall.height, a.fall.tilt) == (0.4, 0.9)
    b = Arena(ArenaCfg(fall_height=0.05)).add_policy(lib / "biped" / "policies" / "zero")
    assert (b.fall.height, b.fall.tilt) == (0.05, 0.9)
    # a policy yaml overrides the robot defaults
    c = Arena().add_policy(lib / "biped" / "policies" / "zero_scaled.yaml")
    assert c.name == "scaled" and np.allclose(c.action_scale, 0.3)


def test_supermimic_layout_sizes():
    for J_, H_, K_, anchor in [(29, 10, 10, False), (29, 1, 5, True), (12, 5, 1, False), (4, 2, 3, True)]:
        dims = {"obs_hist": H_ * (3 * J_ + 6), "goal": K_ * (2 * J_ + 10) + 9 * anchor}
        inp = supermimic_layout(dims, J_)
        assert inp["obs_hist"]["history"] == H_ and inp["goal"]["terms"][0]["frames"] == K_
        assert (len(inp["goal"]["terms"]) == 3) == anchor
    with pytest.raises(ValueError, match="not a multiple of 3J"):
        supermimic_layout({"obs_hist": 931, "goal": 680}, 29)  # a robot with another joint count
    with pytest.raises(ValueError, match="goal has"):
        supermimic_layout({"obs_hist": 930, "goal": 685}, 29)
    with pytest.raises(ValueError, match="expects the inputs"):
        supermimic_layout({"obs": 930}, 29)


def test_supermimic_gencoord_layout_sizes():
    for J_, N_ in [(29, 10), (4, 3)]:
        inp = supermimic_layout({"rep_state": 2 * J_ + 10, "goal": N_ * (2 * J_ + 6)}, J_)
        assert inp["rep_state"]["terms"] == ["root_height", "projected_gravity", "base_lin_vel", "base_ang_vel", "joint_pos", "joint_vel"]
        content, ori = inp["goal"]["terms"]
        assert content["frames"] == ori["frames"] == N_ and content["step"] == ori["step"] == 5
        assert content["features"] == ["joint_pos", "joint_vel"] and ori["features"] == ["root_ori_rel_rot6d"]
    with pytest.raises(ValueError, match="rep_state has"):
        supermimic_layout({"rep_state": 69, "goal": 640}, 29)
    with pytest.raises(ValueError, match="goal has"):
        supermimic_layout({"rep_state": 68, "goal": 641}, 29)


def test_root_ori_rel_rot6d_matches_supermimic():
    """rot6d of conj(robot root) * reference root: the first two columns of the rotation matrix, row-major."""
    from types import SimpleNamespace

    from policy_arena.core.math_utils import quat_mul, quat_to_mat
    from policy_arena.obs import FEATURES

    rng = np.random.default_rng(0)
    unit = lambda q: q / np.linalg.norm(q, axis=-1, keepdims=True)  # noqa: E731
    robot_q, ref_q = unit(rng.standard_normal(4)), unit(rng.standard_normal((3, 4)))
    agent = SimpleNamespace(robot=SimpleNamespace(root_quat=lambda data: robot_q), data=None,
                            ref=SimpleNamespace(root_quat=ref_q))
    got = FEATURES["root_ori_rel_rot6d"](agent, np.arange(3))
    want = np.stack([(quat_to_mat(robot_q).T @ quat_to_mat(q))[:, :2].reshape(-1) for q in ref_q])
    assert np.allclose(got, want)
    same = FEATURES["root_ori_rel_rot6d"](SimpleNamespace(robot=agent.robot, data=None, ref=SimpleNamespace(root_quat=robot_q[None])), np.arange(1))
    assert np.allclose(same, [[1, 0, 0, 1, 0, 0]])
    assert np.allclose(quat_mul(robot_q, robot_q * [1, -1, -1, -1]), [1, 0, 0, 0])


# ---------------------------------------------------------------------- real G1 package (local data)

ROOT = Path(__file__).resolve().parents[1]
G1 = ROOT / "assets" / ("unitree-g1" if (ROOT / "assets" / "unitree-g1").exists() else "g1_mjlab")
ONNX = next((G1 / "policies").glob("**/lafan1_8h_80k.onnx"), G1 / "policies" / "lafan1_8h_80k.onnx")
CLIPS = G1 / "motions" / "test"


