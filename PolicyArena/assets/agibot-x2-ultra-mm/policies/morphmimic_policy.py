"""MorphMimic's motion-interface policy (``policy.onnx`` + ``x2.json`` from morphmimic ``deploy/export_onnx.py``) as a
Policy Arena plugin.

The inputs are built from the simulator the way morphmimic's sim2sim builds them from the robot's encoders and IMU
(numpy port of ``morphmimic/deploy/sim2sim/obs.py``; ``tests/test_morphmimic_x2.py`` checks the port against it):

* ``obs_history`` [H * 93]: H proprioception frames, oldest first (the first frame after a reset fills every slot):
  canonical joint positions minus the default pose, canonical joint velocities, the IMU body's gyro (its own frame)
  and gravity direction, the last raw action;
* ``goal_motion`` [K * 67]: the K reference frames the policy previews (frame t+1 .. t+K at control step t, as
  ``agent.ref.window(agent.frame, K)``): canonical reference joint positions and velocities, the reference anchor
  (torso) path in the heading frame of the window's first root frame, and the reference anchor orientation relative
  to the robot's anchor (rot6d);
* the normalisation statistics (``x2.json`` ``inputs``): the export keeps them as graph inputs.

The network's 29 canonical actions map to native joint targets ``default + scale * sign * a`` (joints without a
canonical slot, the head, are held at the default): the plugin returns the raw native action ``sign * a`` in the
agent's joint order and the robot.yaml's action scale / offset finish it, which ``__init__`` checks against the
export.

Only numpy, onnxruntime and mujoco: it runs in ``arena view`` / ``eval`` on recorded clips and in ``arena show``.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np

PROPRIO_DIM = 93
FRAME_DIM = 67
NUM_CANONICAL = 29
ROOT_SLOT = 0  # tracked body slot of the root (pelvis)
ANCHOR_SLOT = 7  # tracked body slot of the anchor (torso)


# Quaternions (wxyz), broadcasting over leading dims (morphmimic deploy/sim2sim/obs.py).


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack((aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw), axis=-1)


def quat_inv(q: np.ndarray) -> np.ndarray:
    conj = q * np.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)
    return conj / np.sum(q * q, axis=-1, keepdims=True).clip(min=1e-9)


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def yaw_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = np.zeros_like(yaw)
    return np.stack((np.cos(yaw / 2.0), zero, zero, np.sin(yaw / 2.0)), axis=-1)


def rot6d(q: np.ndarray) -> np.ndarray:
    """First two rotation-matrix columns, row-major: [m00, m01, m10, m11, m20, m21]."""
    r, i, j, k = np.moveaxis(q, -1, 0)
    s = 2.0 / np.sum(q * q, axis=-1)
    return np.stack((1 - s * (j * j + k * k), s * (i * j - k * r), s * (i * j + k * r), 1 - s * (i * i + k * k),
                     s * (i * k - j * r), s * (j * k + i * r)), axis=-1)


def goal_frames(q: np.ndarray, qd: np.ndarray, pos: np.ndarray, quat: np.ndarray, robot_anchor_quat: np.ndarray) -> np.ndarray:
    """Motion goal [K * 67] from K canonical reference joint positions / velocities [K, 29] and the tracked body
    poses [K, B, 3] / [K, B, 4] (``rewards_torch.goal_features``, the "reference" anchor)."""
    ref_yaw = yaw_quat(quat[0, ROOT_SLOT])
    origin = np.array([pos[0, ROOT_SLOT, 0], pos[0, ROOT_SLOT, 1], 0.0])
    anchor_pos = quat_apply_inverse(ref_yaw[None], pos[:, ANCHOR_SLOT] - origin)
    anchor_rel = quat_mul(quat_inv(robot_anchor_quat)[None], quat[:, ANCHOR_SLOT])
    return np.concatenate((q, qd, anchor_pos, rot6d(anchor_rel)), axis=-1).reshape(-1).astype(np.float32)


class MorphMimicPolicy:
    """``plugin: morphmimic_policy.py:MorphMimicPolicy`` with ``plugin_args: {deploy: x2.json, model: policy.onnx}``."""

    def __init__(self, spec, robot, deploy: str = "x2.json", model: str = "policy.onnx", threads: int = 1):
        import onnxruntime as ort

        from policy_arena.core.robot import resolve_per_joint

        doc = json.loads((Path(spec.dir) / deploy).read_text())
        const = doc.get("robot", doc)
        self.goal_anchor = doc.get("goal_anchor", "reference")
        if self.goal_anchor != "reference":
            raise ValueError(f"{spec.name}: goal anchor {self.goal_anchor!r} needs the robot's world position; only "
                             "'reference' exports are supported")
        self.native = list(const["native_joint_names"])
        tr = const["translator"]
        self.perm = np.asarray(tr["perm"], dtype=int)
        self.sign = np.asarray(tr["sign"], dtype=np.float64)
        self.offset = np.asarray(tr["offset"], dtype=np.float64)
        self.default_native = np.asarray(const["default_joint_pos"], dtype=np.float64)
        self.tracked = list(const["tracked_bodies"])
        self.robot = robot

        # The simulated robot must be the one the policy was exported for.
        nat = robot.joint_index(self.native, f"{spec.name}: joints of {deploy}")
        if len(nat) != len(robot.joint_names):
            extra = sorted(set(robot.joint_names) - set(self.native))
            raise ValueError(f"{spec.name}: robot {robot.name} has joints {deploy} does not know: {extra}")
        if not np.allclose(robot.default_joint_pos[nat], self.default_native, atol=1e-6):
            raise ValueError(f"{spec.name}: robot {robot.name}'s default_joint_pos differs from {deploy}")
        scale = resolve_per_joint(spec.action.scale if not isinstance(spec.action.scale, str) else None,
                                  robot.joint_names, np.nan, "action.scale")
        if not np.allclose(scale[nat], np.asarray(const["action_scale"], dtype=np.float64), atol=1e-6):
            raise ValueError(f"{spec.name}: action.scale must be {deploy}'s action_scale (set it in robot.yaml)")
        if spec.action.offset != "default" or spec.action.control != "position" or spec.action.clip is not None:
            raise ValueError(f"{spec.name}: needs action {{offset: default, control: position, clip: null}}")
        timing = const["timing"]
        if not np.isclose(robot.model.opt.timestep, timing["physics_dt"]) or \
                not np.isclose(spec.control_dt, timing["physics_dt"] * timing["decimation"]):
            raise ValueError(f"{spec.name}: physics step {robot.model.opt.timestep} / control_dt {spec.control_dt} differ "
                             f"from {deploy} ({timing['physics_dt']} x {timing['decimation']})")
        self.qadr, self.dadr = robot.qadr[nat], robot.dadr[nat]
        self.slots = np.array([robot.tracked_body_names.index(b) for b in self.tracked])

        def body(name: str) -> int:
            i = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, robot.prefix + name)
            if i < 0:
                raise ValueError(f"{spec.name}: body {name!r} not in robot {robot.name}")
            return i

        self.imu_id = body(const["imu_body"])
        self.anchor_id = body(const["anchor_body"])
        self.default_canonical = self.to_canonical(self.default_native)

        options = ort.SessionOptions()
        options.intra_op_num_threads = int(threads)
        self.session = ort.InferenceSession(str(Path(spec.dir) / model), options, providers=["CPUExecutionProvider"])
        inputs = {i.name: i for i in self.session.get_inputs()}
        if "action_motion" not in {o.name for o in self.session.get_outputs()}:
            raise ValueError(f"{spec.name}: {model} has no action_motion output (a human-interface-only export)")
        width = inputs["obs_history"].shape[-1]
        if not isinstance(width, int) or width % PROPRIO_DIM:
            raise ValueError(f"{spec.name}: obs_history width {width} is not a multiple of {PROPRIO_DIM}")
        self.history_length = width // PROPRIO_DIM
        goal = inputs["goal_motion"].shape[-1]
        if not isinstance(goal, int) or goal % FRAME_DIM:
            raise ValueError(f"{spec.name}: goal_motion width {goal} is not a multiple of {FRAME_DIM}")
        self.lookahead_frames = goal // FRAME_DIM
        types = {"tensor(float)": np.float32, "tensor(bool)": bool}
        # Other inputs: the normalisation statistics, zeros for the human interface (its output is not read).
        self.feeds = {name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape], types[i.type])
                      for name, i in inputs.items() if name not in ("obs_history", "goal_motion")}
        self.feeds.update({k: np.asarray(v, np.float32) for k, v in doc.get("inputs", {}).items() if k in self.feeds})
        missing = [k for k in ("obs_mean", "obs_var", "goal_mean", "goal_var") if k in inputs and k not in doc.get("inputs", {})]
        if missing:
            raise ValueError(f"{spec.name}: {deploy} lacks the statistics {missing}")
        self._agent_index: tuple[tuple[str, ...], np.ndarray] | None = None
        self.reset()
        self._run(np.zeros((1, width), np.float32), np.zeros((1, goal), np.float32))  # warm up onnxruntime

    # ------------------------------------------------------------------ helpers

    def to_canonical(self, q: np.ndarray) -> np.ndarray:
        return self.sign * (q[..., self.perm] - self.offset)

    def to_canonical_delta(self, x: np.ndarray) -> np.ndarray:
        return self.sign * x[..., self.perm]

    def _run(self, obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        return self.session.run(["action_motion"], {"obs_history": obs, "goal_motion": goal, **self.feeds})[0][0]

    def _native_in_agent(self, agent) -> np.ndarray:
        """Index of each native joint in the agent's (policy) joint order."""
        names = tuple(agent.joint_names)
        if self._agent_index is None or self._agent_index[0] != names:
            pos = {n: i for i, n in enumerate(names)}
            missing = [n for n in self.native if n not in pos]
            if missing:
                raise ValueError(f"policy joints lack {missing[:5]}")
            self._agent_index = (names, np.array([pos[n] for n in self.native]))
        return self._agent_index[1]

    # ------------------------------------------------------------------ policy interface

    def reset(self) -> None:
        self.frames: np.ndarray | None = None
        self.last_action = np.zeros(NUM_CANONICAL)

    def observation(self, agent) -> tuple[np.ndarray, np.ndarray]:
        """(obs_history [H * 93], goal_motion [K * 67]) of this control step; pushes the history."""
        d = agent.data
        q, dq = d.qpos[self.qadr], d.qvel[self.dadr]
        imu = d.xquat[self.imu_id] / np.linalg.norm(d.xquat[self.imu_id])
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.robot.model, d, mujoco.mjtObj.mjOBJ_XBODY, self.imu_id, vel, 1)
        frame = np.concatenate((self.to_canonical(q) - self.default_canonical, self.to_canonical_delta(dq), vel[:3],
                                quat_apply_inverse(imu, np.array([0.0, 0.0, -1.0])), self.last_action)).astype(np.float32)
        self.frames = np.repeat(frame[None], self.history_length, 0) if self.frames is None else \
            np.concatenate((self.frames[1:], frame[None]), 0)

        ref, nat = agent.ref, self._native_in_agent(agent)
        idx = ref.window(agent.frame, self.lookahead_frames)
        jp = np.asarray(ref.joint_pos[idx])[:, agent.pidx][:, nat]
        jv = np.asarray(ref.joint_vel[idx])[:, agent.pidx][:, nat]
        pos = np.asarray(ref.body_pos_w[idx])[:, self.slots]
        quat = np.asarray(ref.body_quat_w[idx])[:, self.slots]
        goal = goal_frames(self.to_canonical(jp), self.to_canonical_delta(jv), pos, quat, d.xquat[self.anchor_id])
        return self.frames.reshape(-1), goal

    def act(self, inputs, agent) -> np.ndarray:
        obs, goal = self.observation(agent)
        action = self._run(obs[None], goal[None]).astype(np.float64)
        self.last_action = action
        native = np.zeros(len(self.native))
        native[self.perm] = self.sign * action
        raw = np.zeros(len(agent.joint_names))
        raw[self._native_in_agent(agent)] = native
        return raw
