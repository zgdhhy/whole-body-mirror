"""An agent: one robot driven by a policy in its own physics world (a stage actor, see core/stage.py)."""

from __future__ import annotations

import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np

from policy_arena.core.motion import Clip
from policy_arena.core.reference import RefTrack
from policy_arena.core.robot import Robot, load_robot, resolve_per_joint
from policy_arena.core.stage import PALETTE
from policy_arena.metrics import FallCfg, TrackingMetrics
from policy_arena.obs import ObsGroup
from policy_arena.policy import PolicySpec, load_policy_spec, make_backend, resolve_inputs
from policy_arena.split import drive


class Agent:
    ghost = True  # the display draws the reference pose next to the simulated robot

    def __init__(self, robot: Robot, spec: PolicySpec, name: str | None = None,
                 fall: FallCfg | None = None, reset_on_fall: bool = False, home: Robot | None = None):
        """``robot``: the robot to simulate. ``home``: the robot the policy was trained on, whose interface (joint
        order, default pose, action scale) the policy keeps; default ``robot``."""
        self.robot = robot
        self.id = uuid.uuid4().hex[:12]
        self.episode = 0
        self.inference_ms = deque(maxlen=300)
        self.step_ms = deque(maxlen=300)
        self.action_target: np.ndarray | None = None
        self.action_clipped_fraction: float | None = None
        self.home = home or robot
        self.spec = spec
        self.name = name or spec.name
        self.fall = fall or FallCfg(robot.metrics["fall_height"], robot.metrics["fall_tilt"])
        self.reset_on_fall = reset_on_fall
        self.data = robot.new_data()
        self.color = PALETTE[0]
        self.visible = True
        self.error: str | None = None  # set when the current clip cannot be played
        m = robot.model

        self.control_dt = spec.control_dt
        n = self.control_dt / m.opt.timestep
        self.decimation = int(round(n))
        if self.decimation < 1 or abs(n - self.decimation) > 1e-6:
            raise ValueError(f"{self.name}: control_dt {self.control_dt} is not a multiple of the MJCF timestep {m.opt.timestep}")

        iface = self.home
        names = spec.joint_names or iface.joint_names
        self.joint_names = list(names)
        self.pidx = robot.joint_index(self.joint_names, f"{self.name}: policy joints")
        self.qadr = robot.qadr[self.pidx]
        self.dadr = robot.dadr[self.pidx]
        home_pose = iface.default_joint_pos[iface.joint_index(self.joint_names, f"{self.name}: policy joints")]
        self.default_joint_pos = resolve_per_joint(spec.default_joint_pos, self.joint_names, home_pose, "default_joint_pos")
        nj = len(self.joint_names)
        self.last_action = np.zeros(nj)
        self.prev_action: np.ndarray | None = None
        act = spec.action
        if isinstance(act.offset, str):
            if act.offset not in ("default", "zero"):
                raise ValueError(f"{self.name}: action.offset must be default | zero | values")
            self.action_offset = self.default_joint_pos.copy() if act.offset == "default" else np.zeros(nj)
        else:
            self.action_offset = resolve_per_joint(act.offset, self.joint_names, 0.0, "action.offset")
        self.action_clip = act.clip
        self.actuators = robot.joint_actuator[self.pidx]
        if (self.actuators < 0).any():
            missing = [self.joint_names[i] for i in np.where(self.actuators < 0)[0]]
            raise ValueError(f"{self.name}: no actuator drives joints {missing[:5]}")
        if act.control == "position":
            if not robot.actuator_is_position[self.actuators].all():
                raise ValueError(f"{self.name}: control 'position' needs position actuators; the robot has motors (use control: pd with kp/kd)")
        elif act.control == "pd":
            if act.kp is None or act.kd is None:
                raise ValueError(f"{self.name}: control 'pd' needs action.kp and action.kd")
            self.kp = resolve_per_joint(act.kp, self.joint_names, 0.0, "action.kp")
            self.kd = resolve_per_joint(act.kd, self.joint_names, 0.0, "action.kd")
            self.gear = m.actuator_gear[self.actuators, 0]
            rng = m.actuator_ctrlrange[self.actuators]
            lim = m.actuator_ctrllimited[self.actuators].astype(bool)
            self.ctrl_lo = np.where(lim, rng[:, 0], -np.inf)
            self.ctrl_hi = np.where(lim, rng[:, 1], np.inf)
        else:
            raise ValueError(f"{self.name}: unknown action.control {act.control!r}")
        self.control = act.control
        if isinstance(act.scale, str):
            if act.scale != "auto":
                raise ValueError(f"{self.name}: action.scale must be auto | number | list | {{regex: value}}")
            self.action_scale = iface.auto_action_scale(self.joint_names, self.kp if act.control == "pd" else None)
        else:
            self.action_scale = resolve_per_joint(act.scale, self.joint_names, 1.0, "action.scale")
        self.backend = make_backend(spec, robot)
        self.input_spec = resolve_inputs(spec, self.backend, nj)
        self.backend.check(self.input_spec)
        self.groups = {k: ObsGroup(k, v) for k, v in self.input_spec.items()}
        self.mirror = None  # symmetry.Mirror while ``symmetric``
        self.symmetric = False

        self.ref: RefTrack | None = None
        # ``frame`` is the reference frame the *next* step tracks (mjlab semantics: after a reset at frame f the
        # robot stands in frame f and the target / goal window starts at f + 1); ``start_frame + steps`` is the
        # frame of the robot's current time (what the ghost shows).
        self.frame = 0
        self.start_frame = 0
        self.steps = 0
        self.done = True
        self.inputs: dict[str, np.ndarray] = {}
        self.metrics: TrackingMetrics | None = None

    # ------------------------------------------------------------------ construction helpers

    @classmethod
    def from_policy(cls, path: str | Path, robot: str | Path | None = None, variant: str | None = None, **kw) -> Agent:
        """``robot`` / ``variant``: run on another robot, or on a variant of it (``robot=None, variant=...``: a variant
        of the policy's own robot). Without either the policy runs on its robot, in the variant its yaml names."""
        spec = load_policy_spec(path)
        home = load_robot(spec.robot) if spec.robot is not None else None
        if robot is not None:
            run = load_robot(robot, variant)
        elif home is None:
            raise ValueError(f"{spec.name}: no robot: place robot.yaml above the model, set 'robot:' in its yaml or give a robot path")
        else:
            var = variant or spec.variant
            run = load_robot(spec.robot, var) if var else home
        if run is not home and home is not None and "name" not in kw:  # name it like the CLI: P@ROBOT, P@:VARIANT
            same = run.config_dir is not None and run.config_dir == home.config_dir
            kw["name"] = f"{spec.name}@:{run.variant}" if same else f"{spec.name}@{run.name}"
        return cls(run, spec, home=home, **kw)

    def set_symmetric(self, on: bool) -> None:
        """Symmetrized inference (symmetry.py): the policy averaged with its mirror image. ValueError when the robot,
        the policy's interface or its inputs cannot be mirrored (the agent stays as it was)."""
        if on and self.mirror is None:
            from policy_arena.symmetry import Mirror

            Mirror(self)  # sets self.mirror; the observation terms need a clip (ref) for their sizes
        self.symmetric = bool(on)

    @property
    def kind(self) -> str:
        return self.spec.format

    def clip_rate(self, clip: Clip) -> float:
        """Clips are resampled to the policy's control rate."""
        return 1.0 / self.control_dt

    @property
    def time(self) -> float:
        return self.steps * self.control_dt

    @property
    def ref_index(self) -> int:
        """Reference frame at the robot's current time."""
        return min(self.start_frame + self.steps, self.ref.last) if self.ref is not None else 0

    # ------------------------------------------------------------------ episode

    def set_clip(self, clip: Clip, start_frame: int = 0, ref: RefTrack | Exception | None = None) -> None:
        """Map the clip onto this robot and reset. On an incompatible clip ``error`` is set and the agent idles.
        ``ref``: a precomputed RefTrack for this robot and rate (or the error building it raised)."""
        try:
            if isinstance(ref, Exception):
                raise ref
            self.ref = ref if ref is not None else RefTrack(clip, self.robot, 1.0 / self.control_dt)
            self.error = None
        except ValueError as e:
            self.invalidate_clip(str(e))
            return
        self.reset(start_frame)
        self._check_inputs()

    def invalidate_clip(self, message: str) -> None:
        """Discard measurements belonging to a clip that could not be loaded."""
        self.ref, self.metrics = None, None
        self.error, self.done = message, True
        self.steps, self.frame, self.start_frame = 0, 0, 0
        self.inputs = {}
        self.inference_ms.clear()
        self.step_ms.clear()
        self.action_target = None
        self.action_clipped_fraction = None

    def reset(self, start_frame: int = 0) -> None:
        if self.ref is None:
            return
        f = int(np.clip(start_frame, 0, self.ref.last))
        r = self.ref
        self.robot.write_state(self.data, r.root_pos[f], r.root_quat[f], r.joint_pos[f], r.root_lin_vel_w[f], r.root_ang_vel_w[f], r.joint_vel[f])
        self.start_frame = f
        self.frame = min(f + 1, r.last)
        self._at_end = False
        self.error = None
        self.steps = 0
        self.episode += 1
        self.inference_ms.clear()
        self.step_ms.clear()
        self.action_target = None
        self.action_clipped_fraction = None
        self.done = False
        self.last_action[:] = 0.0
        self.prev_action = None
        self.metrics = TrackingMetrics(self.control_dt, clip_frames=r.T - f)
        for g in self.groups.values():
            g.reset()
        self.backend.reset()
        self.inputs = self._observe()

    def _observe(self) -> dict[str, np.ndarray]:
        values = {key: group.compute(self) for key, group in self.groups.items()}
        if any(not np.isfinite(value).all() for value in values.values()):
            raise ValueError(f"{self.name}: observations contain non-finite values")
        return values

    def _check_inputs(self) -> None:
        shapes = getattr(self.backend, "input_shapes", {})
        for k, v in self.inputs.items():
            want = shapes.get(k)
            if want and isinstance(want[-1], int) and want[-1] != v.shape[-1]:
                detail = ", ".join(f"{n}:{d}" for n, d in self.groups[k].describe(self))
                raise ValueError(f"{self.name}: input {k!r} has {v.shape[-1]} values but the model expects {want[-1]} ({detail})")

    def step(self) -> None:
        """One control step: ``act`` (policy), ``physics`` (simulation), ``settle`` (bookkeeping, next observation).
        Split across processes (show/split.py) the physics runs elsewhere and ``data`` mirrors its state."""
        target = self.act()
        if target is None:
            return
        self.physics(target)
        self.settle()

    def act(self) -> np.ndarray | None:
        """The policy half of a control step: the joint targets of this step (None: the agent idles)."""
        if self.done or self.ref is None:
            return None
        self._step_started = time.perf_counter()
        inference_started = time.perf_counter()
        if self.symmetric:
            raw = self.mirror.act(self.backend, self.inputs, self)
        else:
            raw = np.asarray(self.backend(self.inputs, self))
        self.inference_ms.append((time.perf_counter() - inference_started) * 1000)
        if raw.ndim != 1 or not np.isfinite(raw).all():
            raise ValueError(f"{self.name}: policy actions must be a finite one-dimensional vector")
        if raw.shape[0] != len(self.joint_names):
            raise ValueError(f"{self.name}: policy returned {raw.shape[0]} actions for {len(self.joint_names)} joints")
        self.prev_action = self.last_action.copy()
        self.last_action = raw.astype(np.float64)
        a = raw if self.action_clip is None else np.clip(raw, self.action_clip[0], self.action_clip[1])
        target = self.action_offset + self.action_scale * a
        self.action_target = target.copy()
        self.action_clipped_fraction = float(np.mean(a != raw)) if self.action_clip is not None else None
        self._raw = raw
        return target

    def physics(self, target: np.ndarray) -> None:
        drive(self.robot.model, self.data, self, target)

    def settle(self) -> None:
        """After the physics of the step ``act`` started (``data`` holds the new state)."""
        started, f, raw = self._step_started, self.frame, self._raw
        self.steps += 1
        fell = self.metrics.update(self, f, raw, self.prev_action, self.fall)
        if fell and self.reset_on_fall:
            self.done = True
            self.step_ms.append((time.perf_counter() - started) * 1000)
            return
        if self.frame >= self.ref.last:  # as mjlab: the last frame is tracked twice, then the clip ends
            if self._at_end:
                self.done = True
                self.step_ms.append((time.perf_counter() - started) * 1000)
                return
            self._at_end = True
        else:
            self.frame += 1
        self.inputs = self._observe()
        self.step_ms.append((time.perf_counter() - started) * 1000)
