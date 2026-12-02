"""X2 task definition + source adapter -> a GMR solver (NativeGMR path of AgibotX2-Retargeter:
mink frame tasks, posture task, collision limits in the QP, per-frame joint rate limit)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import mink
import mujoco
import numpy as np

from x2u.core.robot import X2Robot

from .gmr.motion_retarget import GeneralMotionRetargeting
from .limbs import LimbRebuild

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
TASK_PATH = CONFIG_DIR / "x2_task.json"

SIDES = ("left", "right")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_yaw", "wrist_pitch", "wrist_roll")
# Live arm branch recovery (X2Retargeter._recover_arms), tuned on a 15 s PEAR dance video:
# arm direction error mean 21.7 -> 11.2 deg, p95 60 -> 33 deg, flipped-shoulder frames 212 -> 9.
ARM_RECOVERY_THRESHOLD = np.deg2rad(30.0)
ARM_RECOVERY_SOLVES = 2
ARM_RECOVERY_GAIN = 0.5  # switch only if the arm's error at least halves

Frame = dict[str, tuple[np.ndarray, np.ndarray]]  # keypoint -> (pos (3,), quat wxyz (4,))


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class RetargetSpec:
    """A task definition paired with one adapter; ``digest`` keys the stage cache."""

    task: dict
    adapter: dict
    adapter_name: str

    @classmethod
    def load(cls, adapter: str, task_path: Path = TASK_PATH) -> "RetargetSpec":
        return cls(_read(task_path), _read(CONFIG_DIR / "adapters" / f"{adapter}.json"), adapter)

    @cached_property
    def digest(self) -> str:
        blob = json.dumps([self.task, self.adapter], sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    @property
    def bones(self) -> dict[str, str]:
        """keypoint -> source bone name."""
        return {kp: e["bone"] for kp, e in self.adapter["keypoints"].items()}

    def joint_ranges(self, robot: X2Robot) -> np.ndarray:
        """Operating joint ranges (29, 2) rad in robot joint order: the task's ``joint_limits``
        intersected with the training MJCF (ADR 0005). The training model is the outer bound,
        so a limit wider than it is a config error, not a widening."""
        ranges = robot.joint_ranges.copy()
        for name, (lo, hi) in self.task.get("joint_limits", {}).get("rad", {}).items():
            if name not in robot.joint_names:
                raise ValueError(f"joint_limits: {name} is not a joint of the training model")
            k = robot.joint_names.index(name)
            tlo, thi = robot.joint_ranges[k]
            if lo < tlo - 1e-3 or hi > thi + 1e-3 or lo >= hi:
                raise ValueError(f"joint_limits: {name} [{lo}, {hi}] is outside the training "
                                 f"model's [{tlo:.4f}, {thi:.4f}]")
            ranges[k] = max(lo, tlo), min(hi, thi)
        return ranges

    def gmr_config(self) -> dict:
        """Compose GMR's ik config. Human data passed to GMR is keyed by keypoint."""
        t, kps = self.task, self.adapter["keypoints"]
        missing = sorted(set(t["links"].values()) - set(kps))
        if missing:
            raise ValueError(f"adapter {self.adapter_name} lacks keypoints {missing}")

        def table(stage: str) -> dict:
            out = {}
            for link, kp in t["links"].items():
                pos_w, rot_w = t[stage][link]
                e = kps[kp]
                # A source that does not measure a keypoint's orientation (e.g. MediaPipe's wrist
                # twist) says so; the task's rotation weight then has nothing to track (ADR 0006).
                if not e.get("rotation", True):
                    rot_w = 0.0
                out[link] = [kp, pos_w, rot_w, e["pos_offset"], e["rot_offset"]]
            return out

        return {
            "robot_root_name": t["robot_root_link"],
            "human_root_name": t["root_keypoint"],
            "ground_height": 0.0,
            "human_height_assumption": self.adapter["human_height_assumption"],
            "use_ik_match_table1": True,
            "use_ik_match_table2": True,
            "human_scale_table": {kp: e["scale"] for kp, e in kps.items()},
            "ik_match_table1": table("stage1"),
            "ik_match_table2": table("stage2"),
        }


class SmoothLimitTask(mink.Task):
    """soma-retargeter's IKSmoothJointFilter (pipelines/ik_objectives.py), ported to mink.

    Inside ``offset`` rad of a joint limit, a residual (q - c) * s pulls the joint back toward
    its range centre c, with s = 1 - exp(-d^6.5) rising smoothly over the depth d into that band;
    elsewhere it is zero. It keeps arms off the shoulder stops, where the IK otherwise parks
    (ADR 0006). Unlike soma, whose Jacobian is a constant identity, this one is the exact
    derivative: soma's damps the shoulders on every iteration even far from any limit, which made
    fast arm motions lag (74 of 491 clips lost > 5 deg of limb accuracy).
    """

    def __init__(self, model: mujoco.MjModel, spec: dict):
        joints = spec["joints"]  # name -> [mask, offset to lower, offset to upper] (rad)
        ids = [model.joint(name).id for name in joints]
        self.dof = np.array([model.jnt_dofadr[j] for j in ids])
        self.qadr = np.array([model.jnt_qposadr[j] for j in ids])
        lo, hi = model.jnt_range[ids, 0], model.jnt_range[ids, 1]
        self.centre = (lo + hi) / 2
        m = np.array(list(joints.values()), float)
        self.band_lo = lo - self.centre + m[:, 1]  # in centred coordinates
        self.band_hi = hi - self.centre - m[:, 2]
        self.nv = model.nv
        super().__init__(cost=float(spec["weight"]) * m[:, 0], gain=1.0)

    def _terms(self, configuration):
        x = configuration.q[self.qadr] - self.centre
        below, above = x <= self.band_lo, x > self.band_hi
        depth = np.where(below, self.band_lo - x, np.where(above, x - self.band_hi, 0.0))
        side = np.where(below, -1.0, np.where(above, 1.0, 0.0))  # d depth / dx
        return x, depth, side

    def compute_error(self, configuration) -> np.ndarray:
        x, depth, _ = self._terms(configuration)
        return x * -np.expm1(-np.power(depth, 6.5))

    def compute_jacobian(self, configuration) -> np.ndarray:
        x, depth, side = self._terms(configuration)
        decay = np.exp(-np.power(depth, 6.5))
        deriv = (1.0 - decay) + x * decay * 6.5 * np.power(depth, 5.5) * side
        jac = np.zeros((len(self.dof), self.nv))
        jac[np.arange(len(self.dof)), self.dof] = deriv
        return jac


class _NativeGMR(GeneralMotionRetargeting):
    """GMR frame tasks plus a posture task pinning X2's shoulder/waist null spaces and soma's
    smooth limit filter on the shoulders."""

    posture_spec: dict = {}
    smooth_limit_spec: dict | None = None

    def setup_retarget_configuration(self):
        super().setup_retarget_configuration()
        cost = np.full(self.model.nv, float(self.posture_spec.get("default", 0.05)))
        cost[:6] = 0.0
        for j in range(self.model.njnt):
            name = self.model.joint(j).name
            for pattern, value in self.posture_spec.get("match", []):
                if name and pattern in name:
                    cost[self.model.jnt_dofadr[j]] = value
        posture = mink.PostureTask(self.model, cost=cost)
        posture.set_target(self.model.qpos0.copy())
        self.tasks1.append(posture)
        self.tasks2.append(posture)
        if self.smooth_limit_spec:  # model ranges are the operating limits (X2Retargeter)
            smooth = SmoothLimitTask(self.model, self.smooth_limit_spec)
            self.tasks1.append(smooth)
            self.tasks2.append(smooth)


class X2Retargeter:
    """Stateful per-frame retargeter. ``step`` returns qpos (7 + 29,): pos, quat wxyz, joints."""

    def __init__(self, robot: X2Robot, spec: RetargetSpec, human_height: float | None):
        self.robot = robot
        self.spec = spec
        task = spec.task
        self.joint_ranges = spec.joint_ranges(robot)
        # The IK gets its own model copy carrying the operating limits; the shared training
        # model (QC, post-processing) keeps the MJCF ranges.
        model = copy.deepcopy(robot.model)
        for k, name in enumerate(robot.joint_names):
            model.jnt_range[model.joint(name).id] = self.joint_ranges[k]
        solver_cls = type("NativeGMR", (_NativeGMR,), {"posture_spec": task["posture"],
                                                       "smooth_limit_spec": task.get("smooth_limit_filter")})
        self.gmr = solver_cls(model, spec.gmr_config(), actual_human_height=human_height)
        self._add_collision_limit(task["collision"])
        rebuild = task.get("limb_rebuild", {})
        self.limbs = (
            LimbRebuild(self.gmr, rebuild.get("elbow_rest_bend_deg", 20.0))
            if rebuild.get("enabled", False) else None
        )
        self.height_offset = 0.0  # set by prepare_sequence (offline)
        # Live: (ankle rule's pelvis height, dt) -> the pelvis height to use (live/floor.py); None: the rule.
        self.live_pelvis_height = None
        self.last_rule_height: float | None = None  # live: the ankle rule's pelvis height of the last step
        self.velocity_limit = float(task["joint_velocity_limit"])
        self.warm_start_iterations = int(task.get("warm_start_iterations", 20))
        self._previous: np.ndarray | None = None
        self.rate_clipped_frames = 0
        self._arm_qadr = {
            side: np.array([model.jnt_qposadr[model.joint(f"{side}_{j}_joint").id] for j in ARM_JOINTS])
            for side in SIDES
        }
        self._holding_switch = False  # solver sits on a recovered branch the output still approaches
        self.arm_recoveries = 0

    def _add_collision_limit(self, spec: dict) -> None:
        model = self.gmr.model

        def geoms(bodies):
            ids = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies}
            ids.discard(-1)
            return [g for g in range(model.ngeom) if model.geom_bodyid[g] in ids and model.geom_contype[g]]

        pairs = [(geoms(a), geoms(b)) for a, b in spec["pairs"]]
        pairs = [(a, b) for a, b in pairs if a and b]
        if pairs:
            self.gmr.ik_limits.append(
                mink.CollisionAvoidanceLimit(
                    model, pairs, minimum_distance_from_collisions=spec["margin"]
                )
            )

    def warm_start(self, frame: Frame) -> None:
        """Converge on the first frame so clips don't start with a cold-start transient.

        The floating base starts on the pelvis target: from the zero pose, a person facing away
        from +x is a 180 deg turn where the orientation gradient vanishes, and the IK settles with
        crossed legs instead (soma-retargeter blends in from its zero pose for the same reason)."""
        self.gmr.update_targets(_copy(frame))
        pos, quat = self.gmr.scaled_human_data[self.gmr.human_root_name]
        q = self.gmr.configuration.q.copy()
        q[:3], q[3:7] = pos, quat
        self.gmr.configuration.update(q)
        for _ in range(self.warm_start_iterations):
            self.gmr.retarget(_copy(frame))

    def prepare_sequence(self, frames: list[Frame]) -> None:
        """Offline: keep the person's root trajectory (jumps included) and pick one height
        offset that puts the robot's lowest ankle at its rest height in the typical frame."""
        if self.limbs is None:
            return
        gaps = []
        for frame in frames:
            root, robot = self.limbs.robot_space(frame)
            z = self.limbs.root_scale * root[2] + self.limbs.lowest_ankle(robot)
            gaps.append(self.limbs.rest_ankle_height - z)
        self.height_offset = float(np.median(gaps))

    def _rebuild(self, frame: Frame, live: bool, dt: float = 1 / 30) -> Frame:
        if self.limbs is None:
            return _copy(frame)
        root, robot = self.limbs.robot_space(frame)
        if live:  # no reliable root translation: centred pelvis, lowest ankle on the floor
            z = self.limbs.rest_ankle_height - self.limbs.lowest_ankle(robot)
            self.last_rule_height = z
            if self.live_pelvis_height is not None:  # calibrated floor: may rise above the rule when airborne
                z = float(self.live_pelvis_height(z, dt))
            robot_root = np.array([0.0, 0.0, z])
        else:
            robot_root = self.limbs.root_scale * root + np.array([0.0, 0.0, self.height_offset])
        return self.limbs.apply(frame, robot_root, robot)

    def arm_errors(self) -> dict[str, float]:
        """Per arm, the worse of the upper-arm and forearm direction errors (rad) of the current
        solver configuration against the last targets."""
        data, target = self.gmr.configuration.data, self.gmr.scaled_human_data
        out = {}
        for side in SIDES:
            robot = [data.body(f"{side}_{b}").xpos for b in ("shoulder_roll_link", "elbow_link", "wrist_roll_link")]
            human = [np.asarray(target[f"{side}_{k}"][0]) for k in ("shoulder", "elbow", "wrist")]
            worst = 0.0
            for i in range(2):
                a, b = robot[i + 1] - robot[i], human[i + 1] - human[i]
                cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
                worst = max(worst, float(np.arccos(np.clip(cos, -1.0, 1.0))))
            out[side] = worst
        return out

    def _recover_arms(self, frame: Frame, qpos: np.ndarray) -> np.ndarray | None:
        """Live: re-solve an arm that tracks badly from the posture pose; the new solution if it
        is clearly better, else None (solver state restored).

        Continuous IK cannot leave a wrong shoulder branch: after a fast raise it can park an arm
        at shoulder pitch ~100 deg / roll ~170 deg (flipped over the shoulder, elbow bending the
        wrong way) and stay there for seconds while the person's arm hangs down."""
        err = self.arm_errors()
        bad = [s for s in SIDES if err[s] > ARM_RECOVERY_THRESHOLD]
        if not bad:
            return None
        seed = qpos.copy()
        posture = next(t for t in self.gmr.tasks1 if isinstance(t, mink.PostureTask)).target_q
        for side in bad:
            seed[self._arm_qadr[side]] = posture[self._arm_qadr[side]]
        self.gmr.configuration.update(seed)
        for _ in range(ARM_RECOVERY_SOLVES):
            candidate = np.asarray(self.gmr.retarget(_copy(frame)), dtype=np.float64).copy()
        new = self.arm_errors()
        if max(new[s] for s in bad) < ARM_RECOVERY_GAIN * max(err[s] for s in bad):
            self.arm_recoveries += 1
            return candidate
        self.gmr.configuration.update(qpos)
        return None

    def step(self, frame: Frame, dt: float, *, live: bool = False) -> np.ndarray:
        frame = self._rebuild(frame, live, dt)
        if self._previous is None:
            self.warm_start(frame)
        qpos = np.asarray(self.gmr.retarget(_copy(frame)), dtype=np.float64).copy()
        switched = False
        if live:
            recovered = self._recover_arms(frame, qpos)
            if recovered is not None:
                qpos, switched = recovered, True
        if self._previous is not None:
            step = self.velocity_limit * dt
            delta = qpos[7:] - self._previous[7:]
            if np.max(np.abs(delta), initial=0.0) > step:
                qpos[7:] = self._previous[7:] + np.clip(delta, -step, step)
                # After a branch switch the solver stays on the new branch while the rate-limited
                # output travels there; pulled back to the halfway output, it would fall back.
                self._holding_switch = self._holding_switch or switched
                if not self._holding_switch:
                    self.gmr.configuration.update(qpos)
                self.rate_clipped_frames += 1
            else:
                self._holding_switch = False
        self._previous = qpos
        return qpos

    def reset(self) -> None:
        self._previous = None
        self._holding_switch = False
        self.gmr.configuration.update(self.robot.model.qpos0.copy())

    def scaled_targets(self) -> Frame:
        """Human keypoints after GMR scaling/offsets for the last step (QC: robot vs target)."""
        return {k: (np.asarray(p), np.asarray(q)) for k, (p, q) in self.gmr.scaled_human_data.items()}


def _copy(frame: Frame) -> Frame:
    return {k: [np.array(p, float), np.array(q, float)] for k, (p, q) in frame.items()}


def keypoint_frame(spec: RetargetSpec, bone_frame: dict[str, tuple]) -> Frame:
    """Rename a source-bone frame to canonical keypoints using the adapter."""
    return {kp: bone_frame[bone] for kp, bone in spec.bones.items()}


__all__ = ["RetargetSpec", "X2Retargeter", "keypoint_frame"]
