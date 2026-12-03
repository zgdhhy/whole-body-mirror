"""Robot models: an MJCF plus a small robot.yaml with what the arena needs to know about it.

A robot is given as
  * a directory with ``robot.yaml`` (or a single ``*.xml``),
  * a ``robot.yaml`` file, or
  * an MJCF ``*.xml`` file (everything else is inferred).

A model file may inherit the robot configuration from a parent directory containing ``robot.yaml``.

robot.yaml (all keys but ``mjcf`` optional)::

    name: agibot_x2_ultra
    mjcf: scene.xml                 # relative to the yaml
    root_body: pelvis               # default: the body that owns the free joint
    anchor_body: torso_link         # reference frame for anchor observations / metrics (default: root)
    tracked_bodies: [pelvis, ...]   # bodies used by the tracking metrics (default: all bodies)
    untracked_joints: [head_yaw_joint]   # joints a reference may omit: they are held at the default pose
    default_joint_pos: {".*_knee_joint": 0.3}   # regex -> value, or a list in joint order
                                                # default: keyframe "home", else the first keyframe, else qpos0
    soft_joint_limit_factor: 0.9    # reset states are clipped to this fraction of the joint range
    add_floor: auto                 # add a ground plane if the MJCF has none (auto | true | false)
    name_prefix: ""                 # prefix of every body / joint name in the MJCF (e.g. "robot/" in mjlab
                                    # exports); names in this file, in policies and in motions are given without it

    policy:                         # defaults for every policy trained on this robot (see policy.py)
      control_dt: 0.02
      layout: supermimic            # how the observation is built when a policy does not list its inputs
      action: {scale: auto}         # auto: 0.25 * effort limit / kp per joint (mjlab's convention)
    metrics:
      fall_height: 0.25             # fall: |root z - reference root z| above this (m)
      fall_tilt: 0.8                # or |projected gravity z - reference| above this
    variants:                       # physics variants for robustness tests, selected as ROBOT:VARIANT
      heavy: {mass_scale: 1.2}                  # float or {body regex: factor}
      slippery: {friction_scale: 0.5}           # every geom's sliding friction
      soft: {actuator_kp: {".*_knee_joint": 60}, actuator_kd: 2.0}   # position actuators, per joint regex
      damped: {joint_damping: 1.0, joint_armature: {".*": 0.01}}
      v2: {mjcf: scene_v2.xml}                  # another MJCF (any other robot.yaml key can be overridden too)

A variant only changes the simulated robot: policies keep the interface of the base robot (joint order, default
pose, action scale), so ``policy@:heavy`` runs the same controller on a heavier body.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np
import yaml

from policy_arena.core.math_utils import quat_apply_inverse

ROBOT_KEYS = {"name", "mjcf", "root_body", "anchor_body", "tracked_bodies", "untracked_joints", "default_joint_pos",
              "soft_joint_limit_factor", "add_floor", "name_prefix", "policy", "metrics", "variants"}
PHYSICS_KEYS = {"mass_scale", "friction_scale", "actuator_kp", "actuator_kd", "joint_damping", "joint_armature"}
DEFAULT_METRICS = {"fall_height": 0.25, "fall_tilt": 0.8}
ACTION_SCALE_FACTOR = 0.25  # mjlab: action scale = 0.25 * effort_limit / stiffness


@dataclass
class RobotSpec:
    mjcf: Path
    name: str = ""
    root_body: str | None = None
    anchor_body: str | None = None
    tracked_bodies: list[str] | None = None
    untracked_joints: list[str] = field(default_factory=list)  # joints references may omit (held at the default)
    default_joint_pos: dict | list | None = None
    soft_joint_limit_factor: float = 1.0
    add_floor: str | bool = "auto"
    name_prefix: str = ""
    policy: dict = field(default_factory=dict)  # defaults for policies trained on this robot
    metrics: dict = field(default_factory=dict)
    variants: dict = field(default_factory=dict)
    config_dir: Path | None = None  # directory of robot.yaml
    variant: str | None = None  # selected variant
    physics: dict = field(default_factory=dict)  # physics overrides of the selected variant
    extra: dict = field(default_factory=dict)


def find_robot_directory(path: Path) -> Path | None:
    """Find a robot.yaml on the selected model's ancestor path."""
    for directory in (path, *path.parents):
        if (directory / "robot.yaml").is_file():
            return directory
    return None


def resolve_robot_path(reference: str | Path) -> tuple[Path | None, str | None]:
    """Resolve an existing robot path, an optional path:variant, or :variant."""
    path = Path(reference).expanduser()
    if path.exists():
        return path.resolve(), None
    base, separator, variant = str(reference).rpartition(":")
    if separator and variant:
        if not base:
            return None, variant
        path = Path(base).expanduser()
        if path.exists():
            return path.resolve(), variant
    raise FileNotFoundError(f"Robot path does not exist: {reference}")


def find_robot_file(path: str | Path) -> Path:
    """The robot.yaml / MJCF a robot path stands for."""
    p = Path(path).expanduser().resolve()
    if p.is_dir():
        if (p / "robot.yaml").exists():
            return p / "robot.yaml"
        xmls = sorted(p.glob("*.xml"))
        scene = [x for x in xmls if x.stem == "scene"]
        if not xmls:
            raise FileNotFoundError(f"{p}: no robot.yaml and no *.xml")
        return scene[0] if scene else xmls[0]
    if not p.exists():
        raise FileNotFoundError(f"robot {p} not found")
    return p


def _spec_from_dict(d: dict, base: Path, where: Path) -> RobotSpec:
    if "mjcf" not in d:
        raise ValueError(f"{where}: missing 'mjcf'")
    return RobotSpec(
        mjcf=(base / d["mjcf"]).resolve(),
        name=d.get("name", base.name),
        root_body=d.get("root_body"),
        anchor_body=d.get("anchor_body"),
        tracked_bodies=d.get("tracked_bodies"),
        untracked_joints=list(d.get("untracked_joints") or []),
        default_joint_pos=d.get("default_joint_pos"),
        soft_joint_limit_factor=float(d.get("soft_joint_limit_factor", 1.0)),
        add_floor=d.get("add_floor", "auto"),
        name_prefix=d.get("name_prefix", "") or "",
        policy=dict(d.get("policy") or {}),
        metrics=dict(d.get("metrics") or {}),
        variants=dict(d.get("variants") or {}),
        config_dir=base,
        extra={k: v for k, v in d.items() if k not in ROBOT_KEYS},
    )


def load_robot_spec(path: str | Path, variant: str | None = None) -> RobotSpec:
    p = find_robot_file(path)
    if p.suffix in (".yaml", ".yml"):
        d = yaml.safe_load(p.read_text()) or {}
        if not variant:
            return _spec_from_dict(d, p.parent, p)
        variants = d.get("variants") or {}
        if variant not in variants:
            raise ValueError(f"{p}: unknown variant {variant!r} (variants: {sorted(variants) or 'none'})")
        v = dict(variants[variant] or {})
        physics = {k: v.pop(k) for k in list(v) if k in PHYSICS_KEYS}
        unknown = [k for k in v if k not in ROBOT_KEYS]
        if unknown:
            raise ValueError(f"{p}: variant {variant!r}: unknown keys {unknown} (physics: {sorted(PHYSICS_KEYS)}, or robot.yaml keys)")
        merged = {**d, **v}
        if "metrics" in v:
            merged["metrics"] = {**(d.get("metrics") or {}), **(v["metrics"] or {})}
        spec = _spec_from_dict(merged, p.parent, p)
        return replace(spec, name=f"{spec.name}:{variant}", variant=variant, physics=physics)
    if variant:
        raise ValueError(f"{p}: variants need a robot.yaml")
    if p.suffix == ".xml":
        return RobotSpec(mjcf=p, name=p.parent.name if p.stem == "scene" else p.stem)
    raise ValueError(f"unsupported robot path {p}")


def match_names(value, names: list[str], what: str) -> list[tuple[int, float]]:
    """A scalar (every name) or a {regex: value} dict -> [(index, value)]; later patterns win."""
    if value is None:
        return []
    if isinstance(value, (int, float)):
        return [(i, float(value)) for i in range(len(names))]
    if isinstance(value, dict):
        out: dict[int, float] = {}
        for pattern, v in value.items():
            hit = [i for i, n in enumerate(names) if re.fullmatch(pattern, n)]
            if not hit:
                raise ValueError(f"{what}: pattern {pattern!r} matches nothing")
            out.update({i: float(v) for i in hit})
        return sorted(out.items())
    raise TypeError(f"{what}: expected a number or a {{regex: value}} dict, got {value!r}")


def resolve_per_joint(value, joint_names: list[str], default: float | np.ndarray, what: str) -> np.ndarray:
    """A scalar, a list in joint order or a {regex: value} dict -> (J,) array."""
    out = np.broadcast_to(np.asarray(default, dtype=np.float64), (len(joint_names),)).copy()
    if value is None:
        return out
    if isinstance(value, (list, tuple, np.ndarray)):
        if len(value) != len(joint_names):
            raise ValueError(f"{what}: {len(value)} values for {len(joint_names)} joints")
        return np.asarray(value, dtype=np.float64)
    for i, v in match_names(value, joint_names, what):
        out[i] = v
    return out


def _has_floor(spec: mujoco.MjSpec) -> bool:
    return any(g.type in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD) for g in spec.geoms)


def make_absolute_asset_paths(spec: mujoco.MjSpec) -> None:
    """Rewrite mesh / texture / hfield file paths as absolute paths so the spec can be attached elsewhere."""
    base = Path(spec.modelfiledir) if spec.modelfiledir else Path.cwd()
    for items, sub in ((spec.meshes, spec.meshdir), (spec.hfields, spec.meshdir), (spec.textures, spec.texturedir)):
        for it in items:
            f = getattr(it, "file", "")
            if f and not Path(f).is_absolute():
                cand = base / (sub or "") / f
                if not cand.exists():
                    cand = base / f
                it.file = str(cand.resolve())
    spec.meshdir = ""
    spec.texturedir = ""


def _short(name: str, prefix: str) -> str:
    return name[len(prefix):] if prefix and name.startswith(prefix) else name


def apply_physics(s: mujoco.MjSpec, physics: dict, prefix: str = "", what: str = "variant") -> None:
    """Variant overrides on an MjSpec (before compiling). Names are given without the robot's name prefix."""
    if not physics:
        return
    bodies = [b for b in s.bodies if b.name and b.name != "world"]
    for i, f in match_names(physics.get("mass_scale"), [_short(b.name, prefix) for b in bodies], f"{what}.mass_scale"):
        b = bodies[i]
        b.mass *= f
        b.inertia = np.asarray(b.inertia) * f
        b.fullinertia = np.asarray(b.fullinertia) * f
        for g in b.geoms:  # bodies whose inertia comes from their geoms
            if g.mass > 0:
                g.mass *= f
            else:
                g.density *= f
    if physics.get("friction_scale") is not None:
        f = float(physics["friction_scale"])
        for g in s.geoms:  # contacts use the larger friction of the pair: scale the floor too
            fr = np.asarray(g.friction, dtype=np.float64)
            fr[0] *= f
            g.friction = fr
    joints = [j for j in s.joints if j.type in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)]
    jnames = [_short(j.name, prefix) for j in joints]
    for key, attr in (("joint_damping", "damping"), ("joint_armature", "armature")):
        for i, v in match_names(physics.get(key), jnames, f"{what}.{key}"):
            setattr(joints[i], attr, v)
    if physics.get("actuator_kp") is not None or physics.get("actuator_kd") is not None:
        acts = {_short(a.target, prefix): a for a in s.actuators if a.trntype == mujoco.mjtTrn.mjTRN_JOINT}
        names = list(acts)
        for key in ("actuator_kp", "actuator_kd"):
            for i, v in match_names(physics.get(key), names, f"{what}.{key}"):
                a = acts[names[i]]
                bias = np.asarray(a.biasprm, dtype=np.float64)
                if not bias[1] < 0:
                    raise ValueError(f"{what}.{key}: the actuator of {names[i]} is not a position actuator")
                if key == "actuator_kp":
                    gain = np.asarray(a.gainprm, dtype=np.float64)
                    gain[0], bias[1] = v, -v
                    a.gainprm = gain
                else:
                    bias[2] = -v
                a.biasprm = bias


def release_memory() -> None:
    """Give freed heap back to the system, which glibc alone does not: a compiled robot leaves ~1 GB of its spec's
    mesh processing behind, and the show grew from 5 to 10 GB in 20 policy switches. About 0.1 s; without glibc only
    the collection."""
    gc.collect()  # old scenes / specs are in reference cycles
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError, TypeError):
        pass


# POLICY_ARENA_HEADLESS=1: physics only (the evaluation's stage B). Robot models are compiled without their visual
# geoms (and the meshes only they use): ~1/3 less memory for the X2, the same simulation bit for bit.
HEADLESS = os.environ.get("POLICY_ARENA_HEADLESS", "") == "1"


def strip_visual(s: mujoco.MjSpec) -> None:
    """Delete the geoms that take no part in the physics (no contacts, no mass) and the meshes nothing uses then."""
    if s.compiler.inertiafromgeom == mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE:
        return  # every geom's mass counts
    for g in list(s.geoms):
        massless = g.density == 0 and (math.isnan(g.mass) or g.mass == 0)
        if g.contype == 0 and g.conaffinity == 0 and (massless or g.parent.explicitinertial):
            s.delete(g)
    used = {g.meshname for g in s.geoms}
    for m in list(s.meshes):
        if m.name not in used:
            s.delete(m)


def load_mjspec(spec: RobotSpec, headless: bool = False) -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(str(spec.mjcf))
    if headless:
        strip_visual(s)
    make_absolute_asset_paths(s)
    add = spec.add_floor
    if add == "auto":
        add = not _has_floor(s)
    if add:
        s.worldbody.add_geom(name="arena_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
    apply_physics(s, spec.physics, spec.name_prefix, f"{spec.name}")
    return s


class Robot:
    """A compiled physics model of one robot with joint / actuator bookkeeping."""

    def __init__(self, spec: RobotSpec):
        self.spec = spec
        self.name = spec.name or spec.mjcf.stem
        self.config_dir = spec.config_dir
        self.variant = spec.variant
        # The spec is not kept: after compiling it holds ~1 GB of processed meshes (X2: 2 M faces) nothing reads.
        # fresh_mjspec() loads a new one when needed (the display model).
        self.model = load_mjspec(spec, HEADLESS).compile()
        release_memory()
        self.prefix = spec.name_prefix
        m = self.model
        P = self.prefix
        self.metrics = {**DEFAULT_METRICS, **spec.metrics}

        def body_id(n: str) -> int:
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, P + n)

        def short(n: str | None) -> str:
            return _short(n or "", P)

        # Root body and free joint.
        free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
        if spec.root_body is not None:
            self.root_body_id = body_id(spec.root_body)
            if self.root_body_id < 0:
                raise ValueError(f"{self.name}: root body {spec.root_body!r} not found")
        elif free:
            self.root_body_id = int(m.jnt_bodyid[free[0]])
        else:
            raise ValueError(f"{self.name}: no free joint; set root_body in robot.yaml")
        self.root_body_full = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, self.root_body_id)
        self.root_body = short(self.root_body_full)
        root_free = [j for j in free if m.jnt_bodyid[j] == self.root_body_id]
        if not root_free:
            raise ValueError(f"{self.name}: the root body {self.root_body!r} has no free joint (fixed-base robots are not supported)")
        self.free_jnt = root_free[0]
        self.free_qadr = int(m.jnt_qposadr[self.free_jnt])
        self.free_dadr = int(m.jnt_dofadr[self.free_jnt])
        anchor = spec.anchor_body or self.root_body
        self.anchor_body_id = body_id(anchor)
        if self.anchor_body_id < 0:
            raise ValueError(f"{self.name}: anchor body {anchor!r} not found")
        self.anchor_body = anchor

        # Actuated 1-dof joints in model order.
        self.joint_ids = np.array(
            [j for j in range(m.njnt) if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))], dtype=int
        )
        self.joint_names_full = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}" for j in self.joint_ids]
        self.joint_names = [short(n) for n in self.joint_names_full]
        self.qadr = m.jnt_qposadr[self.joint_ids].astype(int)
        self.dadr = m.jnt_dofadr[self.joint_ids].astype(int)
        lim = m.jnt_limited[self.joint_ids].astype(bool) if hasattr(m, "jnt_limited") else np.ones(len(self.joint_ids), bool)
        rng = m.jnt_range[self.joint_ids].copy()
        rng[~lim] = (-np.inf, np.inf)
        self.joint_range = rng
        mid, half = rng.mean(1), (rng[:, 1] - rng[:, 0]) / 2
        f = spec.soft_joint_limit_factor
        self.soft_joint_range = np.where(lim[:, None], np.stack([mid - f * half, mid + f * half], 1), rng)

        # Joint -> actuator (joint transmission only).
        self.joint_actuator = np.full(len(self.joint_ids), -1, dtype=int)
        jpos = {int(j): i for i, j in enumerate(self.joint_ids)}
        for a in range(m.nu):
            if int(m.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT) and int(m.actuator_trnid[a, 0]) in jpos:
                self.joint_actuator[jpos[int(m.actuator_trnid[a, 0])]] = a
        # A position-style actuator has bias -kp*q (biasprm[1] < 0).
        self.actuator_is_position = np.array([m.actuator_biasprm[a, 1] < 0 for a in range(m.nu)], dtype=bool)

        # Default joint pose.
        q0 = m.qpos0[self.qadr].copy()
        if m.nkey > 0:
            k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "home")
            q0 = m.key_qpos[max(k, 0)][self.qadr].copy()
        self.default_joint_pos = resolve_per_joint(spec.default_joint_pos, self.joint_names, q0, "default_joint_pos")
        unknown = [n for n in spec.untracked_joints if n not in self.joint_names]
        if unknown:
            raise ValueError(f"{self.name}: untracked joints not found: {unknown}")
        self.untracked_joints = set(spec.untracked_joints)

        # Bodies used by the metrics.
        if spec.tracked_bodies:
            names = list(spec.tracked_bodies)
        else:  # every body of the robot's kinematic tree
            names = [short(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)) for b in range(1, m.nbody) if m.body_rootid[b] == m.body_rootid[self.root_body_id]]
        ids = [body_id(n) for n in names]
        missing = [n for n, i in zip(names, ids) if i < 0]
        if missing:
            raise ValueError(f"{self.name}: tracked bodies not found: {missing}")
        self.tracked_body_names = list(names)
        self.tracked_body_ids = np.array(ids, dtype=int)
        self.anchor_in_tracked = self.tracked_body_names.index(anchor) if anchor in self.tracked_body_names else -1

    # ------------------------------------------------------------------ helpers

    def joint_index(self, names: list[str], what: str = "") -> np.ndarray:
        """Indices into the robot joint order of the given joint names."""
        pos = {n: i for i, n in enumerate(self.joint_names)}
        missing = [n for n in names if n not in pos]
        if missing:
            raise ValueError(f"{what or 'joints'} not in robot {self.name}: {missing[:6]}{' ...' if len(missing) > 6 else ''}")
        return np.array([pos[n] for n in names], dtype=int)

    def fresh_mjspec(self) -> mujoco.MjSpec:
        """A new, uncompiled copy of this robot's spec (variant applied), e.g. to attach into a display model."""
        return load_mjspec(self.spec)

    def effort_limit(self, idx: np.ndarray) -> np.ndarray:
        """Per-joint effort limit (robot joint indices): actuator force range, joint actuator force range, or the
        control range of a motor times its gear. NaN where none is set."""
        m = self.model
        out = np.full(len(idx), np.nan)
        for k, i in enumerate(idx):
            a, j = self.joint_actuator[i], self.joint_ids[i]
            if a >= 0 and m.actuator_forcelimited[a]:
                out[k] = max(abs(m.actuator_forcerange[a, 0]), abs(m.actuator_forcerange[a, 1]))
            elif hasattr(m, "jnt_actfrclimited") and m.jnt_actfrclimited[j]:
                out[k] = max(abs(m.jnt_actfrcrange[j, 0]), abs(m.jnt_actfrcrange[j, 1]))
            elif a >= 0 and not self.actuator_is_position[a] and m.actuator_ctrllimited[a]:
                out[k] = max(abs(m.actuator_ctrlrange[a, 0]), abs(m.actuator_ctrlrange[a, 1])) * abs(m.actuator_gear[a, 0])
        return out

    def auto_action_scale(self, names: list[str], kp: np.ndarray | None = None, factor: float = ACTION_SCALE_FACTOR) -> np.ndarray:
        """mjlab's action scale ``factor * effort_limit / stiffness`` for the given joints. The stiffness is the
        position actuator's kp, or ``kp`` (policy order) for PD control on motors."""
        idx = self.joint_index(names, "action scale joints")
        m = self.model
        if kp is None:
            act = self.joint_actuator[idx]
            if (act < 0).any() or not self.actuator_is_position[act].all():
                bad = [names[k] for k in range(len(idx)) if act[k] < 0 or not self.actuator_is_position[act[k]]]
                raise ValueError(f"{self.name}: action scale 'auto' needs position actuators (or control: pd with kp); not for {bad[:5]}")
            kp = m.actuator_gainprm[act, 0]
        effort = self.effort_limit(idx)
        bad = [names[k] for k in range(len(idx)) if not (np.isfinite(effort[k]) and kp[k] > 0)]
        if bad:
            raise ValueError(f"{self.name}: action scale 'auto' needs an effort limit (forcerange) and kp > 0 for {bad[:5]}; "
                             "set policy.action.scale in robot.yaml or the policy's yaml")
        return factor * effort / np.asarray(kp, dtype=np.float64)

    def new_data(self) -> mujoco.MjData:
        return mujoco.MjData(self.model)

    def write_state(self, data: mujoco.MjData, root_pos, root_quat, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel) -> None:
        """Set the full state (joint arrays in robot joint order); joint positions are clipped to the soft limits."""
        mujoco.mj_resetData(self.model, data)
        data.qpos[self.free_qadr : self.free_qadr + 3] = root_pos
        data.qpos[self.free_qadr + 3 : self.free_qadr + 7] = root_quat
        data.qpos[self.qadr] = np.clip(joint_pos, self.soft_joint_range[:, 0], self.soft_joint_range[:, 1])
        data.qvel[self.free_dadr : self.free_dadr + 3] = root_lin_vel_w
        data.qvel[self.free_dadr + 3 : self.free_dadr + 6] = quat_apply_inverse(np.asarray(root_quat), np.asarray(root_ang_vel_w))
        data.qvel[self.dadr] = joint_vel
        mujoco.mj_forward(self.model, data)

    # Root state readers (data must be forwarded).
    def root_pos(self, data) -> np.ndarray:
        return data.qpos[self.free_qadr : self.free_qadr + 3].copy()

    def root_quat(self, data) -> np.ndarray:
        return data.qpos[self.free_qadr + 3 : self.free_qadr + 7].copy()

    def root_lin_vel_w(self, data) -> np.ndarray:
        return data.qvel[self.free_dadr : self.free_dadr + 3].copy()

    def root_ang_vel_b(self, data) -> np.ndarray:
        return data.qvel[self.free_dadr + 3 : self.free_dadr + 6].copy()


_ROBOT_CACHE: dict[tuple, Robot] = {}


def load_robot(path: str | Path, variant: str | None = None) -> Robot:
    f = find_robot_file(path)
    spec = load_robot_spec(f, variant or None)
    key = (str(f), f.stat().st_mtime, spec.mjcf.stat().st_mtime, variant or None)
    if key not in _ROBOT_CACHE:
        _ROBOT_CACHE[key] = Robot(spec)
    return _ROBOT_CACHE[key]
