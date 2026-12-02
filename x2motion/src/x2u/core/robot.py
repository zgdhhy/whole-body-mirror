"""The X2 Ultra model: supermimic's training MJCF with the head joints welded (ADR 0004).

Joint order is derived from the model, never written by hand.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import mujoco
import numpy as np

from .config import Config, load_config


class RobotModelMismatch(RuntimeError):
    """The MJCF on disk is not the one this repo's data was built against."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


MODEL_CACHE_VERSION = 1


def read_stl(path: Path) -> np.ndarray:
    """Vertices (N, 3) of a binary or ASCII STL (duplicates kept)."""
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        count = int(np.frombuffer(raw, "<u4", 1, 80)[0])
        if 84 + 50 * count == len(raw):
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(raw, rec, count, 84)["v"].reshape(-1, 3).astype(np.float64)
    verts = [line.split()[1:4] for line in raw.decode(errors="ignore").splitlines()
             if line.strip().startswith("vertex")]
    return np.asarray(verts, dtype=np.float64)


def build_spec(
    mjcf: Path, welded_joints: tuple[str, ...], *, visual: bool = False
) -> mujoco.MjSpec:
    """X2 spec: vendor actuators/sensors dropped, ``welded_joints`` removed (same welding as
    mjlab's ``x2_constants.get_spec``).

    Unless ``visual``, visual geoms are dropped and each collision mesh is replaced by its
    convex hull. MuJoCo collides meshes through their convex hull and the bodies carry
    explicit inertials, so kinematics and collision are unchanged while the model shrinks
    from ~650k mesh vertices (1.6 GB peak to compile) to a few MB.
    """
    spec = mujoco.MjSpec.from_file(str(mjcf))
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for sensor in list(spec.sensors):
        spec.delete(sensor)
    for joint in list(spec.joints):
        if joint.name in welded_joints:
            spec.delete(joint)
    if visual:
        return spec
    from scipy.spatial import ConvexHull

    for geom in list(spec.geoms):
        if geom.contype == 0 and geom.conaffinity == 0:
            spec.delete(geom)
    used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
    meshdir = Path(mjcf).parent / (spec.meshdir or "")
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
            continue
        verts = read_stl(meshdir / mesh.file)
        hull = verts[ConvexHull(verts).vertices]
        mesh.file = ""
        mesh.uservert = hull.flatten()
    return spec


@dataclass
class X2Robot:
    mjcf: Path
    sha256: str
    model: mujoco.MjModel
    joint_names: tuple[str, ...]
    foot_bodies: tuple[str, ...]
    joint_ranges: np.ndarray = field(repr=False)  # (29, 2) rad
    qpos_adr: np.ndarray = field(repr=False)  # (29,) qpos index of each joint
    foot_geoms: np.ndarray = field(repr=False)  # collision geom ids on the feet

    @property
    def num_joints(self) -> int:
        return len(self.joint_names)

    def new_data(self) -> mujoco.MjData:
        return mujoco.MjData(self.model)

    def set_qpos(self, data: mujoco.MjData, root_pos, root_quat_wxyz, joint_pos) -> None:
        data.qpos[:3] = root_pos
        data.qpos[3:7] = root_quat_wxyz
        data.qpos[self.qpos_adr] = joint_pos

    def lowest_foot_z(self, root_pos, root_quat_wxyz, joint_pos) -> np.ndarray:
        """Per-frame height of the lowest foot contact point (sphere bottom), shape (T,)."""
        data = self.new_data()
        m = self.model
        out = np.empty(len(joint_pos))
        radius = m.geom_size[self.foot_geoms, 0]
        for t in range(len(joint_pos)):
            self.set_qpos(data, root_pos[t], root_quat_wxyz[t], joint_pos[t])
            mujoco.mj_kinematics(m, data)
            out[t] = float((data.geom_xpos[self.foot_geoms, 2] - radius).min())
        return out


def load_robot(
    config: Config | None = None, *, check_hash: bool = True, visual: bool = False
) -> X2Robot:
    """The training X2 model. ``visual=True`` keeps render meshes (slow, ~2 GB); otherwise a
    collision-hull model compiled once and cached under <cache_root>/robot/."""
    config = config or load_config()
    mjcf = config.path("robot.mjcf")
    if not mjcf.is_file():
        raise FileNotFoundError(f"X2 MJCF not found: {mjcf} (config robot.mjcf)")
    digest = sha256_file(mjcf)
    expected = config.get("robot.sha256")
    if check_hash and expected and digest != expected:
        raise RobotModelMismatch(
            f"{mjcf} sha256 {digest} != configured {expected}. The training model changed; "
            "update robot.sha256 deliberately and rebuild affected clips."
        )
    welded = tuple(config.get("robot.welded_joints", ()))
    feet = tuple(config.get("robot.foot_bodies", ()))
    cache = None if visual else model_cache_path(config.cache_root, digest, welded)
    return _build(str(mjcf), digest, welded, feet, visual, str(cache) if cache else None)


def model_cache_path(cache_root: Path, digest: str, welded: tuple[str, ...]) -> Path:
    """Compiled hull model: keyed by MJCF content, welded joints, build_spec version and the
    MuJoCo version (MJB is tied to the version that wrote it; envs may differ)."""
    weld = hashlib.sha256("\n".join(sorted(welded)).encode()).hexdigest()[:8]
    return (Path(cache_root) / "robot" / f"{digest[:16]}-hull-v{MODEL_CACHE_VERSION}-w{weld}"
            f"-mj{mujoco.__version__}.mjb")


@lru_cache(maxsize=4)
def _build(
    mjcf: str, digest: str, welded: tuple[str, ...], feet: tuple[str, ...], visual: bool,
    cache: str | None,
) -> X2Robot:
    if cache and Path(cache).is_file():
        model = mujoco.MjModel.from_binary_path(cache)
    else:
        model = build_spec(Path(mjcf), welded, visual=visual).compile()
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            tmp = f"{cache}.{os.getpid()}.tmp"
            mujoco.mj_saveModel(model, tmp)
            os.replace(tmp, cache)
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    if model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"{mjcf}: first joint must be the floating base")
    names = tuple(model.joint(j).name for j in hinges)
    foot_ids = {model.body(b).id for b in feet}
    foot_geoms = np.array(
        [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] in foot_ids and model.geom_contype[g]
        ],
        dtype=int,
    )
    if feet and foot_geoms.size == 0:
        raise ValueError(f"no collision geoms on {feet} in {mjcf}")
    return X2Robot(
        mjcf=Path(mjcf),
        sha256=digest,
        model=model,
        joint_names=names,
        foot_bodies=feet,
        joint_ranges=model.jnt_range[hinges].copy(),
        qpos_adr=model.jnt_qposadr[hinges].copy(),
        foot_geoms=foot_geoms,
    )
