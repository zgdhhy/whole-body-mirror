"""Reference motions: loading clips from a directory, resampling, mapping onto a robot.

Supported clip files (one clip per file):

* ``.npz`` in the BeyondMimic / SuperMimic layout: ``fps, joint_pos, joint_vel, body_pos_w, body_quat_w,
  body_lin_vel_w, body_ang_vel_w`` (+ optional ``joint_names, body_names``). The root is the robot's root body
  (looked up in ``body_names``) or body 0.
* ``.npz`` generic: ``fps, root_pos, root_quat`` (wxyz) or ``root_rot`` (xyzw), ``joint_pos`` or ``dof_pos``,
  (``root_pos_w`` / ``root_quat_w``, the mjlab MotionLoader / x2motion clip names, are accepted too),
  optional ``joint_names``, ``joint_vel``, ``root_lin_vel_w``, ``root_ang_vel_w``.
* ``.pkl`` from GMR (``fps, root_pos, root_rot`` xyzw, ``dof_pos``). Pickle files can execute code: only load your own.
* ``.csv`` rows ``x y z qx qy qz qw q_1 .. q_J`` (Unitree / LAFAN1 retarget layout), 30 fps unless the directory
  holds a ``fps.txt``.

Without ``joint_names`` the joint columns are assumed to be in the robot's joint order. Missing velocities are
computed by finite differences. A motion source can supply ``fps`` / ``joint_names`` for clips that lack them
through the Python API. For csv clips an explicit ``fps`` takes precedence over ``fps.txt``.
"""

from __future__ import annotations

import pickle
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from policy_arena.core.math_utils import normalize, quat_to_angvel_world, slerp

CLIP_SUFFIXES = (".npz", ".pkl", ".csv")


@dataclass
class Clip:
    name: str
    fps: float
    root_pos: np.ndarray  # (T,3) world
    root_quat: np.ndarray  # (T,4) wxyz
    joint_pos: np.ndarray  # (T,J)
    joint_vel: np.ndarray  # (T,J)
    root_lin_vel_w: np.ndarray  # (T,3)
    root_ang_vel_w: np.ndarray  # (T,3)
    joint_names: list[str] | None = None
    path: Path | None = None
    robot: str | None = None  # robot the clip was made for, when the file records it (npz / pkl ``robot``)

    @property
    def length(self) -> int:
        return int(self.root_pos.shape[0])

    @property
    def duration(self) -> float:
        return (self.length - 1) / self.fps

    def resampled(self, fps: float) -> Clip:
        if abs(fps - self.fps) < 1e-6 * max(fps, 1.0):
            return self
        t_old = np.arange(self.length) / self.fps
        n = int(np.floor(self.duration * fps + 1e-9)) + 1
        t = np.arange(n) / fps
        i0 = np.clip(np.searchsorted(t_old, t, side="right") - 1, 0, self.length - 1)
        i1 = np.minimum(i0 + 1, self.length - 1)
        w = np.where(i1 > i0, (t - t_old[i0]) * self.fps, 0.0)

        def lerp(a):
            ww = w.reshape((-1,) + (1,) * (a.ndim - 1))
            return (1 - ww) * a[i0] + ww * a[i1]

        return replace(
            self,
            fps=fps,
            root_pos=lerp(self.root_pos),
            root_quat=slerp(self.root_quat[i0], self.root_quat[i1], w),
            joint_pos=lerp(self.joint_pos),
            joint_vel=lerp(self.joint_vel),
            root_lin_vel_w=lerp(self.root_lin_vel_w),
            root_ang_vel_w=lerp(self.root_ang_vel_w),
        )


def _finish(name, fps, root_pos, root_quat, joint_pos, joint_names=None, joint_vel=None, lin=None, ang=None, path=None, robot=None) -> Clip:
    fps = float(fps)
    root_pos = np.asarray(root_pos, dtype=np.float64)
    root_quat = normalize(np.asarray(root_quat, dtype=np.float64))
    joint_pos = np.asarray(joint_pos, dtype=np.float64)
    dt = 1.0 / fps
    if len(root_pos) < 2:
        raise ValueError(f"{name}: a clip needs at least 2 frames")
    if joint_vel is None:
        joint_vel = np.gradient(joint_pos, dt, axis=0)
    if lin is None:
        lin = np.gradient(root_pos, dt, axis=0)
    if ang is None:
        ang = quat_to_angvel_world(root_quat, dt)
    return Clip(
        name=name, fps=fps, root_pos=root_pos, root_quat=root_quat, joint_pos=joint_pos,
        joint_vel=np.asarray(joint_vel, dtype=np.float64), root_lin_vel_w=np.asarray(lin, dtype=np.float64),
        root_ang_vel_w=np.asarray(ang, dtype=np.float64),
        joint_names=[str(n) for n in joint_names] if joint_names is not None else None, path=path,
        robot=str(np.asarray(robot).reshape(-1)[0]) if robot is not None else None,
    )


def _scalar(x) -> float:
    return float(np.asarray(x).reshape(-1)[0])


def load_clip(path: str | Path, root_body: str | None = None, fps: float | None = None, joint_names: list[str] | None = None) -> Clip:
    """``fps`` / ``joint_names``: defaults for files that do not store them."""
    p = Path(path)
    name = p.stem
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as d:
            keys = set(d.files)
            fps = _scalar(d["fps"]) if "fps" in keys else (fps or 50.0)
            names = d["joint_names"] if "joint_names" in keys else joint_names
            jp = d["joint_pos"] if "joint_pos" in keys else d["dof_pos"]
            jv = d["joint_vel"] if "joint_vel" in keys else (d["dof_vel"] if "dof_vel" in keys else None)
            robot = d["robot"] if "robot" in keys else None
            if "body_pos_w" in keys:
                r = 0
                if root_body is not None and "body_names" in keys:
                    bn = [str(n) for n in d["body_names"]]
                    if root_body in bn:
                        r = bn.index(root_body)
                lin = d["body_lin_vel_w"][:, r] if "body_lin_vel_w" in keys else None
                ang = d["body_ang_vel_w"][:, r] if "body_ang_vel_w" in keys else None
                return _finish(name, fps, d["body_pos_w"][:, r], d["body_quat_w"][:, r], jp, names, jv, lin, ang, p, robot)
            if "root_quat" in keys:
                q = d["root_quat"]
            elif "root_quat_w" in keys:  # mjlab MotionLoader / x2motion clip
                q = d["root_quat_w"]
            elif "root_rot" in keys:
                q = d["root_rot"][:, [3, 0, 1, 2]]
            else:
                raise ValueError(f"{p}: no root orientation (root_quat / root_quat_w / root_rot / body_quat_w)")
            pos = d["root_pos"] if "root_pos" in keys else d["root_pos_w"]
            lin = d["root_lin_vel_w"] if "root_lin_vel_w" in keys else None
            ang = d["root_ang_vel_w"] if "root_ang_vel_w" in keys else None
            return _finish(name, fps, pos, q, jp, names, jv, lin, ang, p, robot)
    if p.suffix == ".pkl":
        with open(p, "rb") as f:
            d = pickle.load(f)
        q = np.asarray(d["root_rot"])[:, [3, 0, 1, 2]]
        names = d.get("joint_names")
        return _finish(name, d.get("fps", fps or 30), d["root_pos"], q, d["dof_pos"], names if names is not None else joint_names, path=p, robot=d.get("robot"))
    if p.suffix == ".csv":
        a = np.loadtxt(p, delimiter=",", ndmin=2)
        fps_file = p.parent / "fps.txt"
        if fps is None:
            fps = float(fps_file.read_text().strip()) if fps_file.exists() else 30.0
        return _finish(name, fps, a[:, 0:3], a[:, [6, 3, 4, 5]], a[:, 7:], joint_names, path=p)
    raise ValueError(f"unsupported clip file {p}")


def _looks_like_clip(f: Path) -> bool:
    """CSV clips are purely numeric; skip other CSVs (manifests, metadata) in motion directories."""
    if f.suffix != ".csv":
        return True
    try:
        with open(f) as fh:
            first = fh.readline()
        [float(x) for x in first.strip().split(",")]
        return True
    except (OSError, ValueError):
        return False


def _unique_names(files: list[Path], root: Path) -> list[str]:
    """Clip names: the file stem, or for stems found more than once the path below ``root`` without the suffix
    ("a/walk", "b/walk"), with the suffix when that still collides ("a/walk.npz", "a/walk.csv")."""
    names = [f.stem for f in files]
    seen = Counter(names)
    names = [n if seen[n] == 1 else f.relative_to(root).with_suffix("").as_posix() for n, f in zip(names, files)]
    seen = Counter(names)
    return [n if seen[n] == 1 else f.relative_to(root).as_posix() for n, f in zip(names, files)]


class MotionSource:
    """A directory (searched recursively) or a single clip file; clips are loaded lazily and cached.
    Clip names (``names``) are unique within a source: file stems, or paths below the directory for repeated stems.

    ``fps`` / ``joint_names`` are defaults for clips that lack them; ``name`` is the label (default: the file / directory
    name)."""

    def __init__(self, path: str | Path, cache_size: int = 16, fps: float | None = None, joint_names: list[str] | None = None,
                 name: str | None = None):
        self.path = Path(path).expanduser().resolve()
        self.fps = float(fps) if fps else None
        self.joint_names = [str(n) for n in joint_names] if joint_names else None
        self.name = name
        if self.path.is_file():
            self.files = [self.path]
        elif self.path.is_dir():
            self.files = sorted(f for f in self.path.rglob("*") if f.suffix in CLIP_SUFFIXES and f.is_file() and _looks_like_clip(f))
        else:
            raise FileNotFoundError(self.path)
        if not self.files:
            raise FileNotFoundError(f"no clip files ({', '.join(CLIP_SUFFIXES)}) under {self.path}")
        self.names = _unique_names(self.files, self.path if self.path.is_dir() else self.path.parent)
        self._cache: OrderedDict[tuple, Clip] = OrderedDict()
        self._cache_size = cache_size

    def __len__(self) -> int:
        return len(self.files)

    @property
    def label(self) -> str:
        return self.name or self.path.name

    def index(self, name: str) -> int:
        return self.names.index(name)

    def clip(self, i: int, root_body: str | None = None) -> Clip:
        key = (i, root_body)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        c = load_clip(self.files[i], root_body, self.fps, self.joint_names)
        if c.name != self.names[i]:
            c = replace(c, name=self.names[i])
        self._cache[key] = c
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return c
