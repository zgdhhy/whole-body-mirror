"""A clip mapped onto a robot at a fixed control rate, with forward kinematics of the tracked bodies."""

from __future__ import annotations

import mujoco
import numpy as np

from policy_arena.core.math_utils import quat_apply_inverse
from policy_arena.core.motion import Clip
from policy_arena.core.robot import Robot


class IncompatibleClip(ValueError):
    pass


# A reference whose lowest collision point sits deeper than this below the floor in the median frame is reported:
# the whole clip is sunk into the ground (made for another robot, or a root-height offset). Brief contacts of
# crawling / getting-up clips do not move the median.
GROUND_WARN_DEPTH = 0.03


def _ground_check(model: mujoco.MjModel, data: mujoco.MjData, root_body_id: int) -> tuple[np.ndarray, float] | None:
    """Collision geoms of the robot and the height of the highest horizontal floor plane; ``None`` without a plane
    (height fields and uneven terrain are not checked). ``data`` must hold the kinematics of any pose."""
    robot = model.body_rootid[model.geom_bodyid] == model.body_rootid[root_body_id]
    colliding = (model.geom_contype | model.geom_conaffinity) != 0
    planes = np.flatnonzero(~robot & colliding & (model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
    planes = [g for g in planes if data.geom_xmat[g, 8] > 0.999]  # normal (local z) pointing up
    geoms = np.flatnonzero(robot & colliding)
    if not planes or not len(geoms):
        return None
    return geoms, float(max(data.geom_xpos[g, 2] for g in planes))


def _lowest_point(model: mujoco.MjModel, data: mujoco.MjData, geoms: np.ndarray) -> float:
    """World height of the lowest point of the geoms: exact for spheres and capsules, bounding box otherwise."""
    up = data.geom_xmat[geoms].reshape(-1, 3, 3)[:, 2, :]  # z components of the geom axes
    z = data.geom_xpos[geoms, 2]
    size, kind = model.geom_size[geoms], model.geom_type[geoms]
    aabb = model.geom_aabb[geoms]
    low = z + (up * aabb[:, :3]).sum(1) - (np.abs(up) * aabb[:, 3:]).sum(1)
    sphere = kind == mujoco.mjtGeom.mjGEOM_SPHERE
    low[sphere] = z[sphere] - size[sphere, 0]
    capsule = kind == mujoco.mjtGeom.mjGEOM_CAPSULE
    low[capsule] = z[capsule] - np.abs(up[capsule, 2]) * size[capsule, 1] - size[capsule, 0]
    return float(low.min())


def body_link_velocities(model: mujoco.MjModel, data: mujoco.MjData, body_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World-frame (linear at the body origin, angular) velocities of bodies; needs mj_comVel (or mj_forward)."""
    cvel = data.cvel[body_ids]  # [ang, lin] about subtree_com of the kinematic-tree root
    ang = cvel[:, :3]
    com = data.subtree_com[model.body_rootid[body_ids]]
    lin = cvel[:, 3:] + np.cross(ang, data.xpos[body_ids] - com)
    return lin, ang


def map_joints(robot: Robot, names, what: str = "reference") -> tuple[np.ndarray, np.ndarray]:
    """Source column of each robot joint, and which robot joints the source lacks but may omit (the robot's
    ``untracked_joints``: they are held at the default pose). Other missing joints raise ``IncompatibleClip``."""
    src = {n: i for i, n in enumerate(names)}
    untracked = getattr(robot, "untracked_joints", set())
    missing = [n for n in robot.joint_names if n not in src and n not in untracked]
    if missing:
        raise IncompatibleClip(f"{what} lacks joints of robot {robot.name}: {missing[:5]}{' ...' if len(missing) > 5 else ''}")
    fill = np.array([n not in src for n in robot.joint_names], dtype=bool)
    return np.array([src.get(n, 0) for n in robot.joint_names], dtype=int), fill


def robot_joints(robot: Robot, idx: np.ndarray, fill: np.ndarray, joint_pos: np.ndarray, joint_vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Source joint arrays (..., J_src) -> robot joint order (..., J), untracked joints at the default pose."""
    q = np.asarray(joint_pos)[..., idx].astype(np.float64)
    qd = np.asarray(joint_vel)[..., idx].astype(np.float64)
    if fill.any():
        q[..., fill] = robot.default_joint_pos[fill]
        qd[..., fill] = 0.0
    return q, qd


class FrameFK:
    """Kinematics of one reference frame on a robot: tracked bodies + anchor (last row) poses and velocities, and
    the depth of the lowest collision point below the floor (NaN when the floor is not checked)."""

    def __init__(self, robot: Robot):
        self.robot = robot
        self.model = m = robot.model
        self.data = mujoco.MjData(m)
        self.ids = np.concatenate([robot.tracked_body_ids, [robot.anchor_body_id]])
        mujoco.mj_kinematics(m, self.data)
        self.ground = _ground_check(m, self.data, robot.root_body_id)

    def qpos_qvel(self, root_pos, root_quat, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel) -> tuple[np.ndarray, np.ndarray]:
        """Full qpos / qvel rows (..., nq) / (..., nv) in the robot's layout (joint arrays in robot order)."""
        r, m = self.robot, self.model
        root_quat = np.asarray(root_quat, dtype=np.float64)
        lead = root_quat.shape[:-1]
        qpos = np.broadcast_to(m.qpos0, (*lead, m.nq)).copy()
        qpos[..., r.free_qadr : r.free_qadr + 3] = root_pos
        qpos[..., r.free_qadr + 3 : r.free_qadr + 7] = root_quat
        qpos[..., r.qadr] = joint_pos
        qvel = np.zeros((*lead, m.nv))
        qvel[..., r.free_dadr : r.free_dadr + 3] = root_lin_vel_w
        qvel[..., r.free_dadr + 3 : r.free_dadr + 6] = quat_apply_inverse(root_quat, np.asarray(root_ang_vel_w, dtype=np.float64))
        qvel[..., r.dadr] = joint_vel
        return qpos, qvel

    def __call__(self, qpos: np.ndarray, qvel: np.ndarray):
        m, d, ids = self.model, self.data, self.ids
        d.qpos[:] = qpos
        d.qvel[:] = qvel
        mujoco.mj_kinematics(m, d)
        pen = np.nan if self.ground is None else self.ground[1] - _lowest_point(m, d, self.ground[0])
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        lin, ang = body_link_velocities(m, d, ids)
        return d.xpos[ids].copy(), d.xquat[ids].copy(), lin, ang, pen


class RefTrack:
    def __init__(self, clip: Clip, robot: Robot, fps: float):
        self.clip_name = clip.name
        self.clip_robot = clip.robot
        self.robot = robot
        c = clip.resampled(fps)
        self.fps = fps
        if c.joint_names is not None:
            idx, fill = map_joints(robot, list(c.joint_names), f"clip {clip.name}")
        else:
            if c.joint_pos.shape[1] != len(robot.joint_names):
                raise IncompatibleClip(f"clip {clip.name} has {c.joint_pos.shape[1]} joints, robot {robot.name} has {len(robot.joint_names)} (and the clip has no joint_names)")
            idx, fill = np.arange(len(robot.joint_names)), np.zeros(len(robot.joint_names), dtype=bool)
        self.root_pos = c.root_pos
        self.root_quat = c.root_quat
        self.root_lin_vel_w = c.root_lin_vel_w
        self.root_ang_vel_w = c.root_ang_vel_w
        self.joint_pos, self.joint_vel = robot_joints(robot, idx, fill, c.joint_pos, c.joint_vel)
        self.T = c.length
        self.last = self.T - 1

        # Full qpos / qvel in the robot's layout and tracked-body kinematics.
        fk = FrameFK(robot)
        self.qpos, self.qvel = fk.qpos_qvel(self.root_pos, self.root_quat, self.joint_pos, self.root_lin_vel_w,
                                            self.root_ang_vel_w, self.joint_vel)
        B = len(fk.ids)
        pos = np.zeros((self.T, B, 3))
        quat = np.zeros((self.T, B, 4))
        lin = np.zeros((self.T, B, 3))
        ang = np.zeros((self.T, B, 3))
        # Depth of the robot's lowest collision point below the floor per frame (negative: above), NaN unchecked.
        self.ground_penetration = np.full(self.T, np.nan)
        for t in range(self.T):
            pos[t], quat[t], lin[t], ang[t], self.ground_penetration[t] = fk(self.qpos[t], self.qvel[t])
        self.body_pos_w, self.body_quat_w = pos[:, :-1], quat[:, :-1]
        self.body_lin_vel_w, self.body_ang_vel_w = lin[:, :-1], ang[:, :-1]
        self.anchor_pos_w, self.anchor_quat_w = pos[:, -1], quat[:, -1]
        self.warning = self._ground_warning()

    def _ground_warning(self) -> str | None:
        pen = self.ground_penetration
        if np.isnan(pen).all() or np.median(pen) <= GROUND_WARN_DEPTH:
            return None
        msg = (f"警告：动作 {self.clip_name} 在机器人 {self.robot.name} 上整体低于地面，"
               f"中位帧穿入 {np.median(pen) * 100:.1f} cm（最深 {pen.max() * 100:.1f} cm，"
               f"{np.mean(pen > GROUND_WARN_DEPTH) * 100:.0f}% 的帧超过 {GROUND_WARN_DEPTH * 100:.0f} cm）")
        hint = (f"该动作文件标注的机器人是 '{self.clip_robot}'，可能不是为当前机器人重定向的" if self.clip_robot
                else "请确认该动作已重定向到当前机器人，或检查根部高度是否有偏移")
        return f"{msg}；{hint}"

    @property
    def ground_depth(self) -> float | None:
        """Median depth (m) of the reference below the floor when it triggered the warning."""
        return float(np.median(self.ground_penetration)) if self.warning else None

    def window(self, frame: int, k: int, step: int = 1) -> np.ndarray:
        """Frame indices frame, frame+step, ... (k of them), clamped at the last frame."""
        return np.minimum(frame + step * np.arange(k), self.last)


class _Ring:
    """A view of a ring buffer addressed by absolute frame index (first axis); other axes index as usual."""

    def __init__(self, track: LiveRefTrack, buf: np.ndarray):
        self.track, self.buf = track, buf

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.buf[(self.track.slot(key[0]), *key[1:])]
        return self.buf[self.track.slot(key)]

    @property
    def shape(self) -> tuple[int, ...]:
        return (self.track.T, *self.buf.shape[1:])


class LiveRefTrack:
    """A reference that grows while it is tracked (a live stream): ``RefTrack``'s attributes over a ring buffer of
    the last ``capacity`` frames, addressed by absolute frame index (``first`` .. ``last``). Frames are appended in
    the robot's joint order; each append runs the forward kinematics of that frame."""

    ARRAYS = ("root_pos", "root_quat", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel", "qpos", "qvel",
              "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "anchor_pos_w", "anchor_quat_w",
              "ground_penetration")

    def __init__(self, robot: Robot, fps: float, capacity: int = 256, name: str = "live"):
        self.robot, self.fps, self.capacity = robot, fps, int(capacity)
        self.clip_name, self.clip_robot, self.warning = name, None, None
        self.fk = FrameFK(robot)
        m, C, J, B = robot.model, self.capacity, len(robot.joint_names), len(robot.tracked_body_ids)
        shapes = {"root_pos": (3,), "root_quat": (4,), "root_lin_vel_w": (3,), "root_ang_vel_w": (3,), "joint_pos": (J,),
                  "joint_vel": (J,), "qpos": (m.nq,), "qvel": (m.nv,), "body_pos_w": (B, 3), "body_quat_w": (B, 4),
                  "body_lin_vel_w": (B, 3), "body_ang_vel_w": (B, 3), "anchor_pos_w": (3,), "anchor_quat_w": (4,),
                  "ground_penetration": ()}
        self._bufs = {k: np.zeros((C, *shapes[k])) for k in self.ARRAYS}
        for k, buf in self._bufs.items():
            setattr(self, k, _Ring(self, buf))
        self.T = 0
        self._first = 0  # oldest frame still held (a truncate keeps it: the slots before it hold dropped frames)

    @property
    def last(self) -> int:
        return self.T - 1

    @property
    def first(self) -> int:
        return self._first

    @property
    def ground_depth(self) -> float | None:
        return None

    def slot(self, index):
        """Ring slot of an absolute frame index (an int or an integer array)."""
        a = np.asarray(index)
        if a.dtype.kind not in "iu":
            raise TypeError(f"frame indices must be integers, got {a.dtype}")
        if a.size and (a.min() < self.first or a.max() > self.last):
            raise IndexError(f"frame {a.min() if a.min() < self.first else a.max()} is outside {self.first}..{self.last}")
        out = a % self.capacity
        return int(out) if out.ndim == 0 else out

    def clear(self) -> None:
        self.T = self._first = 0

    def truncate(self, last: int) -> None:
        """Forget the frames after ``last`` (the next append continues from there). ``first`` stays: once the ring has
        wrapped, the slots of the frames before it were overwritten by the frames dropped here."""
        self.T = max(min(self.T, last + 1), 0)
        self._first = min(self._first, self.T)

    def append(self, root_pos, root_quat, joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w) -> int:
        """Add one frame (joint arrays in the robot's joint order); returns its absolute index."""
        self._write(self.T % self.capacity, root_pos, root_quat, joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w)
        self.T += 1
        self._first = max(self._first, self.T - self.capacity)
        return self.T - 1

    def replace(self, index: int, root_pos, root_quat, joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w) -> None:
        """Rewrite the held frame ``index`` (its forward kinematics again)."""
        self._write(self.slot(int(index)), root_pos, root_quat, joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w)

    def _write(self, i: int, root_pos, root_quat, joint_pos, joint_vel, root_lin_vel_w, root_ang_vel_w) -> None:
        qpos, qvel = self.fk.qpos_qvel(root_pos, root_quat, joint_pos, root_lin_vel_w, root_ang_vel_w, joint_vel)
        pos, quat, lin, ang, pen = self.fk(qpos, qvel)
        b = self._bufs
        for k, v in (("root_pos", root_pos), ("root_quat", root_quat), ("root_lin_vel_w", root_lin_vel_w),
                     ("root_ang_vel_w", root_ang_vel_w), ("joint_pos", joint_pos), ("joint_vel", joint_vel),
                     ("qpos", qpos), ("qvel", qvel), ("body_pos_w", pos[:-1]), ("body_quat_w", quat[:-1]),
                     ("body_lin_vel_w", lin[:-1]), ("body_ang_vel_w", ang[:-1]), ("anchor_pos_w", pos[-1]),
                     ("anchor_quat_w", quat[-1]), ("ground_penetration", pen)):
            b[k][i] = v

    def window(self, frame: int, k: int, step: int = 1) -> np.ndarray:
        """Frame indices frame, frame+step, ... (k of them), clamped at the last frame."""
        return np.minimum(frame + step * np.arange(k), self.last)
