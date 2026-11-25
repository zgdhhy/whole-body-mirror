"""M4: support-foot lock on the live reference (plan doc, M4).

Monocular retargeting makes the reference feet slide a few cm/s while the person stands still, and the two feet slide
independently: the stance the tracking policy is asked to hold keeps changing, so it shuffles to follow. Here every
live frame (robot joint order, world frame, after the session's smoothing) is corrected in robot space:

* each reference foot is *planted* while it is near the floor and slow; a planted foot is locked to where it landed
  (horizontal position and heading; flat as in the robot's stand, on the stand's floor height);
* the root is shifted by the mean correction of the locked feet (the pelvis keeps its sway relative to the feet),
  and each locked leg's six joints are re-solved (damped least squares) to put its foot on the lock;
* a foot that lifts or moves away from its lock is released and blended back to the raw leg over ``release_s``;
* with ``settle``, in double support, when the raw stance (one foot relative to the other, low-passed over
  ``settle_tau_s``) stays more than ``settle_dist`` from the locked one, the two locks creep (half each, at
  ``settle_speed`` together) until within ``settle_done``: a foot can lock in passing (the person still settling
  into their stance) and, held by the image's planted flag, keep that stale place for many seconds; the creep fixes
  it without letting the centimetre jitter of a standing foot through. Only the relative stance counts: the root
  shift already follows the feet's common offset;
* with the image's contact flags (M2, x2ultra ``live/contact.py``), a foot the image shows moving is not locked, and a
  locked foot the image shows planted is only released by a large lift or slide (the 3D foot of a deep squat or a
  lean rises and wanders while the image foot stays put);
* with ``min_knee_deg``, in double support the pelvis is lowered until both knees bend at least that much (people
  stand on straighter legs than the policies balance on); a free foot keeps where it was;
* in double support the reference is tilted about the locked feet to keep its COM where the robot's stand has it
  (``balance``): a standing person's COM is over their feet, a monocular lean and the retargeting break that. With
  ``com_fwd_max`` (experiment), anywhere from the stand's COM to that far ahead of the ankles is left alone: with a
  camera calibration the upright person's reference has its COM ~8 cm ahead (F2 handoff, section 7). With
  ``balance_shift`` (experiment) the COM is moved by shifting the pelvis instead, the body keeping its orientation;
* with ``square``, a foot that locks while the other one already stands is aligned with it front-to-back (along the
  reference's heading), eased over ``square_tau_s``, when they are less than ``square_max`` apart that way: monocular
  depth is the weakest axis and puts side-by-side feet a few to ~12 cm apart front-to-back. The standing foot never
  moves; a deliberate split stance (wider than ``square_max``) is kept. The release checks keep comparing with where
  the foot really landed;
* with ``balance_single``, in single support (one foot locked) the same tilt turns the reference about the locked
  foot until its COM is over that foot (``com_fwd`` ahead of its ankle), at most ``single_max_deg``: the weight is
  shifted onto the support foot before the other one lifts ("single-foot gating", plan doc M4). With
  ``balance_shift`` it shifts the pelvis instead (at most ``balance_max_shift``).

Root position is not seen by SuperMimic GenCoord (joints + root orientation only); MorphMimic sees the torso path
relative to the window start, which the shift keeps consistent with the feet. Joint velocities of corrected legs and
the root's linear velocity are finite differences of the corrected path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")


@dataclass
class FootLockCfg:
    on_height: float = 0.02  # a foot within this of the floor (and of the other foot) can plant
    on_speed: float = 0.25  # and slower than this (m/s, smoothed)
    off_height: float = 0.04  # a locked foot whose raw height rises this much is released
    off_dist: float = 0.10  # or whose raw position (after the root shift) leaves the lock by this much
    plant_frames: int = 3  # consecutive planted frames before locking
    img_on_height: float = 0.04  # with the image showing the foot planted: it locks this high
    img_off_height: float = 0.10  # and is released only this high
    img_off_dist: float = 0.20  # or this far
    release_s: float = 0.15
    shift_tau_s: float = 0.1  # the root shift eases to the locked feet's mean correction
    speed_tau_s: float = 0.06  # low-pass of the foot speed estimate
    iters: int = 8
    damping: float = 1e-3
    flat: bool = True  # locked feet flat (the stand's foot orientation, the lock's heading)
    balance: bool = True  # tilt the reference about the locked feet to keep its COM over them (double support)
    com_fwd: float = 0.031  # where the stand has its COM: this far ahead of the ankle midpoint, centred sideways
    com_fwd_max: float | None = None  # experiment (F2): a forward band [com_fwd, com_fwd_max] the COM may be anywhere in
    balance_shift: bool = False  # experiment (F2): move the COM by shifting the pelvis (legs re-solved), not tilting
    balance_max_shift: float = 0.10  # m
    balance_tau_s: float = 0.5  # the tilt follows the COM error with this time constant
    balance_decay_s: float = 2.0  # and eases back to zero outside double support
    balance_max_deg: float = 12.0
    balance_single: bool = False  # also in single support: the COM over the one locked foot
    settle: bool = True  # a lock the raw foot stays away from creeps to it (a foot locked in passing)
    settle_tau_s: float = 1.0
    settle_dist: float = 0.03  # m: low-passed stance error (one foot relative to the other) that starts the creep
    settle_done: float = 0.005  # m: and stops it
    settle_speed: float = 0.05  # m/s, of the relative stance
    square: bool = False  # align a landing foot front-to-back with the standing one (arena show: on)
    square_max: float = 0.12  # m: only stances less staggered than this (a wider split is meant)
    square_tau_s: float = 1.5
    single_max_deg: float = 8.0
    min_knee_deg: float = 0.0  # in double support, lower the pelvis until both knees bend this much (0: off)
    knee_tau_s: float = 0.3  # the pelvis drop follows with this time constant
    max_drop: float = 0.12  # m


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def yaw_quat(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def qmul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw])


def qconj(q) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_of(rv) -> np.ndarray:
    a = float(np.linalg.norm(rv))
    return np.array([1.0, 0, 0, 0]) if a < 1e-12 else np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * rv / a])


def qrot(q, v) -> np.ndarray:
    return qmul(qmul(q, np.concatenate([[0.0], v])), qconj(q))[1:]


def rotvec(q) -> np.ndarray:
    q = q if q[0] >= 0 else -q
    n = float(np.linalg.norm(q[1:]))
    return np.zeros(3) if n < 1e-12 else q[1:] / n * 2 * math.atan2(n, q[0])


def has_legs(robot) -> bool:
    """Whether the robot has the X2's leg joints and ankle bodies the lock works on."""
    names = set(robot.joint_names)
    return all(f"{s}_{j}_joint" in names for s in SIDES for j in LEG) and all(
        mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, f"{robot.prefix}{s}_ankle_roll_link") >= 0 for s in SIDES)


class _Foot:
    def __init__(self):
        self.reset()

    def reset(self):
        self.locked = False
        self.lock_pos = None  # world xy + floor z (with ``square``: where the foot is held, base + sq)
        self.lock_base = None  # where the foot landed (the release checks compare with this)
        self.sq = np.zeros(3)  # squaring offset (world, horizontal)
        self.locked_at = 0  # frame count when it locked
        self.raw_lp = None  # low-passed raw foot position, world xy after the root shift (``settle``)
        self.lock_quat = None
        self.planted_frames = 0
        self.prev_xy = None
        self.speed = 0.0
        self.release_left = 0  # frames of blending back to the raw leg
        self.release_from = None  # leg joints at the release


class FootLock:
    def __init__(self, robot, dt: float, stand_pose, cfg: FootLockCfg | None = None):
        self.robot = r = robot
        self.cfg = cfg or FootLockCfg()
        self.dt = dt
        self.m = r.model
        self.d = mujoco.MjData(self.m)
        P = r.prefix
        self.feet = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, f"{P}{s}_ankle_roll_link") for s in SIDES]
        self.legs = [np.array([r.joint_names.index(f"{s}_{j}_joint") for j in LEG]) for s in SIDES]
        self.lo, self.hi = r.soft_joint_range[:, 0], r.soft_joint_range[:, 1]
        self.jacp = np.zeros((3, self.m.nv))
        self.jacr = np.zeros((3, self.m.nv))
        # The stand: floor height of the foot frames and their flat orientation (heading removed).
        pos, quat = self._fk(stand_pose.root_pos, stand_pose.root_quat, stand_pose.joint_pos)
        self.floor_z = float(pos[:, 2].mean())
        self.flat = [qmul(yaw_quat(-yaw_of(q)), q) for q in quat]
        self.feet_state = [_Foot(), _Foot()]
        self.shift = np.zeros(3)
        self.tilt = np.zeros(3)  # balance rotation (world rotation vector) about the locked feet
        self.sway = np.zeros(3)  # or balance shift of the root (balance_shift)
        self.drop = 0.0  # pelvis lowered by this (m) for the knee bend
        self.knees = [leg[LEG.index("knee")] for leg in self.legs]
        self.prev = None  # previous output (root pos, joints) for velocities
        self.stats = {"locked_frames": 0, "frames": 0, "ik_err_mm": 0.0, "tilt_deg_sum": 0.0}
        self.pitch_deg = self.roll_deg = 0.0  # the balance tilt last frame, about the reference's heading (page)
        self.settling = False  # ``settle``: the locks are creeping to the raw stance
        self.settled_t = 0.0
        self.stagger_cm = None  # with ``square``: the locked feet's front-to-back gap after squaring (page)

    def reset(self) -> None:
        for f in self.feet_state:
            f.reset()
        self.shift = np.zeros(3)
        self.tilt = np.zeros(3)
        self.sway = np.zeros(3)
        self.drop = 0.0
        self.prev = None

    @property
    def locked(self) -> tuple[bool, bool]:
        return tuple(f.locked for f in self.feet_state)

    def _set(self, root_pos, root_quat, q):
        d, r = self.d, self.robot
        d.qpos[r.free_qadr:r.free_qadr + 3] = root_pos
        d.qpos[r.free_qadr + 3:r.free_qadr + 7] = root_quat
        d.qpos[r.qadr] = q
        mujoco.mj_kinematics(self.m, d)

    def _fk(self, root_pos, root_quat, q):
        self._set(root_pos, root_quat, q)
        return self.d.xpos[self.feet].copy(), self.d.xquat[self.feet].copy()

    def _solve_leg(self, side: int, root_pos, root_quat, q, target_pos, target_quat) -> tuple[np.ndarray, float]:
        """Leg joints of ``side`` putting its foot at the target (damped least squares, joint limits clamped)."""
        c, r = self.cfg, self.robot
        idx = self.legs[side]
        dofs = r.dadr[idx]
        q = q.copy()
        body = self.feet[side]
        err = np.inf
        for _ in range(c.iters):
            self._set(root_pos, root_quat, q)
            e = np.concatenate([target_pos - self.d.xpos[body], rotvec(qmul(target_quat, qconj(self.d.xquat[body])))])
            err = float(np.linalg.norm(e[:3]))
            if err < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            mujoco.mj_comPos(self.m, self.d)  # the Jacobian reads cdof
            mujoco.mj_jacBody(self.m, self.d, self.jacp, self.jacr, body)
            J = np.vstack([self.jacp[:, dofs], self.jacr[:, dofs]])
            dq = J.T @ np.linalg.solve(J @ J.T + c.damping * np.eye(6), e)
            q[idx] = np.clip(q[idx] + dq, self.lo[idx], self.hi[idx])
        return q, err

    def __call__(self, pose, contact=None):
        """The corrected pose (a new Pose of the same class); ``contact``: the image's (left, right) planted flags."""
        c = self.cfg
        raw_pos, raw_quat = self._fk(pose.root_pos, pose.root_quat, pose.joint_pos)
        low = raw_pos[:, 2].min()
        alpha = 1 - math.exp(-self.dt / c.speed_tau_s)
        # Raw foot positions after the current shift: what the lock compares against.
        shifted = raw_pos + self.shift
        for s, f in enumerate(self.feet_state):
            xy = shifted[s, :2]
            v = 0.0 if f.prev_xy is None else float(np.linalg.norm(xy - f.prev_xy)) / self.dt
            f.prev_xy = xy.copy()
            f.speed += alpha * (v - f.speed)
            height = raw_pos[s, 2] - self.floor_z
            img = None if contact is None else bool(contact[s] > 0.5)
            near = raw_pos[s, 2] - low < c.on_height and height < c.on_height + 0.01
            if img:
                near = near or height < c.img_on_height
            if f.locked:
                away = np.linalg.norm(xy - (f.lock_pos - f.sq)[:2])
                off_h, off_d = (c.img_off_height, c.img_off_dist) if img else (c.off_height, c.off_dist)
                if height > off_h or away > off_d:
                    f.locked, f.planted_frames = False, 0
                    f.release_left = max(1, round(c.release_s / self.dt))
                    f.release_from = None  # filled below with the last locked leg
            else:
                slow = f.speed < c.on_speed or img  # the image's planted foot is slow whatever the 3D foot does
                f.planted_frames = f.planted_frames + 1 if near and slow and img is not False else 0
                if f.planted_frames >= c.plant_frames:
                    f.locked = True
                    f.lock_pos = np.array([xy[0], xy[1], self.floor_z])
                    f.lock_base, f.sq, f.locked_at = f.lock_pos.copy(), np.zeros(3), self.stats["frames"]
                    f.raw_lp = xy.copy()
                    yaw = yaw_of(raw_quat[s])
                    f.lock_quat = qmul(yaw_quat(yaw), self.flat[s]) if c.flat else raw_quat[s].copy()
                    f.release_left = 0
        locked = [s for s, f in enumerate(self.feet_state) if f.locked]
        if c.settle:
            self._settle(locked, shifted)
        if c.square and len(locked) == 2:
            self._square(pose.root_quat)
        if locked:
            # Where the feet landed (squaring excluded: it is done by the legs, the pelvis stays).
            target = np.mean([self.feet_state[s].lock_pos - self.feet_state[s].sq - raw_pos[s] for s in locked], axis=0)
            self.shift = self.shift + (1 - math.exp(-self.dt / c.shift_tau_s)) * (target - self.shift)
        root_pos = pose.root_pos + self.shift
        root_quat = pose.root_quat.copy()
        if c.balance and np.any(self.tilt):
            # The tilt turns the whole reference about the locked feet; the legs are re-solved below.
            rq = quat_of(self.tilt)
            feet = [self.feet_state[s].lock_pos for s in locked] if locked else list(raw_pos + self.shift)
            pivot = np.mean(feet, axis=0)
            root_pos = pivot + qrot(rq, root_pos - pivot)
            root_quat = qmul(rq, root_quat)
        if c.balance and np.any(self.sway):
            root_pos = root_pos + self.sway  # the body keeps its orientation; the legs are re-solved below
        q = pose.joint_pos.copy()
        free_targets = {}
        if self.drop > 1e-4:
            # The free feet keep where they are (not below the floor) while the pelvis is lowered.
            pos, quat = self._fk(root_pos, root_quat, q)
            for s in range(2):
                if not self.feet_state[s].locked:
                    free_targets[s] = (np.array([*pos[s, :2], max(pos[s, 2], self.floor_z)]), quat[s].copy())
            root_pos = root_pos - np.array([0.0, 0.0, self.drop])
        for s in locked:
            f = self.feet_state[s]
            q_new, err = self._solve_leg(s, root_pos, root_quat, q, f.lock_pos, f.lock_quat)
            q[self.legs[s]] = q_new[self.legs[s]]
            f.last_leg = q[self.legs[s]].copy()
            self.stats["ik_err_mm"] = max(self.stats["ik_err_mm"], 1000 * err)
        for s, (tp, tq) in free_targets.items():
            q_new, _ = self._solve_leg(s, root_pos, root_quat, q, tp, tq)
            q[self.legs[s]] = q_new[self.legs[s]]
        for s, f in enumerate(self.feet_state):
            if not f.locked and f.release_left > 0:
                if f.release_from is None:
                    f.release_from = getattr(f, "last_leg", q[self.legs[s]].copy())
                n = max(1, round(c.release_s / self.dt))
                t = 1 - f.release_left / n
                q[self.legs[s]] = (1 - t) * f.release_from + t * q[self.legs[s]]
                f.release_left -= 1
        if c.balance:
            self._balance(locked, root_pos, root_quat, q)
        if c.min_knee_deg > 0:
            self._knee_drop(locked, q)
        # Velocities of the corrected path (legs and root translation).
        jv = pose.joint_vel.copy()
        lin = pose.root_lin_vel_w.copy()
        if self.prev is not None:
            prev_root, prev_q = self.prev
            for s in range(2):
                idx = self.legs[s]
                if self.feet_state[s].locked or self.feet_state[s].release_left > 0 or s in free_targets:
                    jv[idx] = (q[idx] - prev_q[idx]) / self.dt
            lin = (root_pos - prev_root) / self.dt
        self.prev = (root_pos.copy(), q.copy())
        self.stats["frames"] += 1
        self.stats["locked_frames"] += bool(locked)
        self.stats["tilt_deg_sum"] += math.degrees(float(np.linalg.norm(self.tilt)))
        yaw = yaw_of(root_quat)
        fwd, left = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        self.pitch_deg, self.roll_deg = math.degrees(float(self.tilt @ left)), math.degrees(float(self.tilt @ fwd))
        return type(pose)(root_pos, root_quat, q, jv, lin, pose.root_ang_vel_w.copy())

    def _settle(self, locked, shifted) -> None:
        """Creep a lock to where its raw foot keeps standing (only a sustained offset: the low-pass keeps jitter out)."""
        c = self.cfg
        a = 1 - math.exp(-self.dt / c.settle_tau_s)
        for s in locked:
            f = self.feet_state[s]
            f.raw_lp = shifted[s, :2].copy() if f.raw_lp is None else f.raw_lp + a * (shifted[s, :2] - f.raw_lp)
        if len(locked) < 2:
            self.settling, self.settled_t = False, 0.0
            return
        left, right = self.feet_state
        err = (left.raw_lp - right.raw_lp) - ((left.lock_pos - left.sq) - (right.lock_pos - right.sq))[:2]
        n = float(np.linalg.norm(err))
        # Stops once the error stays within settle_done for settle_tau_s (the low-pass lags the creep).
        self.settled_t = self.settled_t + self.dt if n <= c.settle_done else 0.0
        self.settling = n > c.settle_dist or (self.settling and self.settled_t < c.settle_tau_s)
        if self.settling and n > 1e-6:
            step = err / n * min(c.settle_speed * self.dt, n) / 2
            for f, sign in ((left, 1.0), (right, -1.0)):
                f.lock_base[:2] += sign * step
                f.lock_pos[:2] += sign * step
            self.stats["settle_m"] = self.stats.get("settle_m", 0.0) + 2 * float(np.linalg.norm(step))

    def _square(self, root_quat) -> None:
        """Ease the later-locked foot's lock to the standing foot's front-to-back position (along the heading)."""
        c = self.cfg
        a, b = self.feet_state
        stand, land = (a, b) if a.locked_at <= b.locked_at else (b, a)
        yaw = yaw_of(root_quat)
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        gap = float((land.lock_base - stand.lock_pos) @ fwd)
        target = -gap * fwd if abs(gap) < c.square_max else np.zeros(3)
        land.sq = land.sq + (1 - math.exp(-self.dt / c.square_tau_s)) * (target - land.sq)
        land.lock_pos = land.lock_base + land.sq
        self.stagger_cm = round(100 * float((land.lock_pos - stand.lock_pos) @ fwd), 1)

    def _knee_drop(self, locked, q) -> None:
        """Update the pelvis drop: the robot balances badly on the straight legs people stand on (its own stand bends
        the knees ~38 deg), so in double support the pelvis is lowered until both knees bend ``min_knee_deg``."""
        c = self.cfg
        if len(locked) < 2:
            return  # held: a step does not bob the pelvis
        err = math.radians(c.min_knee_deg) - min(q[k] for k in self.knees)
        # Lowering the pelvis by dz bends a straight knee by about dz / 0.1 rad near the bends that matter.
        self.drop = float(np.clip(self.drop + (1 - math.exp(-self.dt / c.knee_tau_s)) * 0.1 * err, 0.0, c.max_drop))

    def _balance(self, locked, root_pos, root_quat, q) -> None:
        """Update the balance tilt: a standing person's COM is over their feet, so in double support the reference's
        COM is turned (about the feet) to where the robot's stand has it; a small turn w moves it by w x (h z)."""
        c = self.cfg
        single = len(locked) == 1 and c.balance_single
        if len(locked) < 2 and not single:
            self.tilt *= math.exp(-self.dt / c.balance_decay_s)
            self.sway *= math.exp(-self.dt / c.balance_decay_s)
            return
        self._set(root_pos, root_quat, q)
        mujoco.mj_comPos(self.m, self.d)
        com = self.d.subtree_com[self.robot.root_body_id]
        mid = np.mean([self.feet_state[s].lock_pos for s in locked], axis=0)
        yaw = yaw_of(root_quat)
        h = max(float(com[2] - mid[2]), 0.2)
        if c.com_fwd_max is None:
            off = com[:2] - mid[:2] - c.com_fwd * np.array([math.cos(yaw), math.sin(yaw)])
            w = np.array([off[1], -off[0], 0.0]) / h  # z x (-off) / h
        else:
            # The band: the untilted reference's COM (the tilt t moved it by h (t_y, -t_x)) is moved only as far as
            # into the band, and the tilt eases to that turn (inside it, back to none).
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            raw = com[:2] - mid[:2] - h * np.array([self.tilt[1], -self.tilt[0]])
            a = float(raw @ fwd)
            off = raw - min(max(a, c.com_fwd), c.com_fwd_max) * fwd
            w = np.array([off[1], -off[0], 0.0]) / h - self.tilt
        if c.balance_shift:
            # The pelvis is shifted against the COM error (the locked legs stay, so the COM follows part of it).
            sway = self.sway + (1 - math.exp(-self.dt / c.balance_tau_s)) * np.array([-off[0], -off[1], 0.0])
            n = float(np.linalg.norm(sway))
            self.sway = sway if n <= c.balance_max_shift else sway * c.balance_max_shift / n
            return
        tilt = self.tilt + (1 - math.exp(-self.dt / c.balance_tau_s)) * w
        n = float(np.linalg.norm(tilt))
        lim = math.radians(c.single_max_deg if single else c.balance_max_deg)
        self.tilt = tilt if n <= lim else tilt * lim / n
