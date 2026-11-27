"""M4: support-foot lock and balance on the live reference (plan doc, M4).

The monocular reference cannot be followed as is by a tracking policy trained on optical mocap:

* the feet slide a few cm/s while the person stands still, each on its own, so the stance the policy holds keeps
  changing and it shuffles to follow;
* the legs' front-to-back direction is the camera's depth, its weakest axis: a person standing straight is seen with
  bent knees and the shins leaning forward, the pelvis 15-20 cm ahead of the feet (real recordings, calibrated camera),
  a stance nobody stands in, and the policy walks forward to catch it;
* before a kick a person moves the weight over the standing foot, but the perceived shift is partial (the trunk ~60-75 %
  of the way at the kick's top on a real recording): the reference stands on one foot with its COM 5-9 cm off it, the
  policy keeps the foot down or turns the kick into a step;
* even on a clean reference the policy reaches ~75 % of the asked hip flexion (synthetic kicks at 45/60/80 deg), and
  a leg that comes down straight lands ~35 cm ahead (the policy lags, the foot meets the floor before it is back).

Every live frame (robot joint order, world frame, after the session's smoothing) is corrected in robot space:

* **locks**: a foot near the floor and slow (or planted in the image, M2) is locked where it landed (horizontal
  position and heading; flat as in the robot's stand, on the stand's floor). The root follows the locked feet's mean
  correction (the pelvis keeps its sway relative to them); each locked leg's six joints are re-solved (damped least
  squares) to put its foot on the lock. ``settle`` lets locks creep to a raw stance that stays away from them;
  ``square`` aligns a landing foot front-to-back with the standing one (monocular depth staggers side-by-side feet);
* **home**: a foot that lands within ``home_radius`` of where it last stood is locked there again: the person does not
  walk during the show, a kick or a lifted foot comes back to its place;
* **balance**: in double support the COM is moved to where the robot's stand has it (``com_fwd`` ahead of the ankle
  midpoint, centred sideways), which takes out the legs' depth error; on one foot (and while a lift is gated) over
  that foot (fast, ``single_tau_s``). The correction is made by shifting the pelvis as far as the locked legs reach
  (``shift_max_fwd`` / ``shift_max_side``: the X2's hip adducts only 4.5 deg, so sideways ~4 cm) and turning the whole
  reference about the support for the rest (``tilt_max_deg``), as a person leans over the standing leg;
* **lift gate**: when the reference lifts a locked foot while the other one stands, the foot is held down and the
  pelvis moves the COM over the standing foot first; the foot is released once the COM is there (``gate_tol``) or after
  ``gate_max_s`` (shifts of 0.2-0.8 s lift the same on synthetic kicks: the gate costs little time);
* **swing**: on one foot the free leg's hip flexion beyond where it was released is scaled by ``swing_gain`` (the
  policy's undershoot), and below ``retract_h`` the free foot is drawn back toward its home, so the policy sees the
  foot come back under the body before it touches down;
* a released foot blends back to the shaped leg over ``release_s``;
* ``min_knee_deg``: in double support the pelvis is lowered until both knees bend at least that much (people stand on
  straighter legs than the policies balance on); a free foot keeps where it is. The session's stand bends its knees
  to exactly that (``bend_stand``), so the robot waits in the pose a person standing straight is shaped into.

Root position is not seen by SuperMimic GenCoord (joints + root orientation only); the pelvis shifts reach it through
the re-solved legs. Joint velocities of corrected legs and the root's linear velocity are finite differences of the
corrected path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from policy_arena.core.math_utils import (
    quat_conj,
    quat_from_rotvec,
    quat_from_yaw,
    quat_mul,
    quat_rotate,
    rotvec,
    yaw_of,
)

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
    img_off_height: float = 0.10  # and is released only this high (or rising fast, ``gate_vz``)
    img_off_dist: float = 0.20  # or this far
    release_s: float = 0.15
    shift_tau_s: float = 0.1  # the root shift eases to the locked feet's mean correction
    speed_tau_s: float = 0.06  # low-pass of the foot speed estimates
    iters: int = 8
    damping: float = 1e-3
    flat: bool = True  # locked feet flat (the stand's foot orientation, the lock's heading)
    balance: bool = True  # move the COM (pelvis shift) over the locked feet, and gate lifts on it
    com_fwd: float = 0.031  # where the stand has its COM: this far ahead of the ankle midpoint (and of one ankle)
    side_band: float = 0.0  # double support: the COM may sit within +-side_band x the feet's distance of the middle (0:
    # centred; the gate moves it over the standing foot before a lift, a sideways lean held while standing makes steps)
    balance_tau_s: float = 0.3  # double support: the shift follows the COM error with this time constant
    single_tau_s: float = 0.08  # one foot (or the gate): faster
    shift_max_fwd: float = 0.20  # m: the pelvis shift's reach along the heading (the legs re-solve; X2 reaches +-0.2)
    shift_max_side: float = 0.04  # m: and across it (X2's hip adducts only 4.5 deg); beyond, the body tilts
    tilt_max_deg: float = 12.0  # the rest of the COM correction: the whole reference turned about the support
    balance_decay_s: float = 1.0  # no foot locked: the shift eases back to none
    gate: bool = True  # a lifting foot waits until the COM is over the other one
    gate_height: float = 0.03  # m: a locked foot's raw height above the floor that asks to lift (image: + gate_vz)
    gate_vz: float = 0.25  # m/s: rising this fast while the image still shows it planted also asks
    gate_tol: float = 0.025  # m: the COM this near its place over the standing foot releases the lifting one
    gate_hold_s: float = 0.1  # the COM in place this long first: the robot's own COM lags the reference's
    gate_max_s: float = 0.4  # and released after this whatever the COM
    swing_gain: float = 1.3  # one foot: the free hip's flexion beyond its release value is scaled by this (1: off)
    swing_gain_s: float = 0.15  # the gain eases in over this after the release
    retract_h: float = 0.12  # m: below this the free foot is drawn toward its home (0: off)
    retract_low_h: float = 0.04  # m: and is over its home from this height down (it lands straight down)
    home_radius: float = 0.20  # m: a foot landing this near where it last stood locks there (0: off)
    land_vz: float = 0.2  # m/s: a foot back near the floor next to a standing one, this slow vertically, has landed
    stance_min_width: float = 0.18  # m: a foot locking next to a locked one: sideways at least this far from it
    stance_max_width: float = 0.34  # m: at most this far (the X2 stands 0.27 wide; wider, its COM cannot get over a foot)
    stance_max_stagger: float = 0.15  # m: and at most this far ahead or behind it
    stance_tau_s: float = 0.5  # two locks outside that stance (both made in passing) ease into it
    turn_release_deg: float = 25.0  # the body turned this far since a foot locked: it is let go and locks anew
    unreachable: float = 0.06  # m: a lock the leg misses by this much ...
    unreachable_s: float = 0.1  # ... for this long is let go (never fold a leg up to reach a stale lock)
    settle: bool = True  # a lock the raw foot stays away from creeps to it (a foot locked in passing)
    settle_tau_s: float = 1.0
    settle_dist: float = 0.03  # m: low-passed stance error (one foot relative to the other) that starts the creep
    settle_done: float = 0.005  # m: and stops it
    settle_speed: float = 0.05  # m/s, of the relative stance
    square: bool = False  # align a landing foot front-to-back with the standing one (arena show: on)
    square_max: float = 0.12  # m: only stances less staggered than this (a wider split is meant)
    square_tau_s: float = 1.5
    min_knee_deg: float = 0.0  # in double support, lower the pelvis until both knees bend this much (0: off)
    knee_tau_s: float = 0.3  # the pelvis drop follows with this time constant
    max_drop: float = 0.12  # m
    # The knee's monocular bias: a person standing straight comes out of PEAR + GMR with the knees 40-46 deg bent (the
    # legs' depth; three real recordings). In double support the knees are brought to ``min_knee_deg`` plus what the
    # person bends beyond how they are seen standing (``seen_knee_deg``, learned while they stand), the pelvis raised
    # or lowered for it: a standing person stands at ``min_knee_deg``, a squat keeps its depth relative to that.
    straighten: bool = True
    seen_knee_deg: float = 42.0  # how a standing person's knees are seen at first; learned from then on
    seen_tau_s: float = 10.0
    seen_max_deg: float = 55.0  # only knees seen straighter than this teach it (a squat does not)
    max_raise: float = 0.08  # m


def has_legs(robot) -> bool:
    """Whether the robot has the X2's leg joints and ankle bodies the lock works on."""
    names = set(robot.joint_names)
    return all(f"{s}_{j}_joint" in names for s in SIDES for j in LEG) and all(
        mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, f"{robot.prefix}{s}_ankle_roll_link") >= 0 for s in SIDES)


def bend_stand(robot, root_quat, q, knee_deg: float) -> np.ndarray:
    """The stand's joints with both knees at ``knee_deg``: what ``min_knee_deg`` makes of a person standing straight.

    Hip and ankle pitch are chosen again so that each foot keeps its orientation (hip + knee + ankle pitch held: the
    three pitch axes are parallel) and the COM stays where the stand has it along the heading, ahead of the ankle
    midpoint (FootLockCfg.com_fwd, the balance's target). The pelvis keeps its orientation; its height follows from
    the feet on the floor (the caller). The knee angle is clamped to the knees' soft range (the X2: 6.9 deg at the
    least, as the lock's IK clamps it live). ValueError when no hip pitch within the joint range reaches that COM."""
    m, P = robot.model, robot.prefix
    d = mujoco.MjData(m)
    feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{P}{s}_ankle_roll_link") for s in SIDES]
    legs = [[robot.joint_names.index(f"{s}_{j}_joint") for j in ("hip_pitch", "knee", "ankle_pitch")] for s in SIDES]
    lo, hi = robot.soft_joint_range[:, 0], robot.soft_joint_range[:, 1]
    yaw = yaw_of(root_quat)
    fwd = np.array([math.cos(yaw), math.sin(yaw)])

    def com_fwd(joints) -> float:
        d.qpos[robot.free_qadr:robot.free_qadr + 3] = (0.0, 0.0, 1.0)
        d.qpos[robot.free_qadr + 3:robot.free_qadr + 7] = root_quat
        d.qpos[robot.qadr] = joints
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        return float((d.subtree_com[robot.root_body_id][:2] - d.xpos[feet][:, :2].mean(axis=0)) @ fwd)

    knees = [k for _, k, _ in legs]
    knee = float(np.clip(math.radians(knee_deg), lo[knees].max(), hi[knees].min()))
    sums = [q[h] + q[k] + q[a] for h, k, a in legs]

    def legs_at(hip) -> np.ndarray:
        out = q.copy()
        for (h, k, a), s in zip(legs, sums):
            out[h], out[k], out[a] = hip, knee, s - knee - hip
        return out

    target = com_fwd(q)
    # Hip pitches whose ankle (sum - knee - hip) stays within its range too: there the COM moves monotonically.
    a = max(max(lo[h], s - knee - hi[an]) for (h, _, an), s in zip(legs, sums))
    b = min(min(hi[h], s - knee - lo[an]) for (h, _, an), s in zip(legs, sums))
    if a >= b:
        raise ValueError(f"a stand with the knees at {knee_deg:g} deg leaves the leg joints' range")
    fa, fb = com_fwd(legs_at(a)) - target, com_fwd(legs_at(b)) - target
    if fa * fb > 0:
        raise ValueError(f"no stand with the knees at {knee_deg:g} deg keeps the COM over the feet")
    for _ in range(50):  # bisection: the COM moves monotonically with the hip pitch
        mid = 0.5 * (a + b)
        fm = com_fwd(legs_at(mid)) - target
        if (fm > 0) == (fa > 0):
            a, fa = mid, fm
        else:
            b = mid
    return legs_at(0.5 * (a + b))


class _Foot:
    def __init__(self):
        self.home = None  # where the foot last stood (world, lock height): a landing near it locks there
        self.reset()

    def reset(self):
        self.locked = False
        self.lock_pos = None  # world xy + floor z (with ``square``: where the foot is held, base + sq)
        self.lock_base = None  # where the foot landed (the release checks compare with this)
        self.sq = np.zeros(3)  # squaring offset (world, horizontal)
        self.locked_at = 0  # frame count when it locked
        self.raw_lp = None  # low-passed raw foot position, world xy after the root shift (``settle``)
        self.land_xy = None  # the raw foot where it locked (a slide is measured from here)
        self.lock_quat = None
        self.planted_frames = 0
        self.prev_xy = None
        self.prev_z = None
        self.speed = 0.0
        self.vz = 0.0  # low-passed raw vertical speed (m/s)
        self.gating = False  # asked to lift, held down until the COM is over the other foot
        self.gate_t = 0.0
        self.gate_ok_t = 0.0  # seconds the COM has been in place while gated
        self.swing_t = 0.0  # seconds free while the other foot stands
        self.hip0 = None  # hip pitch when released (the swing gain's zero)
        self.release_left = 0  # frames of blending back to the raw leg
        self.release_from = None  # leg joints at the release
        self.last_leg = None  # leg joints of the last locked frame (where a release starts)
        self.held = False  # locked last frame too (``last_leg`` is a warm start)
        self.lock_yaw = 0.0  # the body's heading when it locked
        self.home_yaw = 0.0  # and when it was let go (a home only counts while the body still faces that way)
        self.miss_t = 0.0  # seconds the leg has missed its lock by more than ``unreachable``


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
        self.hips = [leg[LEG.index("hip_pitch")] for leg in self.legs]
        self.knees = [leg[LEG.index("knee")] for leg in self.legs]
        self.lo, self.hi = r.soft_joint_range[:, 0], r.soft_joint_range[:, 1]
        self.jacp = np.zeros((3, self.m.nv))
        self.jacr = np.zeros((3, self.m.nv))
        # The stand: floor height of the foot frames and their flat orientation (heading removed).
        pos, quat = self._fk(stand_pose.root_pos, stand_pose.root_quat, stand_pose.joint_pos)
        self.floor_z = float(pos[:, 2].mean())
        self.flat = [quat_mul(quat_from_yaw(-yaw_of(q)), q) for q in quat]
        self.feet_state = [_Foot(), _Foot()]
        self.shift = np.zeros(3)
        self.com_fix = np.zeros(2)  # balance: the COM correction asked for (world xy), made by ``sway`` and ``tilt``
        self.sway = np.zeros(3)  # horizontal pelvis shift
        self.tilt = np.zeros(3)  # rotation vector of the whole reference about the support
        self.pivot = None  # the support point the tilt turns about
        self.drop = 0.0  # pelvis lowered by this (m) for the knee bend (negative: raised, ``straighten``)
        self.seen_knee = math.radians(self.cfg.seen_knee_deg)  # the person's knees as seen standing (``straighten``)
        self.gate_err = math.inf  # last frame: the COM's distance to its place over the standing foot (gate)
        self.phase = "none"  # double | gate | single | none (page)
        self.prev = None  # previous output (root pos, joints) for velocities
        self.stats = {"locked_frames": 0, "frames": 0, "ik_err_mm": 0.0, "gates": 0, "gate_frames": 0,
                      "gate_timeouts": 0, "single_frames": 0, "sway_cm_sum": 0.0}
        self.fwd_cm = self.side_cm = 0.0  # the balance shift last frame along / across the heading (page)
        self.pitch_deg = self.roll_deg = 0.0  # the balance tilt last frame (+ pitch: turned forward) (page)
        self._yaw = 0.0  # the reference body's heading this frame
        self.settling = False  # ``settle``: the locks are creeping to the raw stance
        self.settled_t = 0.0
        self.stagger_cm = None  # with ``square``: the locked feet's front-to-back gap after squaring (page)

    def reset(self) -> None:
        for f in self.feet_state:
            f.reset()
            f.home = None
        self.shift = np.zeros(3)
        self.com_fix = np.zeros(2)
        self.sway = np.zeros(3)
        self.tilt = np.zeros(3)
        self.pivot = None
        self.drop = 0.0
        self.gate_err = math.inf
        self.phase = "none"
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

    def _com(self, root_pos, root_quat, q) -> np.ndarray:
        self._set(root_pos, root_quat, q)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.subtree_com[self.robot.root_body_id].copy()

    def _solve_leg(self, side: int, root_pos, root_quat, q, target_pos, target_quat) -> tuple[np.ndarray, float]:
        """Leg joints of ``side`` putting its foot at the target (damped least squares, joint limits clamped)."""
        c, r = self.cfg, self.robot
        idx = self.legs[side]
        dofs = r.dadr[idx]
        q = q.copy()
        body = self.feet[side]
        err = np.inf
        for it in range(3 * c.iters):
            if it >= c.iters and err < 2e-3:
                break  # more iterations only for a far start
            self._set(root_pos, root_quat, q)
            e = np.concatenate([target_pos - self.d.xpos[body], rotvec(quat_mul(target_quat, quat_conj(self.d.xquat[body])))])
            err = float(np.linalg.norm(e[:3]))
            if err < 1e-4 and np.linalg.norm(e[3:]) < 1e-3:
                break
            mujoco.mj_comPos(self.m, self.d)  # the Jacobian reads cdof
            mujoco.mj_jacBody(self.m, self.d, self.jacp, self.jacr, body)
            J = np.vstack([self.jacp[:, dofs], self.jacr[:, dofs]])
            dq = J.T @ np.linalg.solve(J @ J.T + c.damping * np.eye(6), e)
            q[idx] = np.clip(q[idx] + dq, self.lo[idx], self.hi[idx])
        return q, err

    # -- the per-frame correction ------------------------------------------------------------------------------------

    def __call__(self, pose, contact=None):
        """The corrected pose (a new Pose of the same class); ``contact``: the image's (left, right) planted flags."""
        c = self.cfg
        raw_pos, raw_quat = self._fk(pose.root_pos, pose.root_quat, pose.joint_pos)
        self._yaw = yaw_of(pose.root_quat)  # the body's heading: the person may turn on the spot
        low = raw_pos[:, 2].min()
        alpha = 1 - math.exp(-self.dt / c.speed_tau_s)
        shifted = raw_pos + self.shift  # raw feet after the current root shift: what the locks compare against
        for s, f in enumerate(self.feet_state):
            xy, z = shifted[s, :2], float(raw_pos[s, 2])
            v = 0.0 if f.prev_xy is None else float(np.linalg.norm(xy - f.prev_xy)) / self.dt
            vz = 0.0 if f.prev_z is None else (z - f.prev_z) / self.dt
            f.prev_xy, f.prev_z = xy.copy(), z
            f.speed += alpha * (v - f.speed)
            f.vz += alpha * (vz - f.vz)
        for s, f in enumerate(self.feet_state):
            self._update_foot(s, f, shifted, raw_pos, raw_quat, low, contact)
        locked = [s for s, f in enumerate(self.feet_state) if f.locked]
        gating = [s for s in locked if self.feet_state[s].gating]
        if c.settle and not gating:
            self._settle(locked, shifted)
        if c.square and len(locked) == 2:
            self._square(pose.root_quat)
        if len(locked) == 2 and not gating:
            self._keep_stance()
        anchors = [s for s in locked if s not in gating] or locked
        if anchors:
            # Where the feet landed (squaring excluded: it is done by the legs, the pelvis stays). A gated foot is on its
            # way up in the raw stream: it would drag the pelvis along.
            target = np.mean([self.feet_state[s].lock_pos - self.feet_state[s].sq - raw_pos[s] for s in anchors], axis=0)
            self.shift = self.shift + (1 - math.exp(-self.dt / c.shift_tau_s)) * (target - self.shift)
        root_quat = pose.root_quat.copy()
        root_up = pose.root_pos + self.shift
        if c.balance:
            root_up = root_up + self.sway
            if self.pivot is not None and np.any(self.tilt):
                rq = quat_from_rotvec(self.tilt)
                root_up = self.pivot + quat_rotate(rq, root_up - self.pivot)
                root_quat = quat_mul(rq, root_quat)
        root_pos = root_up - np.array([0.0, 0.0, self.drop])  # root_up: before the knee drop
        q = pose.joint_pos.copy()
        for s in locked:
            f = self.feet_state[s]
            if f.last_leg is not None and f.held:
                q[self.legs[s]] = f.last_leg  # warm start: the raw leg may be far (a foot held down by the gate)
            q_new, err = self._solve_leg(s, root_pos, root_quat, q, f.lock_pos, f.lock_quat)
            q[self.legs[s]] = q_new[self.legs[s]]
            f.last_leg, f.held = q[self.legs[s]].copy(), True
            f.miss_t = f.miss_t + self.dt if err > self.cfg.unreachable else 0.0
            self.stats["ik_err_mm"] = max(self.stats["ik_err_mm"], 1000 * err)
        for s, f in enumerate(self.feet_state):
            if not f.locked:
                f.held = False
        single = len(locked) == 1
        for s, f in enumerate(self.feet_state):
            if not f.locked:
                self._shape_free(s, f, single, root_up, root_pos, root_quat, q)
        for s, f in enumerate(self.feet_state):
            if not f.locked and f.release_left > 0:
                if f.release_from is None:
                    f.release_from = f.last_leg if f.last_leg is not None else q[self.legs[s]].copy()
                n = max(1, round(c.release_s / self.dt))
                t = 1 - f.release_left / n
                q[self.legs[s]] = (1 - t) * f.release_from + t * q[self.legs[s]]
                f.release_left -= 1
        self.phase = "gate" if gating else "double" if len(locked) == 2 else "single" if single else "none"
        if c.balance:
            self._balance(locked, gating, root_pos, root_quat, q)
        if c.min_knee_deg > 0:
            self._knee_drop(locked, gating, q, min(pose.joint_pos[k] for k in self.knees))
        # Velocities of the corrected path (legs and root translation).
        jv = pose.joint_vel.copy()
        lin = pose.root_lin_vel_w.copy()
        if self.prev is not None:
            prev_root, prev_q = self.prev
            for s in range(2):
                idx = self.legs[s]
                if not np.allclose(q[idx], pose.joint_pos[idx]):
                    jv[idx] = (q[idx] - prev_q[idx]) / self.dt
            lin = (root_pos - prev_root) / self.dt
        self.prev = (root_pos.copy(), q.copy())
        st = self.stats
        st["frames"] += 1
        st["locked_frames"] += bool(locked)
        st["gate_frames"] += bool(gating)
        st["single_frames"] += single
        st["sway_cm_sum"] += 100 * float(np.linalg.norm(self.sway[:2]))
        yaw = yaw_of(root_quat)
        fwd, left = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        self.fwd_cm, self.side_cm = 100 * float(self.sway @ fwd), 100 * float(self.sway @ left)
        self.pitch_deg, self.roll_deg = math.degrees(float(self.tilt @ left)), math.degrees(float(self.tilt @ fwd))
        return type(pose)(root_pos, root_quat, q, jv, lin, pose.root_ang_vel_w.copy())

    def _update_foot(self, s, f, shifted, raw_pos, raw_quat, low, contact) -> None:
        """Lock / gate / release one foot."""
        c = self.cfg
        xy = shifted[s, :2]
        height = raw_pos[s, 2] - self.floor_z
        img = None if contact is None else bool(contact[s] > 0.5)
        other = self.feet_state[1 - s]
        if f.locked:
            # A turn on the spot (the feet pivot or shuffle, often "planted" in the image throughout), or a lock the leg
            # no longer reaches: let go at once, the foot locks again where it stands now.
            if self._turned(f.lock_yaw) or f.miss_t >= c.unreachable_s:
                self.stats["turn_releases"] = self.stats.get("turn_releases", 0) + 1
                self._release(f)
                f.home = None  # where it stood is no home after a turn
                return
            if not other.locked:
                # The only standing foot: kept unless it clearly leaves the floor (the person does not hop; a kick
                # shakes the perceived stance foot by 10 cm and more).
                if height > c.img_off_height:
                    self._release(f)
                return
            away = float(np.linalg.norm(xy - f.land_xy))  # the raw foot from where it landed (the lock may be home)
            off_h, off_d = (c.img_off_height, c.img_off_dist) if img else (c.off_height, c.off_dist)
            lifting = height > c.gate_height and (img is not True or f.vz > c.gate_vz)
            # A slide only counts when the image shows the foot moving too: the 3D foot jumps 10-40 cm for a frame
            # during fast moves, which would release and re-land a standing foot over and over.
            sliding = away > off_d and img is not True
            wants = lifting or height > off_h or sliding
            if not wants:
                f.gating, f.gate_t, f.gate_ok_t = False, 0.0, 0.0  # a false start (noise, a squat's rising foot): stays down
                return
            if c.gate and c.balance and other.locked and not other.gating:
                if not f.gating:
                    f.gating, f.gate_t, f.gate_ok_t = True, 0.0, 0.0
                    self.stats["gates"] += 1
                else:
                    f.gate_t += self.dt
                f.gate_ok_t = f.gate_ok_t + self.dt if self.gate_err <= c.gate_tol else 0.0
                done = f.gate_ok_t >= c.gate_hold_s
                if not done and f.gate_t < c.gate_max_s:
                    return  # held down while the pelvis moves the COM over the other foot
                self.stats["gate_timeouts"] += not done
            self._release(f)
            return
        near = raw_pos[s, 2] - low < c.on_height and height < c.on_height + 0.01
        if img:
            near = near or height < c.img_on_height
        slow = f.speed < c.on_speed or img  # the image's planted foot is slow whatever the 3D foot does
        # A foot coming back down next to the standing one (after a kick, a raised foot) lands on its height and its
        # vertical speed alone: the image's flag lags a moving foot by 0.3-0.6 s and the 3D foot's horizontal
        # speed is noise near the floor; where it lands is its home anyway.
        home = self._home(f)
        landing = (home is not None and other.locked and height < c.on_height + 0.01 and abs(f.vz) < c.land_vz
                   and float(np.linalg.norm(xy - home[:2])) < c.home_radius)
        f.planted_frames = f.planted_frames + 1 if (near and slow and img is not False) or landing else 0
        if f.planted_frames < c.plant_frames:
            return
        pos = np.array([xy[0], xy[1], self.floor_z])
        if c.home_radius > 0 and home is not None and np.linalg.norm(pos[:2] - home[:2]) < c.home_radius:
            pos = home.copy()  # back where it stood (the person does not walk: a kick, a raised foot)
        if other.locked:
            pos = self._feasible_stance(s, pos, other)
        f.locked = True
        f.lock_pos = pos
        f.lock_base, f.sq, f.locked_at = pos.copy(), np.zeros(3), self.stats["frames"]
        f.raw_lp = xy.copy()
        f.land_xy = xy.copy()
        yaw = yaw_of(raw_quat[s])
        f.lock_quat = quat_mul(quat_from_yaw(yaw), self.flat[s]) if c.flat else raw_quat[s].copy()
        f.lock_yaw, f.miss_t = self._yaw, 0.0
        f.release_left, f.gating, f.gate_t, f.swing_t, f.hip0 = 0, False, 0.0, 0.0, None

    def _feasible_stance(self, s, pos, other) -> np.ndarray:
        """A lock for foot ``s`` next to the locked ``other`` foot, kept inside a stance the legs can hold while the COM
        moves over either foot: sideways ``stance_min_width``..``stance_max_width`` on its own side, front-to-back within
        ``stance_max_stagger`` (a lock made in passing, while the person walks in or bends, can be anywhere)."""
        c = self.cfg
        yaw = self._yaw  # the body's heading now: "the left foot on the left" is the body's left
        fwd, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        rel = pos[:2] - other.lock_pos[:2]
        a = min(max(float(rel @ fwd), -c.stance_max_stagger), c.stance_max_stagger)
        side = 1.0 if s == 0 else -1.0  # the left foot (0) is on the left (+)
        b = min(max(side * float(rel @ left), c.stance_min_width), c.stance_max_width)
        out = pos.copy()
        out[:2] = other.lock_pos[:2] + a * fwd + side * b * left
        return out

    def _keep_stance(self) -> None:
        """Ease the later-locked foot into the feasible stance next to the other (both locked)."""
        a, b = self.feet_state
        stand, land = (a, b) if a.locked_at <= b.locked_at else (b, a)
        s = 0 if land is a else 1
        target = self._feasible_stance(s, land.lock_pos, stand)
        d = target - land.lock_pos
        if float(np.linalg.norm(d[:2])) > 1e-4:
            step = (1 - math.exp(-self.dt / self.cfg.stance_tau_s)) * d
            land.lock_pos = land.lock_pos + step
            land.lock_base = land.lock_base + step

    def _turned(self, yaw: float) -> bool:
        """Whether the body has turned more than ``turn_release_deg`` from ``yaw``."""
        d = (self._yaw - yaw + math.pi) % (2 * math.pi) - math.pi
        return abs(d) > math.radians(self.cfg.turn_release_deg)

    def _home(self, f):
        """The foot's home while the body faces as when it left it (after a turn the old spot is on another side)."""
        return None if f.home is None or self._turned(f.home_yaw) else f.home

    def _release(self, f) -> None:
        f.locked, f.planted_frames, f.gating, f.gate_t, f.miss_t = False, 0, False, 0.0, 0.0
        f.home, f.home_yaw = f.lock_pos.copy(), self._yaw
        f.release_left = max(1, round(self.cfg.release_s / self.dt))
        f.release_from = None  # filled with the last locked leg
        f.swing_t, f.hip0 = 0.0, None

    def _shape_free(self, s, f, single, root_up, root_pos, root_quat, q) -> None:
        """A free leg: the swing gain and the retraction on one foot; kept where it is when the pelvis is lowered."""
        c = self.cfg
        idx = self.legs[s]
        if single:
            f.swing_t += self.dt
            h = self.hips[s]
            if f.hip0 is None:
                f.hip0 = float(f.last_leg[0]) if f.last_leg is not None else float(q[h])
            if c.swing_gain != 1.0 and q[h] < f.hip0:  # flexion is negative hip pitch
                g = 1 + (c.swing_gain - 1) * min(f.swing_t / max(c.swing_gain_s, 1e-6), 1.0)
                q[h] = max(f.hip0 + g * (q[h] - f.hip0), self.lo[h])
        home = self._home(f)
        retract = single and c.retract_h > 0 and home is not None
        if abs(self.drop) <= 1e-4 and not retract:
            return
        pos, quat = self._fk(root_up, root_quat, q)  # where the reference means the foot (pelvis not lowered)
        target = pos[s].copy()
        target[2] = max(target[2], self.floor_z)
        if retract:
            k = min(max((pos[s, 2] - self.floor_z - c.retract_low_h) / max(c.retract_h - c.retract_low_h, 1e-3), 0.0), 1.0)
            target[:2] = home[:2] + k * (pos[s, :2] - home[:2])
        if abs(self.drop) <= 1e-4 and np.linalg.norm(target - pos[s]) < 1e-3:
            return
        q_new, _ = self._solve_leg(s, root_pos, root_quat, q, target, quat[s])
        q[idx] = q_new[idx]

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

    def _knee_drop(self, locked, gating, q, seen) -> None:
        """Update the pelvis drop: the robot balances badly on the straight legs people stand on (its own stand bends
        the knees ~38 deg), so in double support the pelvis is lowered until both knees bend ``min_knee_deg``; with
        ``straighten`` the knees go to ``min_knee_deg`` plus the bend ``seen`` (the stream's) has beyond the person's
        standing one, the pelvis raised when the stream bends them more (the monocular bias)."""
        c = self.cfg
        if len(locked) < 2:
            return  # held: a step does not bob the pelvis
        target = math.radians(c.min_knee_deg)
        low = 0.0
        if c.straighten:
            if seen < math.radians(c.seen_max_deg):
                self.seen_knee += (1 - math.exp(-self.dt / c.seen_tau_s)) * (seen - self.seen_knee)
            target += max(0.0, seen - self.seen_knee)
            low = -c.max_raise
        err = target - min(q[k] for k in self.knees)
        # Lowering the pelvis by dz bends a straight knee by about dz / 0.1 rad near the bends that matter.
        self.drop = float(np.clip(self.drop + (1 - math.exp(-self.dt / c.knee_tau_s)) * 0.1 * err, low, c.max_drop))

    def _balance(self, locked, gating, root_pos, root_quat, q) -> None:
        """Update the COM correction (for the next frame): over the stance in double support (``com_fwd`` ahead of the
        ankle midpoint, centred sideways), over the one standing foot on one foot or while a lift is gated. Split into
        the pelvis shift the legs reach and a tilt about the support for the rest."""
        c = self.cfg
        if not locked:
            k = math.exp(-self.dt / c.balance_decay_s)
            self.com_fix *= k
            self.sway *= k
            self.tilt *= k
            self.gate_err = math.inf
            return
        com = self._com(root_pos, root_quat, q)
        yaw = yaw_of(root_quat)
        fwd, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        if len(locked) == 2 and not gating:
            feet = [self.feet_state[s].lock_pos for s in locked]
            pivot = (feet[0] + feet[1]) / 2
            off = com[:2] - pivot[:2]
            band = c.side_band * float(abs((feet[0][:2] - feet[1][:2]) @ left))
            side = float(off @ left)
            delta = (c.com_fwd - float(off @ fwd)) * fwd + (min(max(side, -band), band) - side) * left
            tau = c.balance_tau_s
            self.gate_err = math.inf
        else:
            stance = (1 - gating[0]) if gating else locked[0]
            pivot = self.feet_state[stance].lock_pos.copy()
            delta = pivot[:2] + c.com_fwd * fwd - com[:2]
            tau = c.single_tau_s
            self.gate_err = float(np.linalg.norm(delta))
        self.com_fix = self.com_fix + (1 - math.exp(-self.dt / tau)) * delta
        # The pelvis shift where the legs reach it, the rest by turning the body about the support.
        a, b = float(self.com_fix @ fwd), float(self.com_fix @ left)
        sa = min(max(a, -c.shift_max_fwd), c.shift_max_fwd)
        sb = min(max(b, -c.shift_max_side), c.shift_max_side)
        sway = sa * fwd + sb * left
        rest = self.com_fix - sway
        h = max(float(com[2] - pivot[2]), 0.2)
        w = np.array([-rest[1], rest[0], 0.0]) / h  # a turn w about the support moves the COM by w x (h z)
        n = float(np.linalg.norm(w))
        lim = math.radians(c.tilt_max_deg)
        if n > lim:
            w *= lim / n
            self.com_fix = sway + h * np.array([w[1], -w[0]])  # no wind-up past the reach
        self.sway = np.array([sway[0], sway[1], 0.0])
        self.tilt = w
        self.pivot = pivot
