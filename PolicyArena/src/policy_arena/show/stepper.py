"""M7: step follow, the robot walks after the person (and back to the ghost) on generated steps.

The tracking policies do not see the reference's position (SuperMimic GenCoord: joints and root orientation; MorphMimic
sees the anchor's path but drifts worse). On a real recording of a person walking about (eval/m4/walk_real.py) the
robot covered 5-15 % of the ghost's way whatever the foot lock did, and making the reference's strides longer did not
make the robot's longer. What the policies do follow, in direction if not in length, is a clean, slow step: on synthetic
quasi-static steps they cover 25-90 % of each one.

So the loop is closed here, a step pair at a time: when the person walks off (their low-passed root leaves where they
stood by ``start_walk``; root translation on) or, the person standing calm, the robot has drifted ``start_drift`` from
the ghost, the reference's legs are replaced by generated steps toward closing the robot-to-ghost gap: the weight goes
over the standing foot, the other foot lifts ``height``, travels and lands flat, the weight comes back; the lead foot
moves by the gap (at most ``max_fwd`` / ``max_side`` per pair), the other one lands next to it in the stand's stance.
After each pair the gap is measured again; it ends within ``stop`` (the person standing still), or after ``max_pairs``
(then ``cooldown_s`` before the next try). The upper body keeps following the stream; the pelvis is placed so that the
COM is over the weighted feet. The ghost is drawn where the person is (the legs stepping under it). After the steps the
foot lock starts afresh where the feet stand now; the output blends in and out over ``blend_s``.

Without root translation the person's position is the origin: only the drift brings the robot back to the centre.

On the real walking recording (eval/runs/m4/walkreal_on_a.npz, eval/m4/follow_gap.py) the robot stays 21 cm from the
person on average (p90 35, max 47; the foot lock alone: 38 / 57 / 75), walking 5.6 m for their 5.4 m. The kick
recordings keep their kicks (robot lift / raw lift 0.91 -> 0.85 and 0.62 -> 0.57 with root translation; without it the
drift steps keep the robot within 30-40 cm of the centre instead of 70-90).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from policy_arena.core.math_utils import quat_from_yaw, quat_mul, yaw_of


@dataclass
class StepCfg:
    start_walk: float = 0.20  # m: the person's planted feet (their middle) this far from where they stood: they walk
    # (the feet, not the pelvis: a kick shakes the perceived pelvis by 10-20 cm, a kicking foot lands back home)
    start_drift: float = 0.25  # m: the robot this far from the ghost, the person standing calm: walk back
    calm_s: float = 1.0  # calm: both feet locked this long and the person still
    stop: float = 0.08  # m: the gap the steps end within
    person_tau_s: float = 0.4  # low-pass of the person's root (monocular depth noise)
    still_speed: float = 0.06  # m/s: the person slower than this stands
    anchor_tau_s: float = 2.0  # standing, where they stand follows their low-passed root this slowly
    step_s: float = 0.5  # one step: weight over (25 %), swing (60 %), weight back (15 %)
    pause_s: float = 0.1
    height: float = 0.06  # m: the swinging foot's rise
    max_fwd: float = 0.20  # m per pair along the heading (the robot makes ~half: re-aimed after each pair; longer
    # and the swinging leg cannot reach its target)
    max_side: float = 0.15  # m per pair across it (the X2's hips spread little: wider, the swinging foot misses)
    weight_shift: float = 0.85  # the standing foot's share of the weight during a swing
    reach_side: float = 0.045  # m: the pelvis goes at most this far sideways of the feet's middle (the X2's hip roll,
    # as FootLockCfg.shift_max_side): the COM is not chased over the standing foot further, the policy balances
    max_pairs: int = 8
    cooldown_s: float = 3.0
    blend_s: float = 0.25
    planted_h: float = 0.05  # m: a raw foot lower than this (and planted in the image) stands
    feet_tau_s: float = 0.2  # low-pass of a standing foot's raw position
    settled_s: float = 0.6  # the person still this long after walking: what remains is a drift (see ``abort``)
    # Steps that only bring a drifted robot back give the legs back at once when the person lifts a foot (a kick
    # coming), and wait ``cooldown_s``.


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class StepFollow:
    """The session's leg shaping: the foot lock while the person stands, generated steps while the robot follows.

    Called like the FootLock it wraps (``pose, contact -> pose``); other attributes are the lock's."""

    def __init__(self, lock, stand_pose, cfg: StepCfg | None = None):
        self.lock = lock
        self.step_cfg = cfg or StepCfg()
        self.dt = lock.dt
        self.stand_z = float(stand_pose.root_pos[2])
        feet, _ = lock._fk(stand_pose.root_pos, stand_pose.root_quat, stand_pose.joint_pos)
        self.width = float(np.linalg.norm(feet[0, :2] - feet[1, :2]))
        self.robot_xy = None  # the robot's root (world xy), set by the session while it follows
        self.reset()

    def __getattr__(self, name):
        return getattr(self.__dict__["lock"], name)

    def reset(self) -> None:
        self.lock.reset()
        self.mode = "idle"  # idle | step | out
        self.person = None  # low-passed person root (world xy)
        self.speed = 0.0
        self.anchor = None  # where the person stands: the middle of their planted feet
        self.stood = [None, None]  # each raw foot's low-passed position while it stands (held while lifted)
        self.lifted = [False, False]
        self.reason = None  # walk | drift: why the robot is stepping
        self.still_t = 0.0
        self.calm_t = 0.0
        self.cooldown = 0.0
        self.steps: list[tuple[int, np.ndarray]] = []  # (side, target xy) queued
        self.step_t = 0.0  # seconds into the current step
        self.from_xy = None  # where the current step's foot started
        self.pairs = 0
        self.next_lead = 0
        self.gen_feet = None  # generated feet (world xyz)
        self.q_legs = None
        self.gen_prev = None  # (drawn root, q) of the last generated frame
        self.gen_root = None  # the generated pelvis (world, where its feet are)
        self.last = None  # last output pose
        self.blend_from, self.blend_t = None, 0.0
        self.gap_cm = None
        self.step_stats = {"walks": 0, "drifts": 0, "pairs": 0, "gave_up": 0}

    @property
    def phase(self) -> str:
        return "step" if self.mode == "step" else self.lock.phase

    @property
    def locked(self) -> tuple[bool, bool]:
        return (False, False) if self.mode == "step" else self.lock.locked  # the generated steps hold no lock

    @property
    def stepping(self) -> bool:
        return self.mode == "step"

    # ------------------------------------------------------------------------------------------------ per frame

    def __call__(self, pose, contact=None):
        c = self.step_cfg
        xy = np.asarray(pose.root_pos[:2], float)
        if self.person is None:
            self.person = xy.copy()
        prev = self.person.copy()
        self.person += (1 - math.exp(-self.dt / c.person_tau_s)) * (xy - self.person)
        v = float(np.linalg.norm(self.person - prev)) / self.dt
        self.speed += (1 - math.exp(-self.dt / 0.2)) * (v - self.speed)
        self.still_t = self.still_t + self.dt if self.speed < c.still_speed else 0.0
        self._track_feet(pose, contact)
        self.cooldown = max(0.0, self.cooldown - self.dt)
        gap = None if self.robot_xy is None else self.person - self.robot_xy
        self.gap_cm = None if gap is None else round(100 * float(np.linalg.norm(gap)), 1)
        if self.mode == "step":
            out = self._step(pose, gap)
        else:
            out = self.lock(pose, contact)
            if self.mode == "out":
                self.blend_t += self.dt
                k = ease(self.blend_t / max(c.blend_s, 1e-6))
                out = self.blend_from.blend(out, k)
                if k >= 1:
                    self.mode = "idle"
            else:
                self._idle(out, gap)
        self.last = out
        return out

    def _track_feet(self, pose, contact) -> None:
        """Where the person's feet stand (raw stream: with root translation, where they are)."""
        c, lock = self.step_cfg, self.lock
        raw, _ = lock._fk(pose.root_pos, pose.root_quat, pose.joint_pos)
        a = 1 - math.exp(-self.dt / c.feet_tau_s)
        for s in range(2):
            planted = raw[s, 2] - lock.floor_z < c.planted_h and (contact is None or contact[s] > 0.5)
            self.lifted[s] = not planted
            if self.stood[s] is None:
                self.stood[s] = raw[s, :2].copy()
            elif planted:
                self.stood[s] = self.stood[s] + a * (raw[s, :2] - self.stood[s])
        mid = (self.stood[0] + self.stood[1]) / 2
        if self.anchor is None:
            self.anchor = mid.copy()
        self.feet_mid = mid

    def _idle(self, out, gap) -> None:
        c = self.step_cfg
        still = self.speed < c.still_speed
        self.calm_t = self.calm_t + self.dt if still and self.lock.phase == "double" else 0.0
        if still and not any(self.lifted):
            self.anchor += (1 - math.exp(-self.dt / c.anchor_tau_s)) * (self.feet_mid - self.anchor)
        if gap is None or self.cooldown > 0 or float(np.linalg.norm(gap)) <= c.stop:
            return
        walks = float(np.linalg.norm(self.feet_mid - self.anchor)) > c.start_walk
        drifts = float(np.linalg.norm(gap)) > c.start_drift and self.calm_t >= c.calm_s and not any(self.lifted)
        if walks or drifts:
            self.reason = "walk" if walks else "drift"
            self.step_stats["walks" if walks else "drifts"] += 1
            self._start(out, gap)

    def _start(self, out, gap) -> None:
        lock = self.lock
        feet, _ = lock._fk(out.root_pos, out.root_quat, out.joint_pos)
        feet[:, 2] = lock.floor_z
        self.gen_feet = feet
        self.q_legs = out.joint_pos.copy()
        self.gen_prev = self.gen_root = None
        self.mode, self.pairs, self.steps = "step", 0, []
        self.blend_from, self.blend_t = out, 0.0
        self._plan(gap, yaw_of(out.root_quat))

    def _plan(self, gap, yaw) -> bool:
        """Queue the next pair toward closing ``gap``; False when there is nothing (left) to do."""
        c = self.step_cfg
        if gap is None:
            return False
        fwd, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        a = min(max(float(gap @ fwd), -c.max_fwd), c.max_fwd)
        b = min(max(float(gap @ left), -c.max_side), c.max_side)
        if math.hypot(a, b) <= c.stop / 2:
            return False
        d = a * fwd + b * left
        lead = 0 if b > 0.02 else 1 if b < -0.02 else self.next_lead
        self.next_lead = 1 - lead
        lead_to = self.gen_feet[lead, :2] + d
        side = -1.0 if lead == 0 else 1.0  # the other foot: to the right of the left one, and so on
        self.steps = [(lead, lead_to), (1 - lead, lead_to + side * self.width * left)]
        self.step_t, self.from_xy = 0.0, None
        self.pairs += 1
        self.step_stats["pairs"] += 1
        return True

    def _step(self, pose, gap):
        c = self.step_cfg
        yaw = yaw_of(pose.root_quat)
        if self.reason == "walk" and self.still_t >= c.settled_s:
            self.reason = "drift"  # they stopped: the rest only brings the robot back
        if self.reason == "drift" and any(self.lifted):
            self.step_stats["aborts"] = self.step_stats.get("aborts", 0) + 1
            self.cooldown = c.cooldown_s
            return self._finish(pose)  # a leg move coming: the legs are the person's again
        if not self.steps:
            done = gap is None or (float(np.linalg.norm(gap)) <= c.stop and self.speed < c.still_speed)
            if self.pairs >= c.max_pairs and not done:
                self.step_stats["gave_up"] += 1
                self.cooldown = c.cooldown_s
                done = True
            if done or not self._plan(gap, yaw):
                return self._finish(pose)
        side, target = self.steps[0]
        if self.from_xy is None:
            self.from_xy = self.gen_feet[side, :2].copy()
        u = self.step_t / c.step_s
        stance = c.weight_shift if side == 1 else 1 - c.weight_shift  # the left foot's share, the other one swinging
        feet = self.gen_feet.copy()
        if u < 0.25:
            w = 0.5 + (stance - 0.5) * ease(u / 0.25)
        elif u < 0.85:
            s = (u - 0.25) / 0.6
            feet[side, :2] = self.from_xy + ease(s) * (target - self.from_xy)
            feet[side, 2] += c.height * math.sin(math.pi * s)
            w = stance + (0.5 - stance) * 0.5 * ease((s - 0.5) / 0.5)  # the body goes along over the second half
        else:
            feet[side, :2] = target
            w = stance + (0.5 - stance) * (0.5 + 0.5 * ease((u - 0.85) / 0.15))
        self.step_t += self.dt
        if self.step_t >= c.step_s + c.pause_s:
            self.gen_feet[side, :2] = target
            self.steps.pop(0)
            self.step_t, self.from_xy = 0.0, None
        out = self._frame(pose, feet, w, yaw)
        if self.blend_from is not None:  # in from the lock's last frame
            self.blend_t += self.dt
            k = ease(self.blend_t / max(c.blend_s, 1e-6))
            out = self.blend_from.blend(out, k)
            if k >= 1:
                self.blend_from = None
        return out

    def _frame(self, pose, feet, weight, yaw):
        """The stream's upper body on legs standing on ``feet`` (the COM over them by ``weight``, the left share)."""
        lock = self.lock
        quat = pose.root_quat
        q = pose.joint_pos.copy()
        for leg in lock.legs:
            q[leg] = self.q_legs[leg]
        fwd, left = np.array([math.cos(yaw), math.sin(yaw)]), np.array([-math.sin(yaw), math.cos(yaw)])
        under = weight * feet[0, :2] + (1 - weight) * feet[1, :2] + lock.cfg.com_fwd * fwd
        mid = feet[:, :2].mean(0)
        reach = self.step_cfg.reach_side
        flat = [quat_mul(quat_from_yaw(yaw), f) for f in lock.flat]
        root = np.array([*(feet[:, :2].mean(0)), self.stand_z]) if self.gen_root is None else self.gen_root.copy()
        for _ in range(4):
            root[:2] += under - lock._com(root, quat, q)[:2]
            side = float((root[:2] - mid) @ left)
            root[:2] += (min(max(side, -reach), reach) - side) * left
            for s in range(2):
                q, _ = lock._solve_leg(s, root, quat, q, feet[s], flat[s])
        self.q_legs = q.copy()
        self.gen_root = root.copy()
        got, _ = lock._fk(root, quat, q)
        self.miss = float(np.abs(got - feet).max())  # how far the legs miss the generated feet (m)
        # drawn where the person is: the generated pelvis's place over its feet, around the person's root
        out_root = np.array([*(self.person + root[:2] - feet[:, :2].mean(0)), root[2]])
        jv, lin = pose.joint_vel.copy(), np.zeros(3)
        if self.gen_prev is not None:
            p_root, p_q = self.gen_prev
            for leg in lock.legs:
                jv[leg] = (q[leg] - p_q[leg]) / self.dt
            lin = (out_root - p_root) / self.dt
        self.gen_prev = (out_root.copy(), q.copy())
        return type(pose)(out_root, quat.copy(), q, jv, lin, pose.root_ang_vel_w.copy())

    def _finish(self, pose):
        """Back to the foot lock, fresh (it locks the feet where they stand now), blended in from the last step."""
        self.lock.reset()
        self.mode, self.steps = "out", []
        self.blend_from, self.blend_t = self.last if self.last is not None else pose, 0.0
        self.anchor = self.feet_mid.copy()
        self.calm_t = 0.0
        out = self.lock(pose)
        return self.blend_from.blend(out, 0.0)
