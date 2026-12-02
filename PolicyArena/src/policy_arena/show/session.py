"""A live show session: the x2motion stream turned into the reference one policy agent tracks.

``ShowSession`` sits between the bridge (``show/link.py``) and the agent. Before every control step it appends
frames to the agent's ``LiveRefTrack`` until the track holds the policy's lookahead (``K`` frames past the frame the
agent tracks next): the whole stream is delayed so that the K future frames the policy previews are real ones.
What it appends depends on the mode:

* ``waiting`` / ``stand``: the robot's neutral stand (robot.yaml ``stand:``, MorphMimic teleop's IDLE pose; the
  default pose standing on the floor without one), its knees bent ``foot_min_knee_deg`` (what the foot lock makes
  of a person standing straight; 0: as it is), at the origin facing forward (+x);
* ``entering``: the live stream blended in from the stand over ``entry_blend_s``;
* ``live``: the live stream through a jitter buffer ``extra_buffer`` frames deep, optionally smoothed (a centred
  Gaussian of ``smoothing`` frames: x2motion's camera retargeting jitters, a little smoothing makes the policy track
  it better). How the smoothing's need for future frames is met is ``latency_mode``:

  - ``legacy``: a frame enters the track only once its kernel's future half has arrived, fully smoothed: the
    smoothing costs r + 1 more frames of delay (r = ceil(3 * smoothing));
  - ``preview``: a frame enters the track at once (it is the newest preview frame, the policy only plans with it),
    smoothed over what has arrived (the newest frame stands in for the future ones), and is re-smoothed in place
    (forward kinematics, foot lock) once its future has arrived, r + 1 steps later. The policy reads a frame as its
    current target K - 1 steps after it was appended (its observation is taken at the end of the step before), so
    the smoothing costs no delay with K >= r + 2, else max(0, r + 2 - K) frames are held back so that the frame read
    as the target is final; the preview's newest frames are noisier. With the foot lock a second lock follows the
    provisional frames, the session's lock the final ones;
* ``fallen``: nothing (the robot lies still for ``fall_pause_s``), then the robot is reset onto the stand.

One fixed frame, the camera's: the stream's own frame is the world. x2motion puts the person in it (``heading``
camera: a person facing the camera faces +x; start: the first heading is +x, until a re-zero; the position is the
origin, or with ``root_translation`` the person's displacement since the bridge started), and nothing here moves it
after the robot: not on entering, not after a fall, and the ghost is drawn where the reference is. The stand is in
the same frame (the origin, facing +x). The robot's drift away from it (the policy's goal is position-free) shows
as the robot standing off its ghost. Blends interpolate joints and root position and slerp the root orientation;
the tracked bodies follow from the forward kinematics of each appended frame.

Rounds (``trigger``): with ``auto`` the stream is followed whenever a person is seen, forever (a fall resets the
robot where it fell). With ``button`` / ``zone`` the robot only follows during a round: ``start(source)`` (the page's
start button, or with ``zone`` a new person locked in the bridge's standing zone for ``start_confirm_s``) resets it
to the origin and starts one, ``stop(reason)`` (``round_s`` over, the stop button) ends it, back to the stand where
the robot is. ``respawn(reason)`` (a fall, a mimic anomaly) puts the robot back on the stand at the origin, the round
and its clock going on. A person who was locked during a round does not start the next one by standing on.

No threads: the stage calls it with its lock held. Times are the stage's simulated time; ``now`` (wall clock) only
tells a paused stage from a running one.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from policy_arena.core.math_utils import (
    projected_gravity,
    quat_conj,
    quat_from_rotvec,
    quat_from_yaw,
    quat_mul,
    rotvec,
    slerp_one,
    yaw_of,
)
from policy_arena.core.reference import FrameFK, LiveRefTrack, map_joints, robot_joints

TRIGGERS = ("auto", "button", "zone")
NO_ACTOR = -1  # x2u.zone: nobody locked
JUMP_FRAMES = 50  # further behind the stream than this (1 s at 50 Hz): jump to it
CATCH_UP_FRAMES = 3  # more than extra + this behind: play two frames per step
PAUSE_RESYNC_S = 0.5
TRIM_SETTLE_S, TRIM_TAU_S, TRIM_MAX_DEG = 1.0, 2.0, 5.0  # stand trim: settle first, time constant, bound  # a wall-clock gap this long between steps (pause, stall): re-enter the stream


# ------------------------------------------------------------------ left-right mirror (the play page's warm-up)

FLIP_Y = np.array([1.0, -1.0, 1.0])  # a position or velocity under the reflection y -> -y
FLIP_AXIAL = np.array([-1.0, 1.0, -1.0])  # an axial vector (angular velocity) under the same reflection
FLIP_QUAT = np.array([1.0, -1.0, 1.0, -1.0])  # a wxyz rotation R -> M R M (M = diag(1, -1, 1))


def side_partner(name: str) -> str:
    """The joint on the other side (``left_*`` <-> ``right_*``); a joint on the body's middle is its own partner."""
    if name.startswith("left_"):
        return "right_" + name[len("left_"):]
    if name.startswith("right_"):
        return "left_" + name[len("right_"):]
    return name


def mirror_map(robot, names) -> tuple[np.ndarray, np.ndarray]:
    """For the stream's joints ``names``: the column of each joint's partner on the other side and the sign its angle
    takes in the mirror image (the reflection through the body's sagittal plane, y -> -y).

    The reflection M turns a rotation by t about the axis a into one by -t about M a: a hinge about the body's y axis
    (pitch, knee, elbow: M a = -a) keeps its angle, one about x or z (roll, yaw) changes sign. That holds when the two
    sides are built alike: every partner exists, with the same principal axis (checked here, ValueError otherwise).
    On X2 Ultra (this robot's model and x2motion's x2_ultra.xml) the forward kinematics of 200 random poses over the
    full joint ranges give the mirrored pose's bodies as the reflected partner bodies to within 3.3 mm, which is the
    model's own left-right asymmetry (wrist and elbow offsets, 2.5 mm at the zero pose)."""
    names = list(names)
    if not any(n.startswith(("left_", "right_")) for n in names):  # sides named otherwise: nothing would be swapped
        raise ValueError("the stream has no left_* / right_* joints")
    col = {n: i for i, n in enumerate(names)}
    ids = dict(zip(robot.joint_names, robot.joint_ids))
    hinge = int(mujoco.mjtJoint.mjJNT_HINGE)
    perm, sign = [], []
    for n in names:
        p = side_partner(n)
        if p not in col:
            raise ValueError(f"joint {n!r} has no partner {p!r} in the stream")
        if n not in ids or p not in ids:
            raise ValueError(f"joint {n!r} or {p!r} is not a joint of robot {robot.name}")
        if int(robot.model.jnt_type[ids[n]]) != hinge or int(robot.model.jnt_type[ids[p]]) != hinge:
            raise ValueError(f"joint {n!r} or {p!r} is not a hinge")
        a, b = robot.model.jnt_axis[ids[n]], robot.model.jnt_axis[ids[p]]
        k = int(np.argmax(np.abs(a)))
        if abs(abs(a[k]) - 1.0) > 1e-6 or np.abs(a - b).max() > 1e-6:
            raise ValueError(f"joint {n!r}: axis {a} (partner {p!r}: {b}) is not one shared principal axis")
        perm.append(col[p])
        sign.append(1.0 if k == 1 else -1.0)
    return np.array(perm, dtype=int), np.array(sign)


def mirror_frame(frame, perm: np.ndarray, sign: np.ndarray):
    """A stream frame mirrored left-right (``mirror_map``): the partner joints' angles with their signs, the root
    reflected through the world's x-z plane (any vertical plane would do: the heading alignment absorbs the
    difference), the image's foot contact flags (left, right) swapped. Applying it twice gives the frame back."""
    contact = getattr(frame, "contact", None)
    extra = {} if contact is None else {"contact": np.asarray(contact)[::-1].copy()}
    return dataclasses.replace(
        frame,
        joint_pos=sign * np.asarray(frame.joint_pos, dtype=np.float64)[perm],
        joint_vel=sign * np.asarray(frame.joint_vel, dtype=np.float64)[perm],
        root_pos_w=np.asarray(frame.root_pos_w, dtype=np.float64) * FLIP_Y,
        root_quat_w=np.asarray(frame.root_quat_w, dtype=np.float64) * FLIP_QUAT,
        root_lin_vel_w=np.asarray(frame.root_lin_vel_w, dtype=np.float64) * FLIP_Y,
        root_ang_vel_w=np.asarray(frame.root_ang_vel_w, dtype=np.float64) * FLIP_AXIAL,
        **extra,
    )


SMOOTHING = (0.0, 1.0, 2.0, 3.0)  # the smoothing levels offered (Gaussian sigma, frames)
LATENCY_MODES = ("legacy", "preview")  # how the smoothing gets its future frames (module docstring)


@dataclass
class ShowCfg:
    extra_buffer: int = 0  # jitter buffer frames on top of the lookahead
    lookahead: int | None = None  # frames the stream is delayed for the policy's preview (None: the policy's whole window;
    # fewer: the window's later frames repeat the newest one, as at a clip's end in training)
    smoothing: float = 2.0  # sigma (frames) of the centred Gaussian over the live frames; 0: off
    latency_mode: str = "legacy"  # legacy: wait for the smoothing's future (+r+1 frames); preview: re-smooth in place
    entry_blend_s: float = 0.5
    stand_blend_s: float = 1.0
    symmetric: bool = True  # the policy averaged with its mirror image (symmetry.py): no learnt left-right lean
    stand_trim: bool = True  # on the stand, turn the reference against the robot's own steady lean (stand_trim below)
    fall_pause_s: float = 1.0
    fall_height: float = 0.3  # pelvis below this height (m) is a fall
    fall_tilt_deg: float = 60.0  # or pelvis tilt above this
    foot_lock: bool = True  # M4: lock planted reference feet and place the COM (footlock.py); the other foot_* need it
    foot_balance: bool = True  # M4: with foot_lock, move the COM over the feet by shifting the pelvis (and gate lifts)
    foot_gate: bool = True  # M4: with foot_balance, a lifting foot waits until the COM is over the other one
    foot_swing_gain: float = 1.3  # M4: on one foot, the free hip's flexion is scaled by this (the policy undershoots)
    foot_retract_h: float = 0.12  # M4: on one foot, below this (m) the free foot is drawn back toward its home (0: off)
    foot_home_radius: float = 0.20  # M4: a foot landing this near (m) where it last stood locks there (0: off)
    foot_square: bool = True  # M4: with foot_lock, align a landing foot front-to-back with the standing one
    foot_settle: bool = True  # M4: with foot_lock, locks creep to a raw stance that stays away from them
    foot_min_knee_deg: float = 30.0  # M4: with foot_lock, lower the pelvis to bend both knees this much; the stand's
    # knees bend exactly this much (0: off, the robot's own stand)
    foot_com_fwd: float | None = None  # M4: the COM's place ahead of the ankles, m (None: the stand's, 0.031)
    foot_contact: bool = True  # M4: with foot_lock, use the image's contact flags (M2) when the stream has them
    step_follow: bool = True  # M7: with foot_lock, generated steps after a walking person and back to a drifted ghost
    lost_stand_s: float = 1.0  # M6: invalid frames (out of view or of the zone) this long: back to the stand (0: hold)
    trigger: str = "auto"  # what starts a round: auto (always on) | button | zone (button, or a new person in the zone)
    round_s: float = 100.0  # a round's length (button / zone; 0: no limit)
    start_confirm_s: float = 0.5  # zone: a new person locked this long starts a round (with the zone's 1 s acquire: ~1.5 s)


def smoothing_radius(sigma: float) -> int:
    """Frames on each side the smoothing kernel reaches."""
    return int(math.ceil(3 * sigma)) if sigma > 0 else 0


def gaussian_kernel(sigma: float) -> np.ndarray:
    r = smoothing_radius(sigma)
    if r == 0:
        return np.ones(1)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    return k / k.sum()


@dataclass
class Sample:
    """A reference frame of the stream (x2motion's layout: source joint order, world frame of the person)."""

    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_pos_w: np.ndarray
    root_quat_w: np.ndarray
    root_lin_vel_w: np.ndarray
    root_ang_vel_w: np.ndarray


@dataclass
class Pose:
    """One reference frame in the robot's joint order (world frame, wxyz)."""

    root_pos: np.ndarray
    root_quat: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    root_lin_vel_w: np.ndarray
    root_ang_vel_w: np.ndarray

    def still(self) -> Pose:
        z = np.zeros(3)
        return Pose(self.root_pos.copy(), self.root_quat.copy(), self.joint_pos.copy(), np.zeros_like(self.joint_vel), z, z.copy())

    def blend(self, to: Pose, t: float) -> Pose:
        lerp = lambda a, b: (1 - t) * a + t * b  # noqa: E731
        return Pose(lerp(self.root_pos, to.root_pos), slerp_one(self.root_quat, to.root_quat, t),
                    lerp(self.joint_pos, to.joint_pos), lerp(self.joint_vel, to.joint_vel),
                    lerp(self.root_lin_vel_w, to.root_lin_vel_w), lerp(self.root_ang_vel_w, to.root_ang_vel_w))


@dataclass
class _Provisional:
    """Preview mode: a live frame appended before its smoothing kernel's future had arrived, and how it was made."""

    index: int  # track frame
    seq: int  # stream frame smoothed around
    frame: object  # that frame (stands in for frames of another heading epoch)
    held: bool  # an underrun's hold (velocities zero)
    align: tuple  # the heading / origin alignment it was turned with
    contact: object  # the image's foot contact flags for the foot lock
    blend: tuple[Pose, float] | None  # the blend it was appended with (from, weight)


class ShowSession:
    def __init__(self, stage, agent, bridge, cfg: ShowCfg | None = None, now=time.monotonic):
        self.stage, self.agent, self.bridge = stage, agent, bridge
        self.cfg = cfg or ShowCfg()
        self.now = now
        self.robot = robot = agent.robot
        self.dt = agent.control_dt
        self.K_policy = int(getattr(getattr(agent.backend, "obj", None), "lookahead_frames", 0) or self._layout_lookahead() or 10)
        self.K = self._effective_lookahead()
        self.track = LiveRefTrack(robot, 1.0 / self.dt, capacity=max(256, 4 * (self.K_policy + JUMP_FRAMES)))
        self._apply_symmetric()
        self.stand_pose = self._make_stand()
        self.footlock = None
        self._preview_lock = None  # preview mode: the foot lock of the provisional frames
        self._make_footlocks()
        self.mode = "waiting"
        # Stand trim: a policy holding the upright stand settles a few degrees off it (SuperMimic 13k: the torso 2 deg to
        # the left, the COM 4 cm). On the stand the reference's root is turned against the robot's measured torso tilt,
        # slowly (TRIM_TAU_S) and at most TRIM_MAX_DEG, so the robot ends upright; learnt per policy (a new session).
        self.trim = np.zeros(3)  # rotation vector (world) applied to the stand reference
        self._stand_steps = 0
        torso = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_BODY, robot.prefix + "torso_link")
        self._trim_body = torso if torso >= 0 else robot.root_body_id
        self.falls = self.underruns = self.jumps = self.resets = 0
        self.lost = False
        self.valid = False
        self.played: int | None = None  # bridge sequence number of the last live frame played
        self.newest: int | None = None
        self.frame_info: dict = {}
        self._buf: dict[int, object] = {}
        self._generation = None
        self._joint_map = None
        # Left-right mirror of the stream (set_mirror; the play page's warm-up): on, and the stream's (perm, sign)
        # (mirror_map; None: not built yet, or the stream's joints cannot be mirrored: then frames pass unmirrored).
        self.mirror = False
        self._mirror_map: tuple[np.ndarray, np.ndarray] | None = None
        self._align: tuple[float, np.ndarray, np.ndarray] | None = None  # (yaw, person origin xy, robot origin xy): identity
        self._epoch: int | None = None
        self._head: Pose | None = None  # the last appended frame
        self._pending: deque[_Provisional] = deque()  # preview mode: appended frames still to be re-smoothed
        self.rewrites = 0  # preview mode: frames re-smoothed in place
        self._stand_at: Pose | None = None  # the stand placed where the robot was when it entered the stand
        self._blend: tuple[Pose, int, int] | None = None  # (from, steps, done)
        self._blend_at: tuple[Pose, int, int] | None = None  # the last blend applied: (from, steps, track index of step 0)
        self._entered_steps = 0
        self._behind_since: float | None = None
        self._lost_since: float | None = None
        self._fallen_until = 0.0
        self._last_wall: float | None = None
        self.history = {key: deque(maxlen=300) for key in ("time", "delay_ms", "lag_frames", "latency_ms")}
        if self.cfg.trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {', '.join(TRIGGERS)}, got {self.cfg.trigger!r}")
        self.round = "running" if self.cfg.trigger == "auto" else "idle"
        self.round_source: str | None = "auto" if self.cfg.trigger == "auto" else None
        self.rounds = self.respawns = 0
        self.last_stop: str | None = None
        self._round_started = 0.0
        self._used_actors: set[int] = set()  # zone actors that were locked during a round: they start none
        self._candidate: tuple[int, float] | None = None  # (zone actor, stage time it was first seen locked)
        self._tell_bridge()

    # ------------------------------------------------------------------ setup

    def _make_footlocks(self) -> None:
        """(Re)build the foot locks from ``cfg`` (fresh state: the feet lock again within a few frames)."""
        self.footlock = self._preview_lock = None
        if not self.cfg.foot_lock:
            return
        from policy_arena.show.footlock import FootLock, FootLockCfg, has_legs

        if not has_legs(self.robot):
            self.stage.log(f"foot lock off: {self.robot.name} has no X2 legs", "warning")
            return
        c = self.cfg
        lock_cfg = FootLockCfg(balance=c.foot_balance, gate=c.foot_gate, swing_gain=c.foot_swing_gain,
                               retract_h=c.foot_retract_h, home_radius=c.foot_home_radius,
                               min_knee_deg=c.foot_min_knee_deg, square=c.foot_square, settle=c.foot_settle)
        if c.foot_com_fwd is not None:
            lock_cfg.com_fwd = c.foot_com_fwd
        self.footlock = FootLock(self.robot, self.dt, self.stand_pose, lock_cfg)
        self._preview_lock = FootLock(self.robot, self.dt, self.stand_pose, lock_cfg)
        if c.step_follow:
            from policy_arena.show.stepper import StepFollow

            self.footlock = StepFollow(self.footlock, self.stand_pose)
            self._preview_lock = StepFollow(self._preview_lock, self.stand_pose)

    def _feed_robot(self) -> None:
        """The step follow aims at closing the robot-to-ghost gap: where the robot is (while it follows the stream)."""
        xy = self.robot.root_pos(self.agent.data)[:2].copy() if self.mode in ("entering", "live") else None
        for lock in (self.footlock, self._preview_lock):
            if lock is not None and hasattr(lock, "robot_xy"):
                lock.robot_xy = xy

    def configure(self, **changes) -> None:
        """Change ShowCfg fields while the show runs (the page's control panel): the lookahead, the latency mode and
        the trigger through their own handling, any ``foot_*`` field rebuilds the foot locks."""
        unknown = [key for key in changes if not hasattr(self.cfg, key)]
        if unknown:
            raise ValueError(f"unknown session settings: {', '.join(unknown)}")
        foot = knee = False
        for key, value in changes.items():
            if key == "lookahead":
                self.set_lookahead(value)
            elif key == "symmetric":
                self.cfg.symmetric = bool(value)
                self._apply_symmetric()
            elif key == "latency_mode":
                self.set_latency_mode(value)
            elif key == "trigger":
                self.set_trigger(value)
            elif getattr(self.cfg, key) != value:
                setattr(self.cfg, key, value)
                foot = foot or key.startswith("foot_") or key == "step_follow"
                knee = knee or key == "foot_min_knee_deg"
        if knee:
            self._restand()
        if foot:
            self._make_footlocks()
            self.stage.log("foot lock settings changed: the feet lock again", "info")

    def set_trigger(self, trigger: str) -> None:
        """Change what starts a round; the round in progress ends (``auto``: following starts at once)."""
        if trigger not in TRIGGERS:
            raise ValueError(f"trigger must be one of {', '.join(TRIGGERS)}, got {trigger!r}")
        if trigger == self.cfg.trigger:
            return
        self.cfg.trigger = trigger
        self.round = "running" if trigger == "auto" else "idle"
        self.round_source = "auto" if trigger == "auto" else None
        self._round_started = self.stage.time
        self._candidate = None
        self._tell_bridge()
        self.stage.log(f"round trigger: {trigger}", "info")

    def _effective_lookahead(self) -> int:
        want = self.cfg.lookahead
        return self.K_policy if want is None else int(min(max(int(want), 1), self.K_policy))

    def set_lookahead(self, frames: int | None) -> None:
        """Change the stream delay. Shorter: the frames buffered beyond it are dropped and the playout continues from
        the stream's present (blended); longer: the robot holds until the stream has filled the new window."""
        self.cfg.lookahead = frames
        K = self._effective_lookahead()
        if K == self.K:
            return
        old, self.K = self.K, K
        a = self.agent
        if K < old and a.ref is self.track and self.track.last > a.frame + K:
            self.track.truncate(a.frame + K)
            self._finalize(force=True)
            t, i = self.track, self.track.last
            self._head = Pose(t.root_pos[i].copy(), t.root_quat[i].copy(), t.joint_pos[i].copy(), t.joint_vel[i].copy(),
                              t.root_lin_vel_w[i].copy(), t.root_ang_vel_w[i].copy())
            if self.mode in ("entering", "live"):
                self._blend = None
                self.resync()
            else:
                self._resume_blend()
        self.stage.log(f"lookahead {K} frames ({K * self.dt * 1000:.0f} ms)", "info")

    def _resume_blend(self) -> None:
        """The track was cut back to ``_head`` off the stream (a shorter lookahead): a blend to the stand that the cut
        frames carried goes on from the head (the stand is not reached in one frame)."""
        last, pending, applied = self.track.last, self._blend, self._blend_at
        if pending is not None and pending[2] == 0:  # set, not applied yet: from the new head
            self._blend = (self._head.still(), pending[1], 0)
        elif applied is None or last >= applied[2] + applied[1]:  # the head is past every blend
            self._blend = None
        elif last > applied[2]:  # the head is inside the blend: on along it
            self._blend = (applied[0], applied[1], last - applied[2])
        else:  # the blend began after the head: again, from the head
            self._blend = (self._head.still(), applied[1], 0)

    def _layout_lookahead(self) -> int:
        """Frames past the tracked one that the policy's reference windows read: frames t .. t + (frames - 1) * step;
        one more than the last offset (frames with step 1), as for MorphMimic's t+1 .. t+K."""
        k = 0
        for g in getattr(self.agent, "groups", {}).values():
            for t in getattr(g, "terms", []):
                name, params = (t[0], t[2]) if isinstance(t, tuple) else (getattr(t, "name", ""), vars(t))
                if name == "motion_future":
                    frames, step = int(params.get("frames", 10)), int(params.get("step", 1))
                    k = max(k, (frames - 1) * step + 1)
        return k

    def _apply_symmetric(self) -> None:
        """Symmetrized inference on or off (``cfg.symmetric``); a policy or robot that cannot be mirrored stays as it
        is, with a warning. Takes effect at the next step (stateless backends: nothing to reset)."""
        a = self.agent
        if bool(self.cfg.symmetric) == a.symmetric:
            return
        try:
            a.set_symmetric(self.cfg.symmetric)
        except ValueError as e:
            self.stage.log(f"symmetric policy off: {e}", "warning")
            return
        self.stage.log(f"symmetric policy {'on' if a.symmetric else 'off'}", "info")

    def _make_stand(self) -> Pose:
        """The stand for the current settings: its knees bent ``foot_min_knee_deg`` (0: the robot's own stand)."""
        knee = float(self.cfg.foot_min_knee_deg or 0.0)
        if knee > 0:
            from policy_arena.show.footlock import has_legs

            if has_legs(self.robot):
                try:
                    return self._stand_pose(knee)
                except ValueError as e:
                    self.stage.log(f"stand: {e}; the robot's own stand is used", "warning")
        return self._stand_pose()

    def _restand(self) -> None:
        """The knee bend changed: a new stand. A robot on the stand moves into it over ``stand_blend_s``; otherwise
        the next stand is the new one."""
        self.stand_pose = self._make_stand()
        if self.mode in ("stand", "waiting") and self._stand_at is not None:
            self._stand_at = self.stand_pose
            self._blend_from_head(self.cfg.stand_blend_s)

    def _stand_pose(self, knee_deg: float = 0.0) -> Pose:
        """The neutral stand (robot.yaml ``stand:``, else the default pose) on the floor at the origin, facing +x;
        ``knee_deg`` > 0: both knees bent that much, feet flat and the COM where it was (footlock.bend_stand)."""
        r = self.robot
        stand = (r.spec.extra or {}).get("stand") or {}
        J = len(r.joint_names)
        q = r.default_joint_pos.copy()
        for name, value in (stand.get("joint_pos") or {}).items():
            if name in r.joint_names:
                q[r.joint_names.index(name)] = float(value)
        quat = np.asarray(stand.get("base_quat", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
        quat /= np.linalg.norm(quat)
        if knee_deg > 0:
            from policy_arena.show.footlock import bend_stand

            q = bend_stand(r, quat, q, knee_deg)
        if stand.get("base_pos") is not None and knee_deg <= 0:
            pos = np.asarray(stand["base_pos"], dtype=np.float64) + np.array([0.0, 0.0, 0.01])  # just above the floor
        else:  # the default pose standing on the floor
            fk = FrameFK(r)
            qpos, qvel = fk.qpos_qvel(np.array([0.0, 0.0, 1.0]), quat, q, np.zeros(3), np.zeros(3), np.zeros(J))
            pen = fk(qpos, qvel)[4]
            pos = np.array([0.0, 0.0, 1.0 + (pen if np.isfinite(pen) else 0.0) + 0.01])
        z = np.zeros(3)
        return Pose(pos, quat, q, np.zeros(J), z, z.copy())

    # ------------------------------------------------------------------ robot

    def _robot_pose(self) -> tuple[float, np.ndarray]:
        d, r = self.agent.data, self.robot
        return yaw_of(r.root_quat(d)), r.root_pos(d)[:2].copy()


    # ------------------------------------------------------------------ track

    def _append(self, pose: Pose) -> tuple[int, tuple[Pose, float] | None]:
        """Append (blended); the track index and the blend applied (from, weight of ``pose``)."""
        blend = None
        if self._blend is not None:
            start, steps, done = self._blend
            done += 1
            blend = (start, min(1.0, done / steps))
            pose = start.blend(pose, blend[1])
            self._blend = None if done >= steps else (start, steps, done)
        index = self.track.append(pose.root_pos, pose.root_quat, pose.joint_pos, pose.joint_vel, pose.root_lin_vel_w,
                                  pose.root_ang_vel_w)
        if blend is not None:
            self._blend_at = (start, steps, index - done)
        self._head = pose
        return index, blend

    def _blend_from_head(self, seconds: float) -> None:
        if self._head is not None:
            self._blend = (self._head.still(), max(1, round(seconds / self.dt)), 0)

    def reset_to_stand(self, reason: str, center: bool = False) -> None:
        """Reset the robot onto the stand and track it. The stand is in the camera's frame, at the origin facing
        forward, wherever the robot was (``center``: kept for the callers, the same either way)."""
        a = self.agent
        if a.ref is not None and a.metrics is not None:
            self.stage.record_episode(a, reason)
        self._stand_at = self.stand_pose
        self.track.clear()
        self._pending.clear()
        self._blend, self._blend_at, self._head, self._align, self._epoch = None, None, None, None, None
        self.played, self._lost_since = None, None
        for _ in range(self.K + 1):
            self._append(self._stand_at)
        a.ref, a.error = self.track, None
        a.ghost_shift = None
        a.reset(0)
        self.mode = "stand" if self._bridge_up() else "waiting"
        self.resets += 1
        self._last_wall = None

    def _go_stand(self, reason: str) -> None:
        """Leave the stream: blend from the current head to the stand (no reset)."""
        if self.mode in ("entering", "live"):
            self.stage.log(f"{reason}: back to the stand", "warning")
            self._finalize(force=True)
            self._stand_at = self.stand_pose
            self._blend_from_head(self.cfg.stand_blend_s)
        self.mode = "stand" if self._bridge_up() else "waiting"
        self.played, self._align, self._epoch, self._lost_since = None, None, None, None

    # ------------------------------------------------------------------ rounds

    def _tell_bridge(self) -> None:
        if self.bridge is not None and hasattr(self.bridge, "set_round"):
            self.bridge.set_round(self.round)

    @property
    def zone(self) -> dict | None:
        """The bridge's standing zone (its newest ZONE snapshot), while the bridge runs."""
        zone = getattr(self.bridge, "zone", None) if self._bridge_up() else None
        return zone if isinstance(zone, dict) else None

    @property
    def zone_trigger(self) -> bool:
        """``zone`` trigger with a calibrated zone (else rounds start by the button only)."""
        zone = self.zone
        return self.cfg.trigger == "zone" and zone is not None and bool(zone.get("calibrated"))

    def _zone_actor(self) -> int:
        zone = self.zone
        if zone is None or not zone.get("present"):
            return NO_ACTOR
        return int(zone.get("actor_id", NO_ACTOR))

    def start(self, source: str) -> bool:
        """Start a round (``source``: button | zone): the robot back on the stand at the origin, facing forward; it
        enters the stream when it sees the person. False when a round runs already (or with the auto trigger)."""
        if self.round == "running":
            return False
        self.reset_to_stand("round start", center=True)
        self.round, self.round_source, self.last_stop = "running", source, None
        self._round_started = self.stage.time
        self.rounds += 1
        self._candidate = None
        actor = self._zone_actor()
        if actor != NO_ACTOR:
            self._used_actors.add(actor)
        self._tell_bridge()
        limit = f", {self.cfg.round_s:g} s" if self.cfg.round_s > 0 else ""
        self.stage.log(f"round {self.rounds} started ({source}{limit})", "info")
        return True

    def stop(self, reason: str) -> bool:
        """End the round (``reason``: time | button | ...): back to the stand where the robot is, waiting for the
        next start. False when no round runs (or with the auto trigger: it never ends)."""
        if self.round != "running" or self.cfg.trigger == "auto":
            return False
        self.round, self.last_stop = "idle", reason
        self._candidate = None
        if self.mode != "fallen":
            self._go_stand(f"round over ({reason})")
        self._tell_bridge()
        self.stage.log(f"round {self.rounds} over: {reason}", "info")
        return True

    def respawn(self, reason: str) -> None:
        """An anomaly (a fall, a mimic anomaly): the robot back on the stand at the origin, facing forward (with the
        auto trigger: where it is, as before rounds existed). A round goes on, its clock too."""
        self.respawns += 1
        self.reset_to_stand(reason, center=self.cfg.trigger != "auto")

    @property
    def round_elapsed(self) -> float:
        return self.stage.time - self._round_started if self.round == "running" and self.cfg.trigger != "auto" else 0.0

    def _rounds_tick(self) -> None:
        if self.cfg.trigger == "auto":
            return
        actor = self._zone_actor()
        if self.round == "running":
            if actor != NO_ACTOR:
                self._used_actors.add(actor)
            if self.cfg.round_s > 0 and self.round_elapsed >= self.cfg.round_s:
                self.stop("time")
            return
        if not self.zone_trigger or actor == NO_ACTOR or actor in self._used_actors:
            self._candidate = None
            return
        if self._candidate is None or self._candidate[0] != actor:
            self._candidate = (actor, self.stage.time)
        elif self.stage.time - self._candidate[1] >= self.cfg.start_confirm_s:
            self.start("zone")

    # ------------------------------------------------------------------ stream

    def _bridge_up(self) -> bool:
        return self.bridge is not None and self.bridge.state == "running" and self.bridge.hello is not None

    def _drain(self) -> None:
        b = self.bridge
        if b is None:
            return
        if b.generation != self._generation:  # a new bridge process: new joint names, new sequence numbers
            self._generation = b.generation
            self._pending.clear()  # their frames are gone: they stay as appended
            self._buf.clear()
            self._joint_map = None
            self._mirror_map = None
            self.newest = None
            # its zone tracker numbers actors from 1 again: the old ids say nothing about who is standing there now
            self._used_actors.clear()
            self._candidate = None
            if self.mode in ("entering", "live"):
                self._go_stand("the bridge restarted")
        for generation, frame, received in b.drain_frames():
            if generation != self._generation:
                continue
            self._buf[frame.seq] = (frame, received)
            self.newest = frame.seq if self.newest is None else max(self.newest, frame.seq)
        if self._joint_map is None and b.hello:
            self._joint_map = map_joints(self.robot, list(b.hello["joint_names"]), "the x2motion stream")
            try:
                self._mirror_map = mirror_map(self.robot, b.hello["joint_names"])
            except ValueError as e:
                self._mirror_map = None
                if self.mirror:
                    self.stage.log(f"left-right mirror unavailable, following unmirrored: {e}", "warning")
        if self.played is not None:  # forget what was played (and re-smoothed)
            keep = smoothing_radius(self.cfg.smoothing) + 5
            oldest = min(self.played, self._pending[0].seq) if self._pending else self.played
            for seq in [s for s in self._buf if s < oldest - keep]:
                del self._buf[seq]
        elif len(self._buf) > 200:
            for seq in sorted(self._buf)[:-100]:
                del self._buf[seq]

    @property
    def deferred(self) -> bool:
        """Preview mode with smoothing on: frames are appended provisional and re-smoothed in place later."""
        return self.cfg.latency_mode == "preview" and smoothing_radius(self.cfg.smoothing) > 0

    @property
    def smoothing_wait(self) -> int:
        """Frames of delay the smoothing adds: its kernel's future half (r + 1); in preview mode only what the
        lookahead does not cover (the frame the policy reads as its target is always fully smoothed: it is read
        K - 1 steps after it was appended, at the end of the step before)."""
        r = smoothing_radius(self.cfg.smoothing)
        if r == 0:
            return 0
        return max(0, r + 2 - self.K) if self.deferred else r + 1

    @property
    def reserve(self) -> int:
        """Frames kept buffered past the one played: the jitter buffer and the smoothing's wait."""
        return self.cfg.extra_buffer + self.smoothing_wait

    def set_latency_mode(self, mode: str) -> None:
        """Switch between the legacy and the preview handling of the smoothing's future (module docstring). To
        preview: the playout continues from the stream's present (blended); to legacy: it holds until the reserve
        has refilled (underruns)."""
        if mode not in LATENCY_MODES:
            raise ValueError(f"latency mode must be one of {', '.join(LATENCY_MODES)}")
        if mode == self.cfg.latency_mode:
            return
        self._finalize(force=True)
        self.cfg.latency_mode = mode
        if self._preview_lock is not None:
            self._preview_lock.reset()
        if mode == "preview":
            self.resync()
        self.stage.log(f"latency mode {mode}: {self.reserve} frames buffered past the lookahead", "info")

    def _finalize(self, force: bool = False) -> None:
        """Preview mode: re-smooth the appended frames whose kernel's future has arrived (``force``: all of them,
        with what has arrived) and rewrite those not tracked yet. The frame the next observation reads as the target
        (``a.frame + 1``: it is taken after this step) is re-smoothed with what has arrived even when its future has
        not (a stall, the stream's end): the policy would else read it as appended, smoothed with less than the
        buffer holds by now."""
        r = smoothing_radius(self.cfg.smoothing)
        t, a = self.track, self.agent

        def due(p: _Provisional) -> bool:
            return force or self.newest is None or p.seq + r + 1 <= self.newest or p.index <= a.frame + 1

        while self._pending and due(self._pending[0]):
            p = self._pending.popleft()
            if r == 0 or self._frame(p.seq) is None:  # smoothing off since, or its frames are gone
                continue
            pose = self._live_pose(self._smoothed(p.seq, p.frame), p.align)
            if self.footlock is not None:  # the final frames' lock: it sees each frame once, in order
                pose = self.footlock(pose, p.contact)
            if p.held:
                pose = pose.still()
            if p.blend is not None:
                pose = p.blend[0].blend(pose, p.blend[1])
            if max(t.first, a.frame) <= p.index <= t.last:
                t.replace(p.index, pose.root_pos, pose.root_quat, pose.joint_pos, pose.joint_vel, pose.root_lin_vel_w,
                          pose.root_ang_vel_w)
                self.rewrites += 1
                if p.index == t.last:
                    self._head = pose

    def _smoothed(self, seq: int, frame) -> Sample:
        """The stream at ``seq`` smoothed with the centred Gaussian (frames of another heading epoch are left out:
        the centre frame stands in for them); velocities are central differences of the smoothed path."""
        sigma = self.cfg.smoothing
        if sigma <= 0:
            return frame
        kernel = gaussian_kernel(sigma)
        r = smoothing_radius(sigma)
        span = range(seq - r - 1, seq + r + 2)
        frames = []
        for s_ in span:
            entry = self._frame(s_)
            f = entry[0] if entry is not None and entry[0].heading_epoch == frame.heading_epoch else frame
            frames.append(f)
        q = np.stack([f.joint_pos for f in frames])
        p = np.stack([f.root_pos_w for f in frames])
        quats = np.stack([f.root_quat_w / np.linalg.norm(f.root_quat_w) for f in frames])
        quats[np.sum(quats * quats[r + 1], axis=1) < 0] *= -1  # one hemisphere, around the centre

        def at(i):  # smoothed values centred on window index i (1 .. 2r + 1)
            w = slice(i - r, i + r + 1)
            quat = kernel @ quats[w]
            return kernel @ q[w], kernel @ p[w], quat / np.linalg.norm(quat)

        (q0, p0, r0), (q1, p1, r1), (q2, p2, r2) = at(r), at(r + 1), at(r + 2)
        dt2 = 2 * self.dt
        return Sample(q1, (q2 - q0) / dt2, p1, r1, (p2 - p0) / dt2, rotvec(quat_mul(r2, quat_conj(r0))) / dt2)

    def _frame(self, seq: int):
        """The frame of ``seq``, or the nearest earlier one buffered (a dropped frame holds its predecessor); mirrored
        left-right when ``mirror`` is on (every reader of the stream's poses goes through here: smoothing, entry and
        heading alignment, the foot lock's contact flags, the preview's re-smoothing)."""
        if seq in self._buf:
            entry = self._buf[seq]
        else:
            earlier = max((s for s in self._buf if s <= seq), default=None)
            entry = None if earlier is None else self._buf[earlier]
        if entry is None or not self.mirror or self._mirror_map is None:
            return entry
        return mirror_frame(entry[0], *self._mirror_map), entry[1]

    def set_mirror(self, on: bool) -> None:
        """Mirror the stream left-right (the play page's warm-up: the robot faces the person, the person's right hand
        is the robot's left) or not. A change while following goes back to the stand first and re-enters the stream:
        the heading alignment, the foot locks and the smoothing window belong to one side."""
        on = bool(on)
        if on == self.mirror:
            return
        if self.mode in ("entering", "live"):
            self._go_stand(f"left-right mirror {'on' if on else 'off'}")
        self.mirror = on
        if on and self._joint_map is not None and self._mirror_map is None:
            self.stage.log("left-right mirror unavailable for this stream's joints: following unmirrored", "warning")
        else:
            self.stage.log(f"left-right mirror {'on' if on else 'off'}", "info")

    def _live_pose(self, frame, align=None) -> Pose:
        idx, fill = self._joint_map
        q, qd = robot_joints(self.robot, idx, fill, frame.joint_pos, frame.joint_vel)
        yaw, person_xy, robot_xy = align or self._align
        c, s = math.cos(yaw), math.sin(yaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        pos = R @ (frame.root_pos_w - np.array([person_xy[0], person_xy[1], 0.0])) + np.array([robot_xy[0], robot_xy[1], 0.0])
        quat = quat_mul(quat_from_yaw(yaw), frame.root_quat_w / np.linalg.norm(frame.root_quat_w))
        return Pose(pos, quat, q, qd, R @ frame.root_lin_vel_w, R @ frame.root_ang_vel_w)

    def _realign(self, frame) -> None:
        self._finalize(force=True)  # the frames of the previous heading, with their foot lock
        self._align = (0.0, np.zeros(2), np.zeros(2))  # the stream's frame is the world (the camera's): never the robot's
        self._epoch = frame.heading_epoch
        for lock in (self.footlock, self._preview_lock):
            if lock is not None:
                lock.reset()

    def _enter(self, reason: str) -> None:
        self.played = max(self.newest - self.reserve, min(self._buf))
        frame = self._frame(self.played)[0]
        self._realign(frame)
        self._blend_from_head(self.cfg.entry_blend_s)
        self.mode, self._entered_steps, self._lost_since = "entering", 0, None
        self.stage.log(f"{reason}: following the stream", "info")

    def _ready(self) -> bool:
        if not (self._bridge_up() and self._joint_map is not None and self._buf and self.newest is not None):
            return False
        latest = self._buf[self.newest][0]
        return latest.valid and len(self._buf) > self.reserve

    def _next_live(self):
        """Advance the playout by one control step; the frame to play (None: nothing buffered)."""
        lag, reserve = self.newest - self.played, self.reserve
        if lag > JUMP_FRAMES + reserve:
            self.jumps += 1
            self.stage.log(f"{lag} frames behind the stream: jumping to it", "warning")
            self._finalize(force=True)
            self.played = self.newest - reserve
            self._blend_from_head(self.cfg.entry_blend_s)
            self._behind_since = None
        elif lag > reserve:
            behind = lag > reserve + CATCH_UP_FRAMES
            if behind and self._behind_since is None:
                self._behind_since = self.stage.time
            elif not behind:
                self._behind_since = None
            catch_up = behind and self.stage.time - self._behind_since > 2.0
            self.played += 2 if catch_up else 1
        else:
            self.underruns += 1
            entry = self._frame(self.played)
            return None if entry is None else (entry[0], entry[1], True)
        entry = self._frame(self.played)
        return None if entry is None else (entry[0], entry[1], False)

    # ------------------------------------------------------------------ per step

    @property
    def frozen(self) -> bool:
        return self.mode == "fallen"

    def tick(self) -> None:
        """Before a step: bridge health, falls' pauses, pauses of the stage."""
        self._drain()
        wall = self.now()
        if self._last_wall is not None and wall - self._last_wall > PAUSE_RESYNC_S and self.mode in ("entering", "live"):
            self.resync()
        self._last_wall = wall
        if self.mode == "fallen":
            if self.stage.time >= self._fallen_until:
                self.respawn("fell")
            return
        self._rounds_tick()
        if self.mode in ("entering", "live") and not self._bridge_up():
            self._go_stand(f"the bridge is {self.bridge.state if self.bridge else 'gone'}")
        if self.mode == "waiting" and self._bridge_up():
            self.mode = "stand"
        elif self.mode == "stand" and not self._bridge_up():
            self.mode = "waiting"

    def _update_trim(self) -> None:
        """On the stand (settled for TRIM_SETTLE_S, no blend): integrate the robot's torso tilt into the trim."""
        standing = self.mode in ("stand", "waiting") and self._blend is None and self.cfg.stand_trim
        self._stand_steps = self._stand_steps + 1 if standing else 0
        if self._stand_steps * self.dt < TRIM_SETTLE_S:
            return
        z = self.agent.data.xmat[self._trim_body].reshape(3, 3)[:, 2]
        err = np.cross(z, np.array([0.0, 0.0, 1.0]))  # the turn that brings the torso upright (small angles)
        err[2] = 0.0
        trim = self.trim + (1 - math.exp(-self.dt / TRIM_TAU_S)) * err
        n = float(np.linalg.norm(trim))
        limit = math.radians(TRIM_MAX_DEG)
        self.trim = trim if n <= limit else trim * limit / n

    def _trimmed(self, pose: Pose) -> Pose:
        if not np.any(self.trim):
            return pose
        return Pose(pose.root_pos, quat_mul(quat_from_rotvec(self.trim), pose.root_quat), pose.joint_pos, pose.joint_vel,
                    pose.root_lin_vel_w, pose.root_ang_vel_w)

    def produce(self) -> None:
        """Append frames until the track holds the policy's lookahead past the frame the agent tracks next."""
        a = self.agent
        self._feed_robot()
        self._update_trim()
        self._finalize()
        while self.track.last < a.frame + self.K:
            if self.mode == "stand" and self._blend is None and self.round == "running" and self._ready():
                self._enter("person detected")
            if self.mode in ("entering", "live") and self.newest is not None and self.played is not None:
                got = self._next_live()
                if got is None:
                    self._append(self._head.still())
                    continue
                frame, received, held = got
                if frame.heading_epoch != self._epoch:
                    self._realign(frame)
                    self._blend_from_head(self.cfg.entry_blend_s)
                    self.stage.log("heading re-zeroed", "info")
                deferred = self.deferred
                contact = getattr(frame, "contact", None) if self.cfg.foot_contact else None
                lock = self._preview_lock if deferred else self.footlock
                pose = self._live_pose(self._smoothed(self.played, frame))
                if lock is not None:
                    pose = lock(pose, contact)
                index, blend = self._append(pose.still() if held else pose)
                if deferred:
                    self._pending.append(_Provisional(index, self.played, frame, held, self._align, contact, blend))
                self._note(frame, received)
                if self._lost_too_long(frame):
                    self._go_stand("person lost or out of the zone")
                    continue
                if self.mode == "entering":
                    self._entered_steps += 1
                    if self._entered_steps >= round(self.cfg.entry_blend_s / self.dt):
                        self.mode = "live"
            else:
                self._append(self._trimmed(self._stand_at))
        self._finalize()

    def _lost_too_long(self, frame) -> bool:
        if frame.valid or self.cfg.lost_stand_s <= 0:
            self._lost_since = None
            return False
        if self._lost_since is None:
            self._lost_since = self.stage.time
        if self.stage.time - self._lost_since < self.cfg.lost_stand_s:
            return False
        self._lost_since = None
        return True

    def _note(self, frame, received: float) -> None:
        if frame.valid != self.valid:
            self.valid = frame.valid
            if self.mode == "live" or not frame.valid:
                self.stage.log("person lost or out of the zone: holding the last pose" if not frame.valid else "person found again",
                               "warning" if not frame.valid else "info")
        self.lost = not frame.valid
        lag, delay = self.lag, self.delay_ms
        stats = self.bridge.stats if self.bridge else {}
        # Use the arrival time: the frame has already waited in the playout buffer by now.
        transport = max(0.0, (time.time_ns() - frame.stamp_ns) / 1e6 - (time.monotonic() - received) * 1000)
        latency = delay + float(frame.sample_age_ms or 0.0) + float(stats.get("capture_to_pose_ms") or 0.0) + transport
        self.frame_info = {"seq": frame.seq, "epoch": frame.heading_epoch, "sample_age_ms": frame.sample_age_ms,
                           "transport_ms": transport}
        h = self.history
        h["time"].append(self.stage.time)
        h["delay_ms"].append(delay)
        h["lag_frames"].append(lag)
        h["latency_ms"].append(latency)

    def _follow_ghost(self) -> None:
        """The ghost is drawn where the reference is, in the camera's frame: never moved after the robot."""
        self.agent.ghost_shift = None

    def after_step(self) -> bool:
        """After a step: the absolute fall check (pelvis height / tilt). True when the robot fell."""
        if self.mode == "fallen":
            return False
        self._follow_ghost()
        d, r = self.agent.data, self.robot
        height = float(r.root_pos(d)[2])
        tilt = math.degrees(math.acos(float(np.clip(-projected_gravity(r.root_quat(d))[2], -1.0, 1.0))))
        if height >= self.cfg.fall_height and tilt <= self.cfg.fall_tilt_deg:
            return False
        self.falls += 1
        self.stage.log(f"the robot fell (pelvis {height:.2f} m, tilt {tilt:.0f}°): resetting in "
                       f"{self.cfg.fall_pause_s:g} s", "warning")
        self.mode = "fallen"
        self._fallen_until = self.stage.time + self.cfg.fall_pause_s
        return True

    def resync(self) -> None:
        """After a pause: continue from the stream's present (blended)."""
        if self.mode in ("entering", "live") and self.newest is not None and self._buf:
            self.played = max(self.newest - self.reserve, min(self._buf))
            self._blend_from_head(self.cfg.entry_blend_s)

    # ------------------------------------------------------------------ state

    @property
    def lag(self) -> int:
        return (self.newest - self.played) if self.newest is not None and self.played is not None else 0

    @property
    def delay_ms(self) -> float:
        return (self.K + max(self.lag, 0)) * self.dt * 1000

    def snapshot(self) -> dict:
        stats = self.bridge.stats if self.bridge else {}
        info = self.frame_info if self.mode in ("entering", "live") else {}
        capture = stats.get("capture_to_pose_ms")
        total = None
        if info:
            total = self.delay_ms + float(info.get("sample_age_ms") or 0) + float(capture or 0) + float(info.get("transport_ms") or 0)
        return {"mode": self.mode, "lost": self.lost and self.mode in ("entering", "live"), "valid": self.valid,
                "stand_trim_deg": [round(math.degrees(float(v)), 2) for v in self.trim[:2]],
                "falls": self.falls, "underruns": self.underruns, "jumps": self.jumps, "resets": self.resets,
                "lookahead": self.K, "lookahead_max": self.K_policy, "extra_buffer": self.cfg.extra_buffer, "smoothing": self.cfg.smoothing,
                "smoothing_frames": self.smoothing_wait,
                "latency_mode": self.cfg.latency_mode, "rewrites": self.rewrites, "reserve": self.reserve,
                "lag_frames": self.lag,
                "buffer_ms": self.delay_ms, "capture_to_pose_ms": capture,
                "sample_age_ms": info.get("sample_age_ms"), "transport_ms": info.get("transport_ms"), "total_ms": total,
                "camera_fps": stats.get("camera_fps"), "accepted_ratio": stats.get("accepted_ratio"),
                "ik_ms": stats.get("ik_ms"), "frame_hz": stats.get("frame_hz"), "seq": info.get("seq"),
                "control_dt": self.dt, "still": stats.get("still"), "level": stats.get("level"), "floor": stats.get("floor"),
                "balance": self._balance_snapshot(), "round": self.round_snapshot()}

    def _balance_snapshot(self):
        """M4's balance: the phase (double | gate | single | none), which feet are locked, the pelvis shift (cm, along /
        across the heading) and the lean about the support (deg, + pitch: forward, + roll: to the right) placing the
        COM; None: off."""
        f = self.footlock
        if f is None:
            return None
        return {"on": bool(f.cfg.balance), "phase": f.phase, "locked": list(f.locked),
                "fwd_cm": round(f.fwd_cm, 1), "side_cm": round(f.side_cm, 1),
                "pitch_deg": round(f.pitch_deg, 1), "roll_deg": round(f.roll_deg, 1),
                "square": bool(f.cfg.square), "stagger_cm": f.stagger_cm,
                "stepping": bool(getattr(f, "stepping", False)), "gap_cm": getattr(f, "gap_cm", None)}

    def round_snapshot(self) -> dict:
        timed = self.cfg.trigger != "auto" and self.cfg.round_s > 0
        elapsed = self.round_elapsed
        candidate = None
        if self._candidate is not None:
            candidate = min(1.0, (self.stage.time - self._candidate[1]) / max(self.cfg.start_confirm_s, 1e-9))
        return {"state": self.round, "trigger": self.cfg.trigger, "zone_trigger": self.zone_trigger,
                "source": self.round_source, "count": self.rounds, "elapsed": elapsed,
                "remaining": max(0.0, self.cfg.round_s - elapsed) if timed and self.round == "running" else None,
                "round_s": self.cfg.round_s if timed else None, "last_stop": self.last_stop,
                "respawns": self.respawns, "starting": candidate}
