"""Live pipeline: source -> perception -> heading zero -> GMR (live mode) -> 50 Hz frames.

Root xy is 0 (contract default) or, with ``root_translation``, the person's filtered horizontal
displacement since the session start (root.RootTracker); the IK itself always runs centred.

Output clock: every 20 ms the newest IK result is emitted (no artificial delay); velocities
are finite differences of the last two IK results of the same heading (zero after a re-zero until
there are two). Out of the play zone (M6) or lost, the last valid pose is held (velocities zero).
Recording keeps the raw IK samples with their camera stamps and resamples them to the 50 fps clip
contract when the session ends, one clip per stretch without a gap longer than RECORD_GAP_S.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from x2u.core.robot import X2Robot
from x2u.retarget.task import RetargetSpec, X2Retargeter

from .camera_calib import CameraCalib, Framing
from .contact import ImageFootContact
from .floor import FloorHeight
from .frame import ReferenceFrame
from .geometry import Heading
from .level import GravityLevel, StillDetector
from .root import RootTracker
from .smoothing import KeypointSmoother
from .zone import ZoneGuard

OUTPUT_HZ = 50.0
RECORD_GAP_S = 0.5  # recording: a longer gap between accepted samples ends a clip (no interpolation across it)
LEVEL_RESIDUAL_DEG = 8.0  # M1 with a camera calibration: the most PEAR's own lean is corrected
ADAPTER_FOR = {"mediapipe": "mediapipe", "pear": "smplx"}


def _choice(name: str, value: str, options: tuple[str, ...]) -> str:
    if value not in options:
        raise ValueError(f"{name} {value!r}: {' | '.join(options)}")
    return value


@dataclass
class Sample:
    stamp_s: float
    qpos: np.ndarray
    contact: np.ndarray | None = None  # M2: (left, right) planted in the image
    inside: bool = True  # M6: the person in the play zone
    epoch: int = 0  # heading epoch: rezero_heading calls before its image was processed


@dataclass
class LiveState:
    latest: Sample | None = None  # the newest accepted sample (in or out of the zone)
    previous: Sample | None = None  # the one before it in the same heading epoch
    held: Sample | None = None  # the newest sample with the person in the zone: the published pose
    held_previous: Sample | None = None  # the one before it in the same heading epoch (velocities)
    valid: bool = False
    samples: list[Sample] = field(default_factory=list)  # for recording
    perception_frames: int = 0
    accepted_frames: int = 0
    ik_ms: list[float] = field(default_factory=list)
    latency_ms: list[float] = field(default_factory=list)


class LivePipeline:
    def __init__(self, robot: X2Robot, perception, *, record: bool = False,
                 lost_after_s: float = 0.5, heading: str = "start", smoothing: str = "auto",
                 root_translation: bool = False, level: str = "off", contact: str = "off", zone: str = "off",
                 level_still: bool = True, floor: str = "ankle", level_track_s: float = 0.0,
                 level_max_deg: float | None = None):
        self.robot = robot
        self.perception = perception
        self.spec = RetargetSpec.load(ADAPTER_FOR[perception.name])
        self.retargeter = X2Retargeter(robot, self.spec, None)
        self.heading = Heading(heading)
        # MediaPipe filters its own landmarks; PEAR has no temporal filter (auto = PEAR only). light: the arms with a
        # higher cutoff at rest (2.5 Hz instead of 1): small quick gestures pass (1.2 Hz: ~90 % instead of ~67 %).
        smoothing = _choice("smoothing", smoothing, ("auto", "on", "light", "off"))
        on = smoothing in ("on", "light") or (smoothing == "auto" and perception.name == "pear")
        self.smoother = (KeypointSmoother(arm_min_cutoff=2.5) if smoothing == "light" else KeypointSmoother()) if on else None
        self.record = record
        self.lost_after_s = lost_after_s
        self.state = LiveState()
        self.lock = threading.Lock()
        self._seq = 0
        self.epoch = 0  # heading epoch (Sample.epoch, ReferenceFrame.heading_epoch)
        root_kp = self.spec.task["root_keypoint"]
        self._pelvis_offset = Rotation.from_quat(
            self.spec.adapter["keypoints"][root_kp]["rot_offset"], scalar_first=True)
        self._root_kp = root_kp
        self._last_stamp: float | None = None
        self.last_human: dict | None = None
        # M1: gravity levelling calibrated on the standing person at the session start (level.py). With a camera
        # calibration (camera_calib) gravity is known and the levelling only takes out PEAR's own lean, bounded by
        # LEVEL_RESIDUAL_DEG; without one it also takes out the camera's pitch (up to 30 deg). auto: com without a
        # calibration, off with one (calibrated, PEAR's person is upright already, and the levelling calibrates on
        # whatever the person does first: F2 handoff, section 7).
        _choice("level", level, ("off", "com", "auto"))
        calibrated = isinstance(getattr(perception, "camera", None), CameraCalib)
        if level == "auto":
            level = "off" if calibrated else "com"
        if level_max_deg is None:
            level_max_deg = LEVEL_RESIDUAL_DEG if calibrated else 30.0
        # level_track_s > 0: after the calibration keep levelling on still frames with that time constant (0: hold).
        self.level = (GravityLevel(robot, track_tau_s=level_track_s or None, max_deg=level_max_deg)
                      if level == "com" else None)
        # M1: calibrate only while the person stands still (level.StillDetector); False: any frame with both feet down.
        self.level_still = level_still
        self.still = StillDetector()
        # M2 (contact) and M6 (zone) need PEAR's camera-frame joints.
        _choice("contact", contact, ("off", "image"))
        _choice("zone", zone, ("off", "feet"))
        if (contact, zone) != ("off", "off") and not hasattr(perception, "last_obs"):
            raise ValueError(f"perception {perception.name!r} reports no camera-frame joints")
        # M2: foot contact from the image (contact.py).
        self.contact = None
        if contact == "image":
            self.contact = ImageFootContact(getattr(perception, "camera", None) or perception.hfov_deg)
        # M1: the floor line of the feet in the image (floor.py) lets the pelvis rise when both feet leave it (jumps),
        # instead of the lowest ankle on the floor every frame; needs M2's image feet.
        _choice("floor", floor, ("ankle", "calib"))
        self.floor = None
        if floor == "calib":
            if self.contact is None:
                raise ValueError("floor 'calib' needs contact 'image' (the feet in the image)")
            limbs = self.retargeter.limbs
            self.floor = FloorHeight(limbs.root_scale if limbs else 1.0)
            self.retargeter.live_pelvis_height = self.floor.pelvis_height
        # M6: frames invalid while the person is out of the play zone (zone.py).
        self.zone = ZoneGuard() if zone == "feet" else None
        self.root: RootTracker | None = None
        if root_translation:
            if not hasattr(perception, "root_cam"):
                raise ValueError(f"perception {perception.name!r} reports no root position")
            limbs = self.retargeter.limbs
            self.root = RootTracker(perception.to_world, limbs.root_scale if limbs else 1.0)

    def rezero_heading(self) -> None:
        """Restart the session reference: heading and, when followed, the translation origin. The poses before it
        are not differentiated against: velocities are zero until two samples of the new heading exist."""
        with self.lock:
            self.epoch += 1
            self.state.previous = self.state.held_previous = None
        self.heading.rezero()
        if self.level is not None:
            self.level.reset()
        if self.floor is not None:
            self.floor.reset()
        self.still.reset()
        if self.contact is not None:
            self.contact.reset()
        if self.zone is not None:
            self.zone.reset()
        if self.root is not None:
            self.root.reset()

    def process(self, image_bgr, stamp_s: float, wall_start: float | None = None,
                framing: Framing | None = None) -> bool:
        """Run perception + IK on one camera image. Returns True if a pose was accepted. ``framing``: the source's
        word on the image vs the camera's full frame (VideoFrame.framing), for a calibration's K."""
        camera = getattr(self.perception, "camera", None)
        if framing is not None and isinstance(camera, CameraCalib):
            camera.framing = framing
        dt = 1.0 / 30 if self._last_stamp is None else max(stamp_s - self._last_stamp, 1e-3)
        self._last_stamp = stamp_s
        frame = self.perception(image_bgr, stamp_s, dt)
        root_cam = getattr(self.perception, "root_cam", None)
        self.state.perception_frames += 1
        if frame is None:
            return False
        contact = None
        if self.contact is not None and self.perception.last_obs is not None:
            obs = self.perception.last_obs
            h, w = image_bgr.shape[:2]
            contact = self.contact.update(obs["joints_cam"], root_cam, obs["bbox"], (w, h), dt)
        inside = True
        if self.zone is not None and self.perception.last_obs is not None:
            inside = self.zone.update(self.perception.last_obs["joints_cam"], root_cam, contact, dt)
        still = self.still.update(frame, self._root_kp, contact, dt)
        if self.level is not None:
            frame = self.level.apply(frame)
        if self.floor is not None:
            self.floor.observe(None if contact is None else self.contact.pos, contact, dt)
        if self.smoother is not None:
            frame = self.smoother(frame, dt)
        pelvis = Rotation.from_quat(frame[self._root_kp][1], scalar_first=True) * self._pelvis_offset
        frame = self.heading.apply(frame, pelvis)
        self.last_human = frame  # the IK's input (evaluation records it)
        t0 = time.perf_counter()
        try:
            qpos = self.retargeter.step(frame, dt, live=True)
        except ValueError:  # degenerate limb geometry
            return False
        ik_ms = (time.perf_counter() - t0) * 1000
        qpos = qpos.copy()
        if self.level is not None:
            self.level.update(qpos, self.heading.offset, still or not self.level_still, dt)
        # The IK runs centred and leaves a few cm of drift: overwrite xy either way.
        qpos[:2] = 0.0 if self.root is None else self.root.update(root_cam, stamp_s, self.heading.offset)
        with self.lock:
            st = self.state
            sample = Sample(stamp_s, qpos, contact, inside, self.epoch)
            st.previous = st.latest if st.latest is not None and st.latest.epoch == sample.epoch else None
            st.latest = sample
            if inside:
                st.held_previous = st.held if st.held is not None and st.held.epoch == sample.epoch else None
                st.held = sample
            self.state.accepted_frames += 1
            self.state.ik_ms.append(ik_ms)
            if wall_start is not None:
                self.state.latency_ms.append((time.monotonic() - wall_start) * 1000)
            if self.record:
                self.state.samples.append(sample)
        return True

    def status(self) -> dict:
        """The calibrations' state for the page (M1 levelling, floor height) and whether the person stands still."""
        return {"still": bool(self.still.still),
                "level": None if self.level is None else self.level.status(),
                "floor": None if self.floor is None else self.floor.status()}

    def reference_frame(self, now_s: float, stamp_ns: int) -> ReferenceFrame | None:
        """The frame of a tick at ``now_s``: the newest pose; out of the zone or lost the last valid one is held
        (valid false, velocities zero). None before the first pose in the zone."""
        with self.lock:
            latest, held, previous = self.state.latest, self.state.held, self.state.held_previous
        if held is None:
            return None
        valid = latest.inside and (now_s - latest.stamp_s) <= self.lost_after_s
        q = held.qpos
        jv, lin, ang = np.zeros(len(q) - 7), np.zeros(3), np.zeros(3)
        if valid and previous is not None and held.stamp_s > previous.stamp_s:
            dt = held.stamp_s - previous.stamp_s
            jv = (q[7:] - previous.qpos[7:]) / dt
            lin = (q[:3] - previous.qpos[:3]) / dt
            r0 = Rotation.from_quat(previous.qpos[3:7], scalar_first=True)
            r1 = Rotation.from_quat(q[3:7], scalar_first=True)
            ang = (r1 * r0.inv()).as_rotvec() / dt
        quat = q[3:7] * (1 if q[3] >= 0 else -1)
        self._seq += 1
        return ReferenceFrame(stamp_ns, self._seq, valid, self.robot.joint_names, q[7:].copy(),
                              jv, q[:3].copy(), quat, lin, ang, held.contact, held.epoch)

    def recorded_clips(self) -> list:
        """Recorded IK samples (camera stamps) resampled onto the 50 fps clip contract: [(clip, report)], one per
        stretch without a gap longer than RECORD_GAP_S (a lost person is not interpolated across) and of at least
        two samples."""
        samples = self.state.samples
        if len(samples) < 2:
            return []
        t = np.array([s.stamp_s for s in samples])
        keep = np.concatenate([[True], np.diff(t) > 1e-6])
        t, q = t[keep], np.stack([s.qpos for s in samples])[keep]
        cuts = np.flatnonzero(np.diff(t) > RECORD_GAP_S) + 1
        return [self._resample(ts, qs) for ts, qs in zip(np.split(t, cuts), np.split(q, cuts)) if len(ts) >= 2]

    def _resample(self, t: np.ndarray, q: np.ndarray):
        from scipy.spatial.transform import Slerp

        from x2u.core.postprocess import finalize_clip
        from x2u.core.rotations import wxyz_from_rotation

        t = t - t[0]
        n = int(np.floor(t[-1] * OUTPUT_HZ + 1e-6)) + 1
        tt = np.minimum(np.arange(n) / OUTPUT_HZ, t[-1])
        pos = np.stack([np.interp(tt, t, q[:, k]) for k in range(3)], -1)
        dof = np.stack([np.interp(tt, t, q[:, k]) for k in range(7, q.shape[1])], -1)
        rot = Slerp(t, Rotation.from_quat(q[:, 3:7], scalar_first=True))(tt)
        return finalize_clip(self.robot, pos, wxyz_from_rotation(rot), dof, fps=OUTPUT_HZ,
                             joint_ranges=self.retargeter.joint_ranges)
