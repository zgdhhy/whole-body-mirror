"""A puppet: a robot posed from a reference clip frame by frame. No policy, no dynamics (a stage actor)."""

from __future__ import annotations

import uuid
import weakref

import mujoco
import numpy as np

from policy_arena.core.diagnostics import ClipCheck, check_clip
from policy_arena.core.motion import Clip
from policy_arena.core.reference import RefTrack
from policy_arena.core.robot import Robot
from policy_arena.core.stage import PALETTE

# Checks of a mapped clip, shared by puppets that share its RefTrack (the stage shares RefTracks per robot and rate).
_CHECKS: weakref.WeakKeyDictionary[RefTrack, ClipCheck] = weakref.WeakKeyDictionary()


def clip_check(ref: RefTrack) -> ClipCheck:
    check = _CHECKS.get(ref)
    if check is None:
        check = _CHECKS[ref] = check_clip(ref.robot, ref)
    return check


class Puppet:
    kind = "replay"
    ghost = False  # the robot itself shows the reference pose

    def __init__(self, robot: Robot, name: str | None = None, fps: float | None = None):
        """``fps``: playback rate the clips are resampled to; None plays each clip at its own rate."""
        self.robot = robot
        self.id = uuid.uuid4().hex[:12]
        self.name = name or robot.name
        self.data = robot.new_data()
        self.color = PALETTE[0]
        self.visible = True
        self.error: str | None = None
        self.fps = float(fps) if fps else None
        self.control_dt = 1.0 / (self.fps or 50.0)
        self.ref: RefTrack | None = None
        self.check: ClipCheck | None = None
        self.frame = 0
        self.episode = 0
        self.done = True
        self.stand()

    # ------------------------------------------------------------------ stage actor interface

    @property
    def time(self) -> float:
        return self.frame * self.control_dt

    @property
    def ref_index(self) -> int:
        return self.frame

    def clip_rate(self, clip: Clip) -> float:
        return self.fps or clip.fps

    def set_clip(self, clip: Clip, ref: RefTrack | Exception | None = None) -> None:
        try:
            if isinstance(ref, Exception):
                raise ref
            self.ref = ref if ref is not None else RefTrack(clip, self.robot, self.clip_rate(clip))
        except ValueError as e:
            self.invalidate_clip(str(e))
            return
        self.control_dt = 1.0 / self.ref.fps
        self.check = clip_check(self.ref)
        self.error = None
        self.reset()

    def invalidate_clip(self, message: str) -> None:
        self.ref, self.check = None, None
        self.error, self.done = message, True
        self.frame = 0
        self.stand()

    def reset(self, start_frame: int = 0) -> None:
        if self.ref is None:
            return
        self.episode += 1
        self.done = False
        self.seek(start_frame)

    def step(self) -> None:
        """Show the next frame; at the last frame the clip ends (the last frame stays on screen for one period)."""
        if self.done or self.ref is None:
            return
        if self.frame >= self.ref.last:
            self.done = True
            return
        self.seek(self.frame + 1)

    # ------------------------------------------------------------------ posing

    def seek(self, frame: int) -> None:
        """Pose the robot in a frame of the clip (joint values as recorded, not clipped to the joint ranges)."""
        if self.ref is None:
            return
        f = int(np.clip(frame, 0, self.ref.last))
        self.frame = f
        self.data.qpos[:] = self.ref.qpos[f]
        self.data.qvel[:] = self.ref.qvel[f]
        mujoco.mj_forward(self.robot.model, self.data)

    def stand(self) -> None:
        """The robot's default pose at its MJCF position (shown until a clip is loaded)."""
        r, d = self.robot, self.data
        mujoco.mj_resetData(r.model, d)
        d.qpos[r.qadr] = r.default_joint_pos
        mujoco.mj_forward(r.model, d)

    # ------------------------------------------------------------------ checks

    def frame_check(self) -> dict | None:
        """Checks of the frame on screen (see core/diagnostics.py), or None without a clip."""
        return self.check.frame(self.frame) if self.check is not None else None

    def joint_unit(self, name: str | None) -> tuple[str, float]:
        """(unit, factor from SI) to show a joint value: degrees for hinges, cm for slides."""
        if name is None:
            return "", 1.0
        j = self.robot.joint_ids[self.robot.joint_names.index(name)]
        return ("deg", 180.0 / np.pi) if self.robot.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE else ("cm", 100.0)
