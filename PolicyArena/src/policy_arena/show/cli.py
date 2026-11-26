"""Live show: a camera (or a video) -> x2ultra's real-time retargeting -> a tracking policy controlling the
simulated AgiBot X2 Ultra, in the browser, with the retargeted reference as a ghost and the camera image beside it.

x2ultra runs as a child process in its own environment (default: x2ultra/.venv-live next to this checkout, or
$X2U_PYTHON, or --x2u-python). The robot follows the stream with the policy's lookahead as delay (10 frames, 200 ms
for MorphMimic) so that every future frame the policy previews is a real one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

ASSETS = Path(__file__).resolve().parents[3] / "assets"
# Whole-body imitation plan (docs/全身模仿方案计划.md, M5): SuperMimic 13k with the knee bend below steps the least
# while the person stands.
DEFAULT_POLICY = ASSETS / "agibot-x2-ultra" / "policies" / "x2_gencoord_13k"


@dataclass
class Show:
    """Live demo: camera / video -> x2ultra real-time retargeting -> tracking policy on the simulated X2 (browser)."""

    policy: str = str(DEFAULT_POLICY)
    """the tracking policy (default: SuperMimic x2_gencoord_13k; MorphMimic: assets/agibot-x2-ultra-mm/policies/x2_all_A)"""
    source: str = "ros"
    """ros[:TOPIC] (the camera's ROS2 topic, default /x2u/camera/image_raw/compressed; the camera node x2u-camera is
    started on this machine when nobody publishes it) | webcam:N or webcam:/dev/... (the camera opened directly) |
    video:PATH (played at its own rate, looped) | replay:NPZ (an x2ultra clip)"""
    camera_capture: str = "1280x1024"
    """the camera mode for webcam: sources (MJPG WxH, the sensor's full view, scaled to 640 wide as the evaluation
    videos); default: the driver's mode (640x480, a crop of the middle)"""
    perception: Literal["mediapipe", "pear"] = "pear"
    """x2ultra's pose estimation: MediaPipe (CPU) or PEAR (GPU, about 3 GB of weights)"""
    root_translation: bool = False
    """follow the person's horizontal movement (monocular depth is noisy; default: the robot stays in place)"""
    extra_buffer: int = 0
    """jitter buffer frames on top of the policy's lookahead (0-25, 20 ms each)"""
    lookahead: int = 11
    """frames the stream is delayed for the policy's preview of the future (20 ms each; 0: the policy's whole window,
    46 for SuperMimic, 10 for MorphMimic). Fewer: lower latency, the later preview frames repeat the newest one.
    11 with smoothing 1: fewer steps than the handoff's 11 / 2 at 60 ms less latency; 20: fewer steps still, 180 ms
    more latency (plan doc, M5)"""
    smoothing: Literal[0, 1, 2, 3] = 1
    """smoothing of the retargeted stream: Gaussian sigma in frames (0 off; costs 3 * sigma + 1 frames of delay)"""
    latency_mode: Literal["legacy", "preview"] = "legacy"
    """how the smoothing gets the future frames its centred kernel needs. legacy: a frame waits for them before the
    policy sees it (3 * sigma + 1 frames more delay); preview: it enters the policy's preview at once, smoothed with
    what has arrived, and is re-smoothed in place before the robot tracks it (no extra delay; the newest preview
    frames are noisier). Also a switch on the page, to compare the two"""
    level: Literal["off", "com", "auto"] = "auto"
    """M1: level the person by gravity at the start (com: turn them until the robot's COM is over its feet as in its
    stand; calibrated while the person stands still for ~2 s after appearing, again after each re-zero). auto: com
    without a camera calibration, off with one (--camera-calib: the calibration levels the person already)"""
    level_track_s: float = 0.0
    """M1: after the start calibration keep levelling while the person stands still, with this time constant (s of
    still time; 0: hold the start calibration). The monocular lean changes with the pose and the place in the image"""
    level_max_deg: float | None = None
    """M1: bound of the levelling correction (degrees; default: 8 with a camera calibration, 30 without); with
    --camera-pitch-deg / --camera-roll-deg measured, ~8 keeps a person who starts standing crooked from being levelled
    by much"""
    contact: Literal["off", "image"] = "image"
    """M2: each foot's planted / moving state from its image motion (PEAR only), used by the foot lock"""
    zone: Literal["off", "feet"] = "off"
    """M6: follow only while the person's feet are in a 1 m square centred where they stood at the start (PEAR only);
    out of it, or out of view, for lost_stand_s: the robot goes back to its stand, and re-enters when they return"""
    trigger: Literal["auto", "button", "zone"] = "zone"
    """what starts a round of the show: zone (the page's start button, or a new person standing in the calibrated
    standing zone ~3.5 s; without a zone file: the button only) | button | auto (no rounds: follow whoever is seen,
    no time limit, a fall resets where the robot fell). A round ends after round_s or with the stop button"""
    round_s: float = 500.0
    """a round's length in seconds (0: until the stop button)"""
    zone_file: str = "default"
    """the standing zone (actor_zone.yaml, drawn with x2u-calib; default: x2ultra/config/actor_zone/actor_zone.yaml;
    PEAR only)"""
    zone_tuning: str = "default"
    """the standing zone's tuning (actor_tuning.yaml, times in seconds; default: x2ultra's; '': 1113's defaults)"""
    lost_stand_s: float = 1.0
    """M6: seconds the person may be lost (out of view or of the zone) before the robot goes back to its stand
    (0: hold the last pose until they return)"""
    foot_lock: bool = True
    """M4: lock the reference's planted feet in place (flat, on the floor), re-solve the legs and place the COM over
    them (footlock.py). The balance, the lift gate, the swing gain, the landing back home, the minimum knee bend, the
    lock settling and the front-to-back squaring below all work on the locked feet and only act with it on. Off: the
    robot follows the retargeting as is (it walks: a monocular stance has the pelvis ~18 cm ahead of the feet)"""
    foot_balance: bool = True
    """M4: with the foot lock, move the COM over the feet: in double support to where the robot's stand has it (takes
    out the legs' depth error), on one foot over that foot; by shifting the pelvis as far as the legs reach, the rest by
    leaning the body about the support"""
    foot_gate: bool = True
    """M4: with foot balance, a foot the reference lifts is held down until the COM is over the other foot (the
    perceived weight shift before a kick is partial; without it the robot keeps the foot down or steps). Delays a lift
    by up to 0.4 s"""
    foot_swing_gain: float = 1.3
    """M4: on one foot, the free hip's flexion beyond where it was released is scaled by this (the policy reaches ~75 percent
    of an asked kick; 1: off)"""
    foot_retract_h: float = 0.12
    """M4: on one foot, below this height (m) the free foot is drawn back toward where it stood, so it lands there
    (0: off)"""
    foot_home_radius: float = 0.20
    """M4: a foot landing this near (m) where it last stood locks there again (0: off)"""
    foot_balance_single: bool = False
    """compatibility: ignored (single support is part of the balance and the lift gate)"""
    foot_square: bool = True
    """M4: with the foot lock, a foot that lands while the other stands is aligned with it front-to-back when they are
    less than 12 cm apart that way (monocular depth puts side-by-side feet one ahead of the other), over ~1.5 s; wider
    splits stay. Off: the stance as perceived (about two steps fewer per 30 s of standing still on a real recording)"""
    foot_settle: bool = True
    """M4: with the foot lock, when the raw stance stays 3 cm or more from the locked one, the locks creep to it (a foot
    locked in passing, while the person settles into their stance, otherwise keeps that stale place for seconds)"""
    level_still: bool = True
    """M1: calibrate the levelling (and the floor) only while the person stands still (both feet planted, the body
    keypoints slower than 0.35 m/s); off: any frame with both feet down, as before"""
    floor: Literal["ankle", "calib"] = "ankle"
    """M1: pelvis height. ankle: the lowest ankle on the floor every frame (the reference never leaves the ground);
    calib: the floor line the planted feet stand on in the image (PEAR, with --contact image); when both feet move
    above it (a jump) the pelvis rises by their lift"""
    min_knee_deg: float = 30.0
    """M4: with the foot lock, in double support lower the pelvis until both knees bend at least this much (0: off;
    the knee joint angle, 0 = straight; the thigh-shank inner angle is about 180 minus it). 30: straighter than the
    robot's own stand (38); was 50, a deeper crouch that stepped less while standing still (plan doc, M4)"""
    x2u_python: str | None = None
    """x2ultra's Python (default: $X2U_PYTHON, else x2ultra/.venv-live/bin/python next to this checkout)"""
    heading: Literal["start", "camera"] = "start"
    """start: the person's first heading is the robot's forward; camera: facing the camera is"""
    camera_pitch_deg: float = 0.0
    """camera tilt down (degrees)"""
    camera_roll_deg: float = 0.0
    """camera turned about its optical axis (degrees, + = its right side down: the picture turns counter-clockwise)"""
    camera_hfov_deg: float = 70.0
    """camera horizontal field of view (degrees): the metric scale of root translation"""
    camera_calib: str = "auto"
    """the site's camera calibration: auto (x2ultra's config/camera/camera.yaml when present, live sources only),
    off, or a camera.yaml path; replaces camera_pitch_deg / camera_roll_deg / camera_hfov_deg"""
    allow_cpu: bool = False
    """let PEAR run without CUDA (slow)"""
    loop_video: bool = True
    """restart a video at its end"""
    camera_fps: float = 20.0
    """camera images per second sent to the page"""
    camera_width: int = 640
    """long side of the camera images sent to the page (px)"""
    host: str = "127.0.0.1"
    """web bind address (0.0.0.0 to reach it from other machines)"""
    port: int = 8080
    lang: Literal["zh", "en"] = "zh"
    """web UI language"""
    file_dialog: Literal["auto", "native", "web"] = "auto"
    """video picker: the desktop's dialog (zenity / kdialog) or an in-page browser"""
    split: Literal["off", "compute"] = "off"
    """F3: compute: only the compute end here (perception, session, foot lock, policy), the robot's physics and the
    page on the sim end over ROS2 (x2u_show sim_node, which serves the page: --host / --port / --lang are its
    parameters there). Needs PolicyArena/.venv-ros and x2ultra/ros2's workspace sourced"""
    ros_args: str = ""
    """with --split compute: ROS arguments of the compute node (e.g. --ros-args="-r __ns:=/x2u/show2"; the sim end the same)"""

    def run(self) -> None:
        from policy_arena.show.link import BridgeOptions, BridgeProcess, check_source
        from policy_arena.show.session import ShowCfg
        from policy_arena.show.stage import ShowStage, ShowStageCfg
        from policy_arena.show.web import MAX_EXTRA_BUFFER, MAX_LOOKAHEAD, ShowWeb

        stage_cls = ShowStage
        if self.split == "compute":
            try:
                from x2u_show.compute_node import serve
            except ImportError as e:
                raise SystemExit(f"--split compute needs ROS2 ({e}): run with PolicyArena/.venv-ros after "
                                 "`source ~/.cache/x2u/ros2/install/setup.bash` (x2ultra/ros2/build.sh)") from e
            from policy_arena.show.split import RemoteShowStage as stage_cls

        if not 0 <= self.lookahead <= MAX_LOOKAHEAD:
            raise SystemExit(f"--lookahead must be 0..{MAX_LOOKAHEAD}")
        if not 0 <= self.extra_buffer <= MAX_EXTRA_BUFFER:
            raise SystemExit(f"--extra-buffer must be 0..{MAX_EXTRA_BUFFER}")
        try:
            source = check_source(self.source)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        options = BridgeOptions(source=source, camera_capture=self.camera_capture, perception=self.perception,
                                root_translation=self.root_translation,
                                heading=self.heading, camera_pitch_deg=self.camera_pitch_deg,
                                camera_roll_deg=self.camera_roll_deg, level_track_s=self.level_track_s,
                                level_max_deg=self.level_max_deg,
                                camera_hfov_deg=self.camera_hfov_deg, camera_calib=self.camera_calib,
                                allow_cpu=self.allow_cpu,
                                camera_width=self.camera_width, camera_fps=self.camera_fps, loop=self.loop_video,
                                level=self.level, contact=self.contact, zone=self.zone, level_still=self.level_still,
                                floor=self.floor,
                                zone_file=self.zone_file if self.trigger == "zone" else "", zone_tuning=self.zone_tuning)
        show = ShowCfg(extra_buffer=self.extra_buffer, smoothing=float(self.smoothing), lookahead=self.lookahead or None,
                       latency_mode=self.latency_mode,
                       foot_lock=self.foot_lock, foot_balance=self.foot_balance, foot_min_knee_deg=self.min_knee_deg,
                       foot_square=self.foot_square, foot_settle=self.foot_settle, foot_gate=self.foot_gate,
                       foot_swing_gain=self.foot_swing_gain, foot_retract_h=self.foot_retract_h,
                       foot_home_radius=self.foot_home_radius,
                       lost_stand_s=self.lost_stand_s, trigger=self.trigger, round_s=self.round_s)
        stage = stage_cls(ShowStageCfg(layout="overlay", show=show))
        bridge = BridgeProcess(self.x2u_python, options, on_log=lambda message, kind: stage.log(message, kind))
        stage.bridge = bridge
        stage.start(self.policy)
        bridge.start()
        try:
            if self.split == "compute":
                serve(stage, bridge, self.lang, self.ros_args)
                return
            ShowWeb(stage, bridge, host=self.host, port=self.port, lang=self.lang, file_dialog=self.file_dialog).run()
        finally:
            bridge.stop()


def main() -> None:
    tyro.cli(Show, description=__doc__).run()


if __name__ == "__main__":
    main()
