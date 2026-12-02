"""Live show: a camera (or a video) -> x2motion's real-time retargeting -> a tracking policy controlling the
simulated AgiBot X2 Ultra, in the browser, with the retargeted reference as a ghost and the camera image beside it.

x2motion runs as a child process in its own environment (default: x2motion/.venv-live next to this checkout, or
$X2U_PYTHON, or --x2u-python). The robot follows the stream with the policy's lookahead as delay (10 frames, 200 ms
for MorphMimic) so that every future frame the policy previews is a real one.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tyro

from policy_arena.show import livecfg

ASSETS = Path(__file__).resolve().parents[3] / "assets"
# Whole-body imitation plan (docs/全身模仿方案计划.md, M5): SuperMimic 13k with the knee bend below steps the least
# while the person stands.
DEFAULT_POLICY = ASSETS / "agibot-x2-ultra" / "policies" / "x2_gencoord_13k"
# The defaults below are the saved ones (PolicyArena/config/live.yaml, written by the page's control panel; shared
# with arena play): an option given here overrides them for this run only.
LIVE = livecfg.load()


@dataclass
class Show:
    """Live demo: camera / video -> x2motion real-time retargeting -> tracking policy on the simulated X2 (browser)."""

    policy: str = LIVE["policy"] or str(DEFAULT_POLICY)
    """the tracking policy (default: SuperMimic x2_gencoord_13k; MorphMimic: assets/agibot-x2-ultra-mm/policies/x2_all_A)"""
    source: str = "ros"
    """ros[:TOPIC] (the camera's ROS2 topic, default /x2u/camera/image_raw/compressed; the camera node x2u-camera is
    started on this machine when nobody publishes it) | webcam:N or webcam:/dev/... (the camera opened directly) |
    video:PATH (played at its own rate, looped) | replay:NPZ (an x2motion clip)"""
    camera_capture: str = "1280x1024"
    """the camera mode for webcam: sources (MJPG WxH, the sensor's full view, scaled to 640 wide as the evaluation
    videos); default: the driver's mode (640x480, a crop of the middle)"""
    perception: Literal["mediapipe", "pear"] = LIVE["perception"]
    """x2motion's pose estimation: MediaPipe (CPU) or PEAR (GPU, about 3 GB of weights)"""
    root_translation: bool = LIVE["root_translation"]
    """follow the person's horizontal movement (monocular depth is noisy; default: the robot stays in place)"""
    extra_buffer: int = LIVE["extra_buffer"]
    """jitter buffer frames on top of the policy's lookahead (0-25, 20 ms each)"""
    lookahead: int = LIVE["lookahead"]
    """frames the stream is delayed for the policy's preview of the future (20 ms each; 0: the policy's whole window,
    46 for SuperMimic, 10 for MorphMimic). Fewer: lower latency, the later preview frames repeat the newest one.
    11 with smoothing 1: fewer steps than the handoff's 11 / 2 at 60 ms less latency; 20: fewer steps still, 180 ms
    more latency (plan doc, M5)"""
    smoothing: Literal[0, 1, 2, 3] = LIVE["smoothing"]
    """smoothing of the retargeted stream: Gaussian sigma in frames (0 off; costs 3 * sigma + 1 frames of delay)"""
    latency_mode: Literal["legacy", "preview"] = LIVE["latency_mode"]
    """how the smoothing gets the future frames its centred kernel needs. legacy: a frame waits for them before the
    policy sees it (3 * sigma + 1 frames more delay); preview: it enters the policy's preview at once, smoothed with
    what has arrived, and is re-smoothed in place before the robot tracks it (no extra delay; the newest preview
    frames are noisier). Also a switch on the page, to compare the two"""
    level: Literal["off", "com", "auto"] = LIVE["level"]
    """M1: level the person by gravity at the start (com: turn them until the robot's COM is over its feet as in its
    stand; calibrated while the person stands still for ~2 s after appearing, again after each re-zero). auto: com
    without a camera calibration, off with one (--camera-calib: the calibration levels the person already)"""
    zone: Literal["off", "feet"] = LIVE["zone"]
    """M6: follow only while the person's feet are in a 1 m square centred where they stood at the start (PEAR only);
    out of it, or out of view, for lost_stand_s: the robot goes back to its stand, and re-enters when they return"""
    trigger: Literal["auto", "button", "zone"] = LIVE["trigger"]
    """what starts a round of the show: zone (the page's start button, or a new person standing in the calibrated
    standing zone ~1.5 s; without a zone file: the button only) | button | auto (no rounds: follow whoever is seen,
    no time limit, a fall resets where the robot fell). A round ends after round_s or with the stop button"""
    round_s: float = LIVE["round_s"]
    """a round's length in seconds (0: until the stop button)"""
    zone_file: str = "default"
    """the standing zone (actor_zone.yaml, drawn with x2u-calib; default: x2motion/calibration/actor_zone/actor_zone.yaml;
    PEAR only)"""
    zone_tuning: str = "default"
    """the standing zone's tuning (actor_tuning.yaml, times in seconds; default: x2motion's; '': 1113's defaults with
    x2u's association gates and gap_hold_s)"""
    lost_stand_s: float = LIVE["lost_stand_s"]
    """M6: seconds the person may be lost (out of view or of the zone) before the robot goes back to its stand
    (0: hold the last pose until they return)"""
    foot_lock: bool = LIVE["foot_lock"]
    """M4: lock the reference's planted feet in place (flat, on the floor), re-solve the legs and place the COM over
    them (footlock.py). The balance, the lift gate, the swing gain, the landing back home, the minimum knee bend, the
    lock settling and the front-to-back squaring below all work on the locked feet and only act with it on. Off: the
    robot follows the retargeting as is (it walks: a monocular stance has the pelvis ~18 cm ahead of the feet)"""
    kick_assist: bool = LIVE["kick_assist"]
    """M4: lifts and kicks: the lift gate (the weight over the other foot first), the retraction (the foot back over
    where it stood before it lands) and the landing back home; off: the reference as perceived"""
    foot_swing_gain: float = LIVE["foot_swing_gain"]
    """M4: on one foot, the free hip's flexion beyond where it was released is scaled by this (the policy reaches ~75 percent
    of an asked kick; 1: off)"""
    floor: Literal["ankle", "calib"] = LIVE["floor"]
    """M1: pelvis height. ankle: the lowest ankle on the floor every frame (the reference never leaves the ground);
    calib: the floor line the planted feet stand on in the image (PEAR, with --contact image); when both feet move
    above it (a jump) the pelvis rises by their lift"""
    min_knee_deg: float = LIVE["min_knee_deg"]
    """M4: with the foot lock, in double support lower the pelvis until both knees bend at least this much (0: off;
    the knee joint angle, 0 = straight; the thigh-shank inner angle is about 180 minus it). 30: straighter than the
    robot's own stand (38); was 50, a deeper crouch that stepped less while standing still (plan doc, M4). The
    stand the robot waits on bends its knees exactly this much (0: the robot's own stand)"""
    symmetric: bool = LIVE["symmetric"]
    """average the policy with its mirror image (symmetry.py): exactly left-right symmetric, without the lean each
    checkpoint learnt (13k: 2 deg to the left standing); one more inference per step"""
    x2u_python: str | None = None
    """x2motion's Python (default: $X2U_PYTHON, else x2motion/.venv-live/bin/python next to this checkout)"""
    heading: Literal["start", "camera"] = LIVE["heading"]
    """start: the person's first heading is the robot's forward; camera: facing the camera is"""
    camera_pitch_deg: float = 0.0
    """camera tilt down (degrees)"""
    camera_roll_deg: float = 0.0
    """camera turned about its optical axis (degrees, + = its right side down: the picture turns counter-clockwise)"""
    camera_hfov_deg: float = 70.0
    """camera horizontal field of view (degrees): the metric scale of root translation"""
    camera_calib: str = LIVE["camera_calib"]
    """the site's camera calibration: auto (x2motion's calibration/camera/camera.yaml when present, live sources only),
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
    parameters there). Needs PolicyArena/.venv-ros and x2motion/ros2's workspace sourced"""
    ros_args: str = ""
    """with --split compute: ROS arguments of the compute node (e.g. --ros-args="-r __ns:=/x2u/show2"; the sim end the same)"""

    def live_values(self) -> dict:
        """The saved defaults with this run's options, checked against the control panel's ranges (livecfg): a value
        the panel cannot hold would make every save from the page fail."""
        values = {}
        for key in livecfg.KEYS:
            item, value = livecfg.BY_KEY[key], getattr(self, key)
            if item.kind == "path":
                values[key] = value
                continue
            try:
                values[key] = item.check(value)
            except ValueError as e:
                raise SystemExit(f"--{key.replace('_', '-')} {value!r}: {e}") from e
        return values

    def run(self) -> None:
        from policy_arena.show.link import BridgeOptions, BridgeProcess, check_source
        from policy_arena.show.session import ShowCfg
        from policy_arena.show.stage import ShowStage, ShowStageCfg
        from policy_arena.show.web import ShowWeb

        stage_cls = ShowStage
        if self.split == "compute":
            try:
                from x2u_show.compute_node import serve
            except ImportError as e:
                raise SystemExit(f"--split compute needs ROS2 ({e}): run with PolicyArena/.venv-ros after "
                                 "`source ~/.cache/x2u/ros2/install/setup.bash` (x2motion/ros2/build.sh)") from e
            from policy_arena.show.split import RemoteShowStage as stage_cls

        values = self.live_values()
        try:
            source = check_source(self.source)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        options = BridgeOptions(source=source, camera_capture=self.camera_capture,
                                camera_pitch_deg=self.camera_pitch_deg, camera_roll_deg=self.camera_roll_deg,
                                camera_hfov_deg=self.camera_hfov_deg, allow_cpu=self.allow_cpu,
                                camera_width=self.camera_width, camera_fps=self.camera_fps, loop=self.loop_video,
                                zone_file=self.zone_file if self.trigger == "zone" else "", zone_tuning=self.zone_tuning,
                                contact="image",
                                **livecfg.bridge_kwargs(values))
        show = ShowCfg(**livecfg.show_kwargs(values))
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
