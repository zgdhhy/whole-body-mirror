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
    level: Literal["off", "com", "auto"] = "auto"
    """M1: level the person by gravity at the start (com: turn them until the robot's COM is over its feet as in its
    stand; calibrated while the person stands still for ~2 s after appearing, again after each re-zero). auto: com
    without a camera calibration, off with one (--camera-calib: the calibration levels the person already)"""
    contact: Literal["off", "image"] = "image"
    """M2: each foot's planted / moving state from its image motion (PEAR only), used by the foot lock"""
    zone: Literal["off", "feet"] = "off"
    """M6: follow only while the person's feet are in a 1 m square centred where they stood at the start (PEAR only);
    out of it, or out of view, for lost_stand_s: the robot goes back to its stand, and re-enters when they return"""
    trigger: Literal["auto", "button", "zone"] = "zone"
    """what starts a round of the show: zone (the page's start button, or a new person standing in the calibrated
    standing zone ~3.5 s; without a zone file: the button only) | button | auto (no rounds: follow whoever is seen,
    no time limit, a fall resets where the robot fell). A round ends after round_s or with the stop button"""
    round_s: float = 100.0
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
    """M4: lock the reference's planted feet in place (flat, on the floor) and re-solve the legs"""
    foot_balance: bool = True
    """M4: with the foot lock, tilt the reference about the locked feet to keep its COM over them"""
    min_knee_deg: float = 50.0
    """M4: with the foot lock, in double support lower the pelvis until both knees bend this much (0: off)"""
    x2u_python: str | None = None
    """x2ultra's Python (default: $X2U_PYTHON, else x2ultra/.venv-live/bin/python next to this checkout)"""
    heading: Literal["start", "camera"] = "start"
    """start: the person's first heading is the robot's forward; camera: facing the camera is"""
    camera_pitch_deg: float = 0.0
    """camera tilt down (degrees)"""
    camera_hfov_deg: float = 70.0
    """camera horizontal field of view (degrees): the metric scale of root translation"""
    camera_calib: str = "auto"
    """the site's camera calibration: auto (x2ultra's config/camera/camera.yaml when present, live sources only),
    off, or a camera.yaml path; replaces camera_pitch_deg / camera_hfov_deg"""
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
                                camera_hfov_deg=self.camera_hfov_deg, camera_calib=self.camera_calib,
                                allow_cpu=self.allow_cpu,
                                camera_width=self.camera_width, camera_fps=self.camera_fps, loop=self.loop_video,
                                level=self.level, contact=self.contact, zone=self.zone,
                                zone_file=self.zone_file if self.trigger == "zone" else "", zone_tuning=self.zone_tuning)
        show = ShowCfg(extra_buffer=self.extra_buffer, smoothing=float(self.smoothing), lookahead=self.lookahead or None,
                       foot_lock=self.foot_lock, foot_balance=self.foot_balance, foot_min_knee_deg=self.min_knee_deg,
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
