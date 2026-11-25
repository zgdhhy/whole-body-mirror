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
    source: str = "webcam:0"
    """webcam:N (camera device N) | video:PATH (played at its own rate, looped) | replay:NPZ (an x2ultra clip)"""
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
    level: Literal["off", "com"] = "com"
    """M1: level the person by gravity at the start (com: turn them until the robot's COM is over its feet as in its
    stand; calibrated while the person stands still for ~2 s after appearing, again after each re-zero)"""
    level_track_s: float = 0.0
    """M1: after the start calibration keep levelling while the person stands still, with this time constant (s of
    still time; 0: hold the start calibration). The monocular lean changes with the pose and the place in the image"""
    level_max_deg: float = 30.0
    """M1: bound of the levelling correction (degrees); with --camera-pitch-deg / --camera-roll-deg measured, ~8 keeps
    a person who starts standing crooked from being levelled by much"""
    contact: Literal["off", "image"] = "image"
    """M2: each foot's planted / moving state from its image motion (PEAR only), used by the foot lock"""
    zone: Literal["off", "feet"] = "off"
    """M6: feet: follow only while the person's feet are in a 1 m square centred where they stood at the start (PEAR
    only); out of it for lost_stand_s: the robot goes back to its stand, and re-enters when they return (default off)"""
    lost_stand_s: float = 1.0
    """M6: seconds the person may be lost (out of view or of the zone) before the robot goes back to its stand
    (0: hold the last pose until they return)"""
    foot_lock: bool = False
    """M4: lock the reference's planted feet in place (flat, on the floor) and re-solve the legs. Default off since
    2026-11-24 (the robot follows the retargeting as is); the balance tilt, the minimum knee bend, the lock settling
    and the front-to-back squaring below all work on the locked feet and only act with it on"""
    foot_balance: bool = True
    """M4: with the foot lock, tilt the reference about the locked feet to keep its COM over them"""
    foot_balance_single: bool = False
    """M4: with foot balance, also in single support: tilt the reference about the one locked foot until its COM is
    over it (the weight moves onto the support foot before the other lifts)"""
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

    def run(self) -> None:
        from policy_arena.show.link import BridgeOptions, BridgeProcess, check_source
        from policy_arena.show.session import ShowCfg
        from policy_arena.show.stage import ShowStage, ShowStageCfg
        from policy_arena.show.web import MAX_EXTRA_BUFFER, MAX_LOOKAHEAD, ShowWeb

        if not 0 <= self.lookahead <= MAX_LOOKAHEAD:
            raise SystemExit(f"--lookahead must be 0..{MAX_LOOKAHEAD}")
        if not 0 <= self.extra_buffer <= MAX_EXTRA_BUFFER:
            raise SystemExit(f"--extra-buffer must be 0..{MAX_EXTRA_BUFFER}")
        try:
            source = check_source(self.source)
        except ValueError as e:
            raise SystemExit(str(e)) from e
        options = BridgeOptions(source=source, perception=self.perception, root_translation=self.root_translation,
                                heading=self.heading, camera_pitch_deg=self.camera_pitch_deg,
                                camera_roll_deg=self.camera_roll_deg, level_track_s=self.level_track_s,
                                level_max_deg=self.level_max_deg,
                                camera_hfov_deg=self.camera_hfov_deg, allow_cpu=self.allow_cpu,
                                camera_width=self.camera_width, camera_fps=self.camera_fps, loop=self.loop_video,
                                level=self.level, contact=self.contact, zone=self.zone, level_still=self.level_still,
                                floor=self.floor)
        show = ShowCfg(extra_buffer=self.extra_buffer, smoothing=float(self.smoothing), lookahead=self.lookahead or None,
                       latency_mode=self.latency_mode,
                       foot_lock=self.foot_lock, foot_balance=self.foot_balance, foot_min_knee_deg=self.min_knee_deg,
                       foot_balance_single=self.foot_balance_single, foot_square=self.foot_square,
                       foot_settle=self.foot_settle,
                       lost_stand_s=self.lost_stand_s)
        stage = ShowStage(ShowStageCfg(layout="overlay", show=show))
        bridge = BridgeProcess(self.x2u_python, options, on_log=lambda message, kind: stage.log(message, kind))
        stage.bridge = bridge
        stage.start(self.policy)
        bridge.start()
        try:
            ShowWeb(stage, bridge, host=self.host, port=self.port, lang=self.lang, file_dialog=self.file_dialog).run()
        finally:
            bridge.stop()


def main() -> None:
    tyro.cli(Show, description=__doc__).run()


if __name__ == "__main__":
    main()
