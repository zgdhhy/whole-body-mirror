"""`x2u video retarget` / `x2u camera retarget` session runner."""

from __future__ import annotations

import datetime as dt
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from x2u.core.config import load_config
from x2u.core.motion import save_clip
from x2u.core.robot import load_robot

from .pipeline import OUTPUT_HZ, LivePipeline
from .sources import VideoFileSource, parse_source


def make_perception(name: str, pitch_down_deg: float, allow_cpu: bool, hfov_deg: float = 70.0,
                    camera_calib: str | Path | None = "off", roll_deg: float = 0.0):
    """``camera_calib``: off | auto | a camera.yaml path (camera_calib.load_camera); with a calibration the
    assumed pitch, roll and field of view are ignored."""
    from .camera_calib import describe, load_camera

    cfg = load_config()
    camera = load_camera(camera_calib, pitch_down_deg=pitch_down_deg, hfov_deg=hfov_deg, roll_deg=roll_deg)
    print(f"[x2u] {describe(camera)}", file=sys.stderr, flush=True)
    if name == "mediapipe":
        from .mediapipe_pose import MediaPipePose

        return MediaPipePose(cfg.path("mediapipe.pose_model"), camera=camera)
    if name == "pear":
        from .pear_pose import PearPose

        return PearPose(cfg.path("pear.bundle"), allow_cpu=allow_cpu, camera=camera)
    raise ValueError(name)


def preview_model():
    """Visual X2 model plus a floor grid and a light (preview only; the training model and its
    hash are untouched). Returns (model, qpos address of each robot joint in training order)."""
    import mujoco

    from x2u.core.robot import build_spec

    cfg = load_config()
    spec = build_spec(cfg.path("robot.mjcf"), tuple(cfg.get("robot.welded_joints", ())), visual=True)
    spec.add_texture(name="x2u_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.42, 0.45, 0.5],
                     rgb2=[0.33, 0.36, 0.41], mark=mujoco.mjtMark.mjMARK_EDGE,
                     markrgb=[0.7, 0.72, 0.76], width=512, height=512)
    mat = spec.add_material(name="x2u_grid", texrepeat=[2, 2], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "x2u_grid"  # one checker = 0.5 m
    spec.worldbody.add_geom(name="x2u_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            material="x2u_grid", contype=0, conaffinity=0)
    spec.worldbody.add_light(name="x2u_sun", pos=[0, 0, 5], dir=[0.3, 0.2, -1],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=True)
    model = spec.compile()
    hinges = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    names = tuple(model.joint(j).name for j in hinges)
    if names != load_robot().joint_names:
        raise RuntimeError("preview model joint order differs from the training model")
    return model, model.jnt_qposadr[hinges].copy()


class Preview:
    """MuJoCo passive viewer of the published pose: visual model on a 0.5 m floor grid, camera
    following the pelvis, the last few seconds of the root path drawn on the floor."""

    TRAIL = 250  # samples (5 s at 50 Hz)

    def __init__(self):
        import mujoco
        import mujoco.viewer

        self.model, self.qpos_adr = preview_model()
        self.data = mujoco.MjData(self.model)
        self.trail: list[np.ndarray] = []
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        with self.viewer.lock():
            cam = self.viewer.cam
            cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            cam.trackbodyid = int(self.model.jnt_bodyid[0])  # the floating base
            cam.distance, cam.elevation, cam.azimuth = 4.0, -20.0, 150.0

    def __call__(self, f):
        import mujoco

        self.data.qpos[:3] = f.root_pos_w
        self.data.qpos[3:7] = f.root_quat_w
        self.data.qpos[self.qpos_adr] = f.joint_pos
        mujoco.mj_kinematics(self.model, self.data)
        p = np.array([f.root_pos_w[0], f.root_pos_w[1], 0.005])
        if not self.trail or np.linalg.norm(p - self.trail[-1]) > 0.01:
            self.trail = (self.trail + [p])[-self.TRAIL:]
        with self.viewer.lock():
            scn = self.viewer.user_scn
            n = 0
            for a, b in zip(self.trail, self.trail[1:]):
                if n >= scn.maxgeom:
                    break
                g = scn.geoms[n]
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                    np.eye(3).ravel(), np.array([1.0, 0.55, 0.1, 0.9], np.float32))
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, a, b)
                n += 1
            scn.ngeom = n
        self.viewer.sync()

    def close(self):
        self.viewer.close()


def _show(image, accepted: bool, percep) -> bool:
    """Camera window with the PEAR person box and tracking state. Returns True on 'q'."""
    import cv2

    img = image.copy()
    bbox = getattr(getattr(percep, "pear", None), "bbox", None)
    color = (0, 200, 0) if accepted else (0, 0, 255)
    if bbox is not None:
        x0, y0, x1, y1 = (int(v) for v in bbox)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
    cv2.putText(img, "tracking" if accepted else "lost", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, color, 3)
    cv2.imshow("x2u camera (q quits)", img)
    return (cv2.waitKey(1) & 0xFF) == ord("q")


class VideoClock:
    """The deterministic 50 Hz clock over a (non-realtime) video's time: a tick at t publishes the newest frame
    stamped at or before t. Call ``before(stamp)`` ahead of processing a frame (the ticks before it still see the
    previous frame) and ``at(stamp)`` after it (the tick at its stamp sees it)."""

    def __init__(self, emit):
        self.emit = emit
        self.n = 0

    def _run(self, stamp_s: float, inclusive: bool) -> None:
        while True:
            t = self.n / OUTPUT_HZ
            if t > stamp_s + 1e-9 or (not inclusive and t >= stamp_s - 1e-9):
                return
            self.emit(t, round(t * 1e9))
            self.n += 1

    def before(self, stamp_s: float) -> None:
        self._run(stamp_s, False)

    def at(self, stamp_s: float) -> None:
        self._run(stamp_s, True)


def run_live(source: str, perception: str, *, record: bool = False, ros2: bool = False,
             preview: bool = False, pitch_down_deg: float = 0.0, max_frames: int | None = None,
             allow_cpu: bool = False, frames_out: list | None = None,
             realtime: bool = False, show_camera: bool = False, heading: str = "start",
             smoothing: str = "auto", root_translation: bool = False,
             camera_hfov_deg: float = 70.0, camera_calib: str = "off", progress: bool = True) -> dict:
    from x2u.core.progress import advance_to, bar

    robot = load_robot()
    percep = make_perception(perception, pitch_down_deg, allow_cpu, camera_hfov_deg, camera_calib)
    pipe = LivePipeline(robot, percep, record=record, heading=heading, smoothing=smoothing,
                        root_translation=root_translation)
    # a live camera survives a gap (USB replug, the camera node restarting): it waits and reopens; a video ends
    src = parse_source(source, realtime, persist=not source.startswith("video:"))
    sinks = []
    if ros2:
        from .ros2_pub import Ros2Publisher

        sinks.append(Ros2Publisher())
    if preview:
        sinks.append(Preview())
    if frames_out is not None:
        sinks.append(frames_out.append)
    emitted = {"n": 0, "valid": 0}

    def emit(now_s: float, stamp_ns: int):
        f = pipe.reference_frame(now_s, stamp_ns)
        if f is None:
            return
        emitted["n"] += 1
        emitted["valid"] += int(f.valid)
        for sink in sinks:
            sink(f)

    stop = threading.Event()
    period = 1.0 / OUTPUT_HZ
    clock = None
    if src.live:  # wall-clock 50 Hz publisher thread
        def loop():
            next_t = time.monotonic()
            while not stop.is_set():
                now = time.monotonic()
                emit(now, time.time_ns())
                next_t += period
                time.sleep(max(0.0, next_t - time.monotonic()))
        clock = threading.Thread(target=loop, daemon=True)
        clock.start()

    # Progress for video files only (a webcam has no end; its logs stay uncluttered).
    pbar = bar(None, enabled=False)
    if isinstance(src, VideoFileSource):
        total = int(src.cap.get(7)) or 0  # CAP_PROP_FRAME_COUNT
        if max_frames:
            total = min(total, max_frames) if total else max_frames
        pbar = bar(total, desc=f"{perception} {src.path.name}", unit="frame", enabled=progress)
    video_clock = None if src.live else VideoClock(emit)  # deterministic simulated clock over video time
    try:
        for vf in src.frames():
            if vf is None:  # a persistent camera's gap: the clock goes on publishing invalid frames
                continue
            if video_clock:
                video_clock.before(vf.stamp_s)
            ok = pipe.process(vf.image_bgr, vf.stamp_s, wall_start=vf.stamp_s if src.live else None,
                              framing=vf.framing)
            if video_clock:
                video_clock.at(vf.stamp_s)
            advance_to(pbar, vf.index + 1)
            if show_camera and _show(vf.image_bgr, ok, percep):
                break
            if max_frames and vf.index + 1 >= max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        pbar.close()
        stop.set()
        if clock:
            clock.join(timeout=1)
        src.close()
        percep.close()
        for sink in sinks:
            if hasattr(sink, "close"):
                sink.close()

    st = pipe.state
    summary = {
        "source": source, "perception": perception,
        "camera_frames": st.perception_frames, "accepted_frames": st.accepted_frames,
        "reference_frames": emitted["n"], "valid_reference_frames": emitted["valid"],
        "ik_ms_median": round(float(np.median(st.ik_ms)), 2) if st.ik_ms else None,
        "capture_to_pose_ms_median": round(float(np.median(st.latency_ms)), 1) if st.latency_ms else None,
    }
    if pipe.root is not None:
        summary["root_translation"] = {
            "final_xy_m": [round(float(v), 3) for v in pipe.root.xy],
            "outliers_held": pipe.root.rejected, "rebased": pipe.root.rebased}
    if record:
        summary["recording"] = save_session(pipe, robot, perception, source)
    return summary


def save_session(pipe: LivePipeline, robot, perception: str, source: str) -> list[str]:
    """The recording as clips (one per stretch without a gap, LivePipeline.recorded_clips) and their manifest rows;
    with more than one stretch the clip ids end in _s01, _s02, ... Returns the clip paths."""
    from x2u.offline.manifest import clip_manifest, read_jsonl, write_jsonl

    clips = pipe.recorded_clips()
    if not clips:
        return []
    cfg = load_config()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = read_jsonl(clip_manifest("live_sessions"))
    paths = []
    for k, (clip, report) in enumerate(clips, 1):
        clip_id = f"{stamp}_{perception}" + (f"_s{k:02d}" if len(clips) > 1 else "")
        path = cfg.output_root / "live_sessions" / f"{clip_id}.npz"
        save_clip(path, clip, robot.joint_names)
        rows.append({
            "clip_id": clip_id, "source": perception, "video": source, "backend": "gmr",
            "adapter": pipe.spec.adapter_name, "spec_digest": pipe.spec.digest,
            "robot_sha256": robot.sha256, "status": "ok",
            "clip_root": "output", "clip_path": path.relative_to(cfg.output_root).as_posix(),
            "frames": int(len(clip["joint_pos"])),
            "convert": {"z_shift_m": round(report.z_shift_m, 4), "clamped_deg": report.clamped_deg},
        })
        paths.append(str(path))
    write_jsonl(clip_manifest("live_sessions"), rows)
    return paths


def main_summary(summary: dict) -> str:
    return json.dumps(summary, ensure_ascii=False, indent=1)
