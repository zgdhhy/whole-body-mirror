"""`x2u video render`: an mp4 of the source video next to the robot it retargets to.

Each perception model (one panel per ``--perception``) runs the live pipeline over the whole
video (deterministic video time, same as ``x2u video retarget`` without ``--realtime``), keeping
the newest accepted pose per video frame. The video is then read again and each frame is written
as ``source | robot (model A) | robot (model B) ...``, every robot panel rendered offscreen from
the same camera.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

LABEL = {"mediapipe": "MediaPipe", "pear": "PEAR"}
HEADER_PX = 44
TRAIL_S = 5.0


@dataclass
class Track:
    """One perception model over a video: pose per video frame (held while lost)."""

    perception: str
    qpos: np.ndarray  # (T, 7 + 29), NaN before the first accepted pose
    accepted: np.ndarray  # (T,) bool: this frame produced a pose
    summary: dict = field(default_factory=dict)


def track_video(video: Path, perception: str, *, pitch_down_deg: float = 0.0,
                allow_cpu: bool = False, heading: str = "camera", smoothing: str = "auto",
                root_translation: bool = False, camera_hfov_deg: float = 70.0, camera_calib: str = "off",
                max_frames: int | None = None, progress: bool = True) -> Track:
    from x2u.core.progress import advance_to, bar
    from x2u.core.robot import load_robot

    from .pipeline import LivePipeline
    from .run import make_perception
    from .sources import VideoFileSource

    robot = load_robot()
    percep = make_perception(perception, pitch_down_deg, allow_cpu, camera_hfov_deg, camera_calib)
    pipe = LivePipeline(robot, percep, heading=heading, smoothing=smoothing,
                        root_translation=root_translation)
    src = VideoFileSource(Path(video))
    total = int(src.cap.get(7)) or 0  # CAP_PROP_FRAME_COUNT
    if max_frames:
        total = min(total, max_frames) if total else max_frames
    rows, ok = [], []
    nq = 7 + len(robot.joint_names)
    pbar = bar(total, desc=LABEL.get(perception, perception), unit="frame", enabled=progress)
    try:
        for vf in src.frames():
            accepted = pipe.process(vf.image_bgr, vf.stamp_s)
            latest = pipe.state.latest
            rows.append(latest.qpos.copy() if latest is not None else np.full(nq, np.nan))
            ok.append(accepted)
            advance_to(pbar, vf.index + 1)
            if max_frames and vf.index + 1 >= max_frames:
                break
    finally:
        pbar.close()
        src.close()
        percep.close()
    st = pipe.state
    qpos = np.stack(rows) if rows else np.zeros((0, nq))
    accepted = np.array(ok, bool)
    summary = {
        "video_frames": len(rows),
        "accepted_frames": int(accepted.sum()),
        "accepted_ratio": round(float(accepted.mean()), 3) if len(rows) else 0.0,
        "ik_ms_median": round(float(np.median(st.ik_ms)), 2) if st.ik_ms else None,
    }
    return Track(perception, qpos, accepted, summary)


def pairwise_difference(a: Track, b: Track) -> dict:
    """Joint-angle disagreement between two tracks over frames where both accepted a pose."""
    n = min(len(a.qpos), len(b.qpos))
    both = a.accepted[:n] & b.accepted[:n]
    if not both.any():
        return {"frames": 0}
    d = np.degrees(np.abs(a.qpos[:n][both, 7:] - b.qpos[:n][both, 7:]))
    from x2u.core.robot import load_robot

    names = load_robot().joint_names
    per_joint = d.mean(0)
    worst = np.argsort(per_joint)[::-1][:5]
    return {
        "frames": int(both.sum()),
        "joint_abs_diff_deg_mean": round(float(d.mean()), 2),
        "joint_abs_diff_deg_p95": round(float(np.percentile(d, 95)), 2),
        "most_different_joints_deg": {names[i]: round(float(per_joint[i]), 1) for i in worst},
    }


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


class RobotPanel:
    """Offscreen renderer of the preview model (floor grid, light) with a pelvis-following
    camera in front of the robot, so a person facing the camera and the robot mirror each other
    the way the source video shows them."""

    def __init__(self, width: int, height: int, *, azimuth: float = 180.0,
                 elevation: float = -12.0, distance: float = 3.6):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco

        from .run import preview_model

        self.mj = mujoco
        self.model, self.qpos_adr = preview_model()
        self.model.vis.quality.shadowsize = 8192
        # The preview's sun shines from behind the robot; light the front we look at.
        self.model.vis.headlight.ambient[:] = 0.35
        self.model.vis.headlight.diffuse[:] = 0.55
        self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, width)
        self.model.vis.global_.offheight = max(self.model.vis.global_.offheight, height)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.trail: list[np.ndarray] = []

    def reset(self):
        self.trail = []

    def __call__(self, qpos: np.ndarray, trail_len: int) -> np.ndarray:
        mj = self.mj
        if np.isnan(qpos[0]):
            self.data.qpos[:] = self.model.qpos0
        else:
            self.data.qpos[:7] = qpos[:7]
            self.data.qpos[self.qpos_adr] = qpos[7:]
        mj.mj_kinematics(self.model, self.data)
        root = self.data.qpos[:3]
        self.cam.lookat[:] = (root[0], root[1], 0.75)
        p = np.array([root[0], root[1], 0.005])
        if not self.trail or np.linalg.norm(p - self.trail[-1]) > 0.01:
            self.trail = (self.trail + [p])[-trail_len:]
        self.renderer.update_scene(self.data, camera=self.cam)
        scn = self.renderer.scene
        for a, b in zip(self.trail, self.trail[1:]):
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.eye(3).ravel(), np.array([1.0, 0.55, 0.1, 0.9], np.float32))
            mj.mjv_connector(g, mj.mjtGeom.mjGEOM_CAPSULE, 0.012, a, b)
            scn.ngeom += 1
        return self.renderer.render()[:, :, ::-1]  # RGB -> BGR

    def close(self):
        self.renderer.close()


def _header(img, title: str, status: str | None, status_ok: bool):
    import cv2

    cv2.rectangle(img, (0, 0), (img.shape[1], HEADER_PX), (0, 0, 0), -1)
    cv2.putText(img, title, (12, 31), cv2.FONT_HERSHEY_DUPLEX, 0.95, (255, 255, 255), 1,
                cv2.LINE_AA)
    if status:
        color = (90, 210, 90) if status_ok else (60, 60, 240)
        (w, _), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(img, status, (img.shape[1] - w - 12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 1, cv2.LINE_AA)


def render_side_by_side(video: Path, tracks: list[Track], out: Path, *, panel_height: int = 960,
                   progress: bool = True) -> Path:
    """Write ``source | track 1 | track 2 ...`` (one row per video frame, the video's fps)."""
    import cv2

    from x2u.core.progress import bar

    from .sources import VideoFileSource

    src = VideoFileSource(Path(video))
    fps = src.fps
    vw, vh = src.cap.get(cv2.CAP_PROP_FRAME_WIDTH), src.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    body_h = _even(panel_height - HEADER_PX)
    src_w = _even(vw * body_h / vh)
    robot_w = _even(min(max(src_w, body_h * 9 / 16), body_h))  # portrait .. square
    n = min(len(t.qpos) for t in tracks)
    size = (src_w + robot_w * len(tracks), body_h + HEADER_PX)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {raw}")
    panels = [RobotPanel(robot_w, body_h) for _ in tracks]
    trail_len = int(TRAIL_S * fps)
    ratios = [t.summary.get("accepted_ratio") for t in tracks]
    pbar = bar(n, desc="render", unit="frame", enabled=progress)
    try:
        for vf in src.frames():
            i = vf.index
            if i >= n:
                break
            canvas = np.zeros((size[1], size[0], 3), np.uint8)
            canvas[HEADER_PX:, :src_w] = cv2.resize(vf.image_bgr, (src_w, body_h),
                                                    interpolation=cv2.INTER_AREA)
            _header(canvas[:, :src_w], "Source", f"{i / fps:6.2f}s", True)
            for k, (track, panel) in enumerate(zip(tracks, panels)):
                x0 = src_w + k * robot_w
                canvas[HEADER_PX:, x0:x0 + robot_w] = panel(track.qpos[i], trail_len)
                ok = bool(track.accepted[i])
                pct = f"  {ratios[k]:.0%}" if ratios[k] is not None else ""
                _header(canvas[:, x0:x0 + robot_w], LABEL.get(track.perception, track.perception),
                        ("tracking" if ok else "lost") + pct, ok)
                if k:
                    canvas[:, x0:x0 + 2] = 40
            writer.write(canvas)
            pbar.update()
    finally:
        pbar.close()
        writer.release()
        src.close()
        for p in panels:
            p.close()
    return _h264(raw, out)


def _h264(raw: Path, out: Path) -> Path:
    """Re-encode OpenCV's mp4v as H.264 (plays in browsers / chat apps) when ffmpeg exists."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        print(f"encoding H.264 -> {out}", file=sys.stderr)
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out)]
        if subprocess.run(cmd).returncode == 0:
            raw.unlink()
            return out
        print("ffmpeg failed; keeping the mp4v file", file=sys.stderr)
    raw.replace(out)
    return out


def default_output(video: Path, perceptions: list[str]) -> Path:
    from x2u.core.config import load_config

    return load_config().output_root / "videos" / f"{video.stem}_source_{'_'.join(perceptions)}.mp4"


def run_render(video: Path, perceptions: list[str], out: Path | None = None, *,
                panel_height: int = 960, **track_kw) -> dict:
    video = Path(video).expanduser()
    if not video.is_file():
        raise FileNotFoundError(video)
    if len(set(perceptions)) != len(perceptions):
        raise ValueError(f"duplicate perception in {perceptions}")
    out = Path(out) if out else default_output(video, perceptions)
    tracks = [track_video(video, p, **track_kw) for p in perceptions]
    render_side_by_side(video, tracks, out, panel_height=panel_height)
    summary = {"video": str(video), "output": str(out),
               "perception": {t.perception: t.summary for t in tracks}}
    if len(tracks) == 2:
        summary["difference"] = pairwise_difference(*tracks)
    return summary
