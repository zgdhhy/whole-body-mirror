"""x2u command line."""

from __future__ import annotations

import argparse
import collections
import json
import sys


def _cmd_ingest(args):
    from x2u.offline.stages import ingest

    rows = ingest(args.source)
    print(f"{len(rows)} {args.source} clips -> manifests/sources/{args.source}.jsonl")


def _cmd_run(args):
    from x2u.offline.stages import run

    only = set(args.clip) if args.clip else None
    try:
        res = run(args.collection, args.source, limit=args.limit, only=only, workers=args.workers)
    except KeyboardInterrupt:
        print(f"interrupted; finished clips saved to manifests/clips/{args.collection}.jsonl",
              file=sys.stderr)
        sys.exit(130)
    status = collections.Counter(r["status"] for r in res)
    print(f"done: {dict(status)} -> manifests/clips/{args.collection}.jsonl")
    for r in res:
        if r["status"] != "ok":
            print(f"  {r['clip_id']}: {r['error']}", file=sys.stderr)


def _cmd_report(args):
    from x2u.offline import qc
    from x2u.offline.build_set import select

    chosen, rejected = select(args.collection, qc.load_thresholds())
    print(f"{args.collection}: {len(chosen)} pass, {len(rejected)} rejected")
    reasons = collections.Counter(
        reason.split("=")[0] for r in rejected for reason in r["reasons"]
    )
    for reason, count in reasons.most_common():
        print(f"  {count:4d}  {reason}")
    if args.verbose:
        for r in rejected:
            print(f"  {r['clip_id']}: {'; '.join(r['reasons'])}")


def _cmd_build_set(args):
    from x2u.offline.build_set import build_set

    m = build_set(args.name, args.collection, dry_run=args.dry_run, allow_stale=args.allow_stale)
    where = "(dry run)" if args.dry_run else f"output/sets/{m['name']}-v{m['version']}"
    print(f"{m['name']}-v{m['version']}: {m['num_clips']} clips ({m['total_frames']} frames), "
          f"{m['num_rejected']} rejected {where}")


def _cmd_export(args):
    from x2u.offline.export import export_clips

    m = export_clips(args.collection, fraction=args.fraction, seed=args.seed, name=args.name)
    print(json.dumps(m, ensure_ascii=False, indent=1))


def _cmd_view(args):
    from x2u.offline.view import view_clips

    view_clips(args.paths, speed=args.speed, loop=args.loop)


def _cmd_validate(args):
    from x2u.core.motion import load_clip
    from x2u.core.robot import load_robot

    robot = load_robot()
    bad = 0
    for path in args.paths:
        try:
            load_clip(path, robot.joint_names)
        except Exception as exc:
            bad += 1
            print(f"FAIL {path}: {exc}")
    print(json.dumps({"checked": len(args.paths), "failed": bad}))
    sys.exit(1 if bad else 0)


def _live(args, source: str):
    from x2u.live.run import main_summary, run_live

    summary = run_live(source, args.perception, record=args.record, ros2=args.ros2,
                       preview=args.preview, pitch_down_deg=args.camera_pitch_deg,
                       max_frames=args.max_frames, allow_cpu=args.allow_cpu,
                       realtime=getattr(args, "realtime", False), show_camera=args.show_camera,
                       heading=args.heading, smoothing=args.smoothing,
                       root_translation=args.root_translation, camera_hfov_deg=args.camera_hfov_deg,
                       camera_calib=args.camera_calib)
    print(main_summary(summary))


def _cmd_video_retarget(args):
    _live(args, f"video:{args.video}")


def _cmd_camera_retarget(args):
    _live(args, f"webcam:{args.index}")


def _cmd_render(args):
    from x2u.live.render import run_render

    summary = run_render(args.video, args.perception, args.out, panel_height=args.panel_height,
                          pitch_down_deg=args.camera_pitch_deg, allow_cpu=args.allow_cpu,
                          heading=args.heading, smoothing=args.smoothing,
                          root_translation=args.root_translation,
                          camera_hfov_deg=args.camera_hfov_deg, camera_calib=args.camera_calib,
                          max_frames=args.max_frames)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------- argument groups


def _group(sub, name: str, help: str):
    """A module (`x2u <name> ...`); without a command it prints its own help."""
    g = sub.add_parser(name, help=help, description=help)
    g.set_defaults(func=lambda _args, g=g: g.print_help())
    return g.add_subparsers(title="commands", metavar="<command>")


def _tracking_args(s, *, heading: str, max_frames: bool = True, camera_calib: str = "off"):
    """Perception -> retargeting options shared by video and camera commands."""
    s.add_argument("--root-translation", action="store_true",
                   help="follow the person's horizontal movement (default: root xy = 0)")
    s.add_argument("--heading", choices=("start", "camera"), default=heading,
                   help="start: zero at the first pose; camera: facing the camera = robot forward "
                        f"(default {heading})")
    s.add_argument("--camera-pitch-deg", type=float, default=0.0, help="camera tilt down")
    s.add_argument("--camera-hfov-deg", type=float, default=70.0,
                   help="camera horizontal field of view; sets the metric scale of depth")
    s.add_argument("--camera-calib", default=camera_calib,
                   help="off | auto (calibration/camera/camera.yaml if present) | PATH: the site's camera calibration "
                        "(x2u.calib.ground); replaces --camera-pitch-deg / --camera-hfov-deg "
                        f"(default {camera_calib})")
    s.add_argument("--smoothing", choices=("auto", "on", "off"), default="auto",
                   help="keypoint low-pass; auto = PEAR only (MediaPipe filters its own landmarks)")
    if max_frames:
        s.add_argument("--max-frames", type=int, help="stop after N frames")
    s.add_argument("--allow-cpu", action="store_true", help="PEAR without CUDA (slow)")


def _session_args(s):
    """Outputs of a retargeting session (video or camera)."""
    s.add_argument("--perception", choices=("mediapipe", "pear"), default="mediapipe")
    s.add_argument("--record", action="store_true",
                   help="save the session as a clip -> output/live_sessions/")
    s.add_argument("--ros2", action="store_true", help="publish /x2u/reference_frame")
    s.add_argument("--preview", action="store_true", help="MuJoCo 3D viewer")
    s.add_argument("--show-camera", action="store_true", help="input image window (q quits)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="x2u", description=__doc__)
    p.set_defaults(func=lambda _args: p.print_help())
    sub = p.add_subparsers(title="modules", metavar="<module>")

    # ---- offline: BONES-SEED -> training set
    g = _group(sub, "offline", "offline dataset retargeting: BONES-SEED -> clips -> QC -> training set")

    s = g.add_parser("ingest", help="scan a human source dataset into its manifest")
    s.add_argument("--source", default="bones_seed")
    s.set_defaults(func=_cmd_ingest)

    s = g.add_parser("run", help="retarget -> convert -> qc (cached per clip)")
    s.add_argument("--source", default="bones_seed")
    s.add_argument("--collection", default="bones_gmr")
    s.add_argument("--limit", type=int, help="only the first N clips (N >= 1)")
    s.add_argument("--clip", action="append", help="only this clip id (repeatable; unknown ids are an error)")
    s.add_argument("--workers", type=int, help="parallel processes, >= 1 (~1 GB each; default min(8, CPUs-1))")
    s.set_defaults(func=_cmd_run)

    s = g.add_parser("report", help="QC summary of a clip collection")
    s.add_argument("--collection", default="bones_gmr")
    s.add_argument("-v", "--verbose", action="store_true", help="list every rejected clip")
    s.set_defaults(func=_cmd_report)

    s = g.add_parser("build-set", help="publish a versioned training set")
    s.add_argument("--name", default="bones_gmr")
    s.add_argument("--collection", default="bones_gmr")
    s.add_argument("--dry-run", action="store_true",
                   help="check and count (clip files included), write nothing")
    s.add_argument("--allow-stale", action="store_true",
                   help="pack clips retargeted with an older task definition (spec_digest) too")
    s.set_defaults(func=_cmd_build_set)

    s = g.add_parser("export", help="copy a random sample of clips as individual npz files to inspect")
    s.add_argument("--collection", default="bones_gmr")
    s.add_argument("--fraction", type=float, default=1 / 3, help="share of processed clips (default 1/3)")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--name", help="folder under output/samples (default <collection>-<date>-<pct>-seed<N>)")
    s.set_defaults(func=_cmd_export)

    # ---- video: a video file -> robot motion
    g = _group(sub, "video", "video retargeting: video file -> MediaPipe|PEAR -> GMR")

    s = g.add_parser("retarget", help="retarget a video (50 Hz frames; record / ROS2 / preview)")
    s.add_argument("video", help="input video file")
    _session_args(s)
    s.add_argument("--realtime", action="store_true",
                   help="play at the video's frame rate with wall-clock stamps (like a camera)")
    _tracking_args(s, heading="start")
    s.set_defaults(func=_cmd_video_retarget)

    s = g.add_parser("render", help="mp4 of the source video next to the retargeted robot "
                                    "(one robot panel per --perception)")
    s.add_argument("video", help="input video file")
    s.add_argument("--perception", nargs="+", choices=("mediapipe", "pear"),
                   default=["mediapipe", "pear"], help="robot panels, left to right")
    s.add_argument("--out", help="output mp4 (default output/videos/<stem>_source_<models>.mp4)")
    s.add_argument("--panel-height", type=int, default=960, help="output height in pixels")
    _tracking_args(s, heading="camera")
    s.set_defaults(func=_cmd_render)

    # ---- camera: real time
    g = _group(sub, "camera", "real-time camera retargeting: webcam -> MediaPipe|PEAR -> GMR -> 50 Hz")

    s = g.add_parser("retarget", help="retarget the live camera (Ctrl+C stops)")
    s.add_argument("--index", type=int, default=0, help="webcam device index (/dev/videoN)")
    _session_args(s)
    _tracking_args(s, heading="start", camera_calib="auto")
    s.set_defaults(func=_cmd_camera_retarget)

    # ---- clip: npz files from any line
    g = _group(sub, "clip", "clip npz files (training clips, recordings, samples)")

    s = g.add_parser("view", help="play clip npz files (or folders of them) in the MuJoCo viewer")
    s.add_argument("paths", nargs="+")
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--loop", action="store_true", help="start over after the last clip")
    s.set_defaults(func=_cmd_view)

    s = g.add_parser("validate", help="check clip npz files against the contract")
    s.add_argument("paths", nargs="+")
    s.set_defaults(func=_cmd_validate)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
