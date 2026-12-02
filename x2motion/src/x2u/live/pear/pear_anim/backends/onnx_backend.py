"""ONNX backend: in-process, torch-free.

This is the intended shipping backend. It runs inside the node's own Python
3.10 interpreter and depends only on onnxruntime + numpy + opencv, none of
which need to be compiled against a particular torch version -- which is the
whole reason it exists.

All four stages run here:

    YOLOX          models/onnx/yolox_x_640_bs1.onnx              [1,3,640,640] -> [1,8400,85]
    PEAR param net models/onnx/pear_parameter_network_bs1.onnx   [1,3,256,256] -> 8 outputs
    6D -> rotmat   numpy_ops.decode_outputs                      pure numpy
    EHM -> joints  models/onnx/ehm_v2_bs1.onnx                   14 inputs -> [1,145,3]

`available()` reports False if any model or onnxruntime is missing, so the node
falls back to the torch backend rather than half-running.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .base import Backend, JobRequest, JobResult

PKG = Path(os.environ.get(
    "PEAR_PKG", "/media/granger/FA5A9B795A9B30FD/ADuck/handoff_runtime_yolox_pear"))
ONNX_DIR = PKG / "models/onnx"

YOLOX_ONNX = ONNX_DIR / "yolox_x_640_bs1.onnx"
PEAR_ONNX = ONNX_DIR / "pear_parameter_network_bs1.onnx"
EHM_ONNX = ONNX_DIR / "ehm_v2_bs1.onnx"

# The contract handed to whoever exports EHM. Kept here, next to the consumer,
# so a mismatch shows up as a diff in this file rather than as a shape error at
# runtime. All float32, batch 1.
EHM_INPUTS: dict[str, tuple[int, ...]] = {
    "global_orient":    (1, 1, 3, 3),
    "body_pose":        (1, 21, 3, 3),
    "left_hand_pose":   (1, 15, 3, 3),
    "right_hand_pose":  (1, 15, 3, 3),
    "betas":            (1, 200),
    "expression":       (1, 50),
    "hand_scale":       (1, 3),
    "head_scale":       (1, 3),
    "flame_pose":       (1, 3),
    "flame_jaw_pose":   (1, 3),
    "flame_eye_pose":   (1, 6),
    "flame_eyelid":     (1, 2),
    "flame_shape":      (1, 300),
    "flame_expression": (1, 50),
}
CV2_MIN, CV2_MAX = (4, 9), (4, 13)

EHM_OUTPUT = ("joints", (1, 145, 3))


def _providers() -> list[str]:
    """CUDA when onnxruntime-gpu is installed and a CUDA device is visible,
    else CPU. Never silently half-and-half: the list is recorded in timing.json
    so a slow run can be traced to the provider rather than guessed at.

    `preload_dlls()` is not optional on this machine. onnxruntime-gpu's wheel
    links CUDA 12 (libcublas.so.12, libcudnn.so.9) and pulls its own
    nvidia-*-cu12 wheels into the venv, but the system already carries a CUDA 13
    set from an unrelated torch install. Without the explicit preload the
    dynamic loader can reach the cu13 copies first and CUDAExecutionProvider
    silently drops out of get_available_providers() -- which looks exactly like
    "no GPU here" and lands us back on the CPU provider at 388 ms/frame.
    """
    import onnxruntime as ort
    if hasattr(ort, "preload_dlls"):
        # PEAR_CUDA_LIB_DIR: colon-separated dirs holding CUDA 12 / cuDNN 9
        # .so files, for machines where the nvidia-*-cu12 wheels are not
        # installed in this venv. preload_dlls() takes ONE directory, so each
        # entry gets its own call -- it is a ctypes load by soname, so the
        # calls are additive and a directory that has nothing is a no-op.
        # Unset (the normal case) means the default search: nvidia site
        # packages, then the loader's own paths.
        dirs = [d for d in os.environ.get("PEAR_CUDA_LIB_DIR", "").split(":") if d]
        for d in (dirs or [None]):
            try:
                ort.preload_dlls(directory=d)
            except Exception:
                pass  # CPU-only install, or a stale path: not an error.
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" not in avail:
        return ["CPUExecutionProvider"]
    # use_tf32=0 is mandatory, not a tuning knob. The CUDA EP defaults it ON,
    # which lets cuBLAS drop conv/GEMM inputs to 10-bit mantissas. Measured on
    # this clip: the YOLOX bbox moves 0.078 px with TF32 on vs 0.000336 px with
    # it off -- the first is past the 0.05 px crop fork line, so every
    # downstream npz stops being comparable to the torch baseline and
    # compare_runs.py correctly refuses the run. The same 0.08 px was measured
    # on the torch side (see repro/README.md "TF32 必须保持关闭"); it is a
    # property of TF32, not of any one runtime. ~2x faster and useless to us.
    return [("CUDAExecutionProvider", {"use_tf32": 0}), "CPUExecutionProvider"]


class OnnxBackend:
    name = "onnx"

    def available(self) -> tuple[bool, str]:
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False, "onnxruntime not installed"
        missing = [p.name for p in (YOLOX_ONNX, PEAR_ONNX, EHM_ONNX) if not p.exists()]
        if missing:
            return False, "missing ONNX model(s): " + ", ".join(missing)

        # cv2 4.13 changed interpolation: the 640 letterbox and the 256 crop
        # both move by up to 25/255, which shifts the bbox 0.14 px -- past the
        # 0.05 px fork line, so every downstream number becomes incomparable
        # to the torch baseline. Nothing raises; the run just quietly means
        # something else. Refuse instead, and say which version is loaded.
        # See requirements-notorch.txt for the bisection.
        import cv2
        ver = tuple(int(x) for x in cv2.__version__.split(".")[:2])
        if not (CV2_MIN <= ver < CV2_MAX):
            return False, (f"cv2 {cv2.__version__} outside the verified range "
                           f"{'.'.join(map(str, CV2_MIN))} <= v < {'.'.join(map(str, CV2_MAX))}"
                           " (bbox would shift past the crop fork line)")
        return True, "ready"

    def run(self, req: JobRequest) -> JobResult:
        ok, reason = self.available()
        if not ok:
            return JobResult(False, f"onnx backend unavailable: {reason}")

        import cv2
        import numpy as np
        import onnxruntime as ort

        from ..numpy_ops import (crop_bbox, decode_outputs, yolox_postprocess,
                                 yolox_preprocess)
        from ..render import probe_fps, probe_pts_ns, render

        t0 = time.perf_counter()
        req.output_dir.mkdir(parents=True, exist_ok=True)
        providers = _providers()
        det = ort.InferenceSession(str(YOLOX_ONNX), providers=providers)
        par = ort.InferenceSession(str(PEAR_ONNX), providers=providers)
        ehm = ort.InferenceSession(str(EHM_ONNX), providers=providers)
        par_names = [o.name for o in par.get_outputs()]
        ehm_names = [i.name for i in ehm.get_inputs()]

        cap = cv2.VideoCapture(str(req.video))
        if not cap.isOpened():
            return JobResult(False, f"cannot open video: {req.video}")
        fps = probe_fps(req.video)
        pts = probe_pts_ns(req.video)

        records, joints = [], []
        raw_l: dict[str, list] = {}
        dec_l: dict[str, list] = {}
        bbox = None
        interval = req.detector_interval or 5
        idx = 0
        misses = 0
        while True:
            got, frame = cap.read()
            if not got:
                break
            if req.max_frames and idx >= req.max_frames:
                break
            if bbox is None or idx % interval == 0:
                x, ratio = yolox_preprocess(frame)
                out = det.run(None, {det.get_inputs()[0].name: x})[0]
                b, _score, _n = yolox_postprocess(out, ratio, frame.shape[:2])
                if b is None:
                    # Same degradation as the torch backend: hold the last box,
                    # or fall back to the whole frame on the very first miss.
                    misses += 1
                    b = bbox or [0.0, 0.0, float(frame.shape[1]), float(frame.shape[0])]
                bbox = b

            patch = crop_bbox(frame, bbox)
            t_net = time.perf_counter()
            vals = par.run(None, {par.get_inputs()[0].name: patch})
            net_ms = (time.perf_counter() - t_net) * 1000
            raw = {n: v for n, v in zip(par_names, vals)}
            dec = decode_outputs(raw)

            t_ehm = time.perf_counter()
            j = ehm.run(None, {n: dec[n].astype(np.float32) for n in ehm_names})[0][0]
            ehm_ms = (time.perf_counter() - t_ehm) * 1000

            joints.append(j)
            for k, v in raw.items():
                raw_l.setdefault(k, []).append(v[0])
            for k, v in dec.items():
                dec_l.setdefault(k, []).append(v[0])
            ts = pts[idx] if idx < len(pts) else round(idx * 1e9 / fps)
            records.append({"frame_id": idx, "timestamp_ns": ts, "person_id": 0,
                            "bbox": list(bbox), "detector_ran": idx % interval == 0,
                            "net_ms": net_ms, "ehm_ms": ehm_ms})
            idx += 1
            if idx % 25 == 0:
                print(f"  infer {idx} net {net_ms:.1f} ms ehm {ehm_ms:.1f} ms",
                      flush=True)
        cap.release()
        # No decoded frames are kept: render() re-reads the video, as
        # pear_preview.py does, so RAM stays flat in clip length.
        if not joints:
            return JobResult(False, "no frames decoded")

        all_joints = np.stack(joints)
        np.savez_compressed(req.output_dir / "pear_raw_outputs.npz",
                            **{k: np.stack(v) for k, v in raw_l.items()})
        np.savez_compressed(req.output_dir / "pear_decoded_outputs.npz",
                            **{k: np.stack(v) for k, v in dec_l.items()})
        np.savez_compressed(req.output_dir / "pear_ehm_joints.npz", joints=all_joints)
        (req.output_dir / "frame_records.json").write_text(json.dumps(
            {"frame_count": idx, "meta": {"backend": "onnx", "fit": req.fit,
             "fps": fps, "detector_interval": interval, "detector_misses": misses},
             "records": records}, ensure_ascii=False, indent=2))

        preview = render(req.video, req.output_dir, records, all_joints, fps, req.fit)
        elapsed = time.perf_counter() - t0
        (req.output_dir / "timing.json").write_text(json.dumps({
            # Names only: _providers() returns ("CUDAExecutionProvider", {...})
            # for the CUDA case, and a tuple in timing.json breaks every reader
            # that treats the entries as strings (compare_runs.py does).
            # Options are reported separately so a run stays self-describing.
            "backend": "onnx",
            "providers": [q[0] if isinstance(q, tuple) else q for q in providers],
            "provider_options": {q[0]: q[1] for q in providers if isinstance(q, tuple)},
            "frames": idx,
            "mean_net_ms": float(np.mean([r["net_ms"] for r in records])),
            "mean_ehm_ms": float(np.mean([r["ehm_ms"] for r in records])),
            "elapsed_s": elapsed}, indent=2))
        return JobResult(True, "ok", preview_path=str(preview),
                         joints_path=str(req.output_dir / "pear_ehm_joints.npz"),
                         frames=idx, elapsed_s=elapsed)
