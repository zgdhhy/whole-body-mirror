"""PEAR (YOLOX -> PEAR parameter network -> neutral SMPL-X FK) -> canonical keypoint frame in
the SMPL-X convention of adapters/smplx.json. Ported from AgibotX2-Retargeter
retarget/pear_camera_pose.py; the limb rebuild moved to the shared LimbRebuild.

PEAR regresses pose on the same zero-beta skeleton every frame, so the keypoint frame is
pelvis-centred and its height comes from LimbRebuild. Where the person stands is a separate
output: PEAR's perspective camera head (ONNX ``camera_raw``, which the upstream ports never
decoded) gives the pelvis in the camera frame, see ``pear_root_camera``.

Two hooks on StreamingPear (its injected callables; the vendored code is untouched):
``_decode_outputs`` is wrapped to keep ``camera_raw``, and ``_yolox_postprocess`` is replaced by
a tracked person pick so a mirror reflection or a bystander that outscores the user does not
take over the pose (seen on 1.9% of frames of a dance video shot in front of a mirror).
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .camera_calib import CameraCalib, Pinhole

SMPLX_JOINTS = {
    "pelvis": 0, "left_hip": 1, "right_hip": 2, "left_knee": 4, "right_knee": 5,
    "left_ankle": 7, "right_ankle": 8, "spine3": 9, "left_shoulder": 16, "right_shoulder": 17,
    "left_elbow": 18, "right_elbow": 19, "left_wrist": 20, "right_wrist": 21,
}
# YOLOX runs at CONF_THRE=0.01 so a hit alone is almost always true; an empty room has scored
# 0.06 with two "people".
DEFAULT_MIN_SCORE = 0.5
DEFAULT_HFOV_DEG = 70.0

# PEAR camera head (Pixel-Talk/PEAR models/smplx/smplx_head.py): cam = cam_decoder(token) +
# [0, 0, 1.5]; translation [tx, ty, 24 / s]; R = diag(-1, -1, 1); NDC focal 24 on the crop.
CAM_BIAS_S = 1.5
CAM_FOCAL_NDC = 24.0
CROP_EXPAND = 1.25  # numpy_ops.crop_bbox: square side = 1.25 * max(w, h)


def pear_root_camera(camera_raw, bbox_xyxy, pelvis_model, image_wh, camera):
    """Pelvis in the full camera frame (OpenCV, metres) from PEAR's crop camera, or None.

    The crop camera has focal 12 * side px (NDC 24 over a half-width of side/2) and looks
    through the bbox centre; re-projecting with the real focal at equal apparent size gives
    Z = Pz * f / (12 * side) and X, Y from the pelvis pixel (CLIFF-style crop -> full).
    ``camera``: a camera model (camera_calib.CameraCalib / Pinhole), or a focal length in px
    (principal point at the image centre, no distortion)."""
    c = np.asarray(camera_raw, float)
    s = c[2] + CAM_BIAS_S
    if not np.isfinite(c).all() or s <= 1e-3:
        return None
    j = np.asarray(pelvis_model, float)
    pc = np.array([-j[0] + c[0], -j[1] + c[1], j[2] + CAM_FOCAL_NDC / s])
    if pc[2] <= 1e-3:
        return None
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * CROP_EXPAND
    u = cx - CAM_FOCAL_NDC * pc[0] / pc[2] * side / 2
    v = cy - CAM_FOCAL_NDC * pc[1] / pc[2] * side / 2
    w, h = image_wh
    if isinstance(camera, Pinhole):
        camera = camera.K_for(image_wh)[0, 0]  # bit-identical to the pre-calibration arithmetic
    if hasattr(camera, "normalise"):
        K = camera.K_for(image_wh)
        focal_px = (K[0, 0] + K[1, 1]) / 2
        z = pc[2] * focal_px / (CAM_FOCAL_NDC / 2 * side)
        x, y = camera.normalise([[u, v]], image_wh)[0]
        return np.array([x * z, y * z, z])
    focal_px = float(camera)
    z = pc[2] * focal_px / (CAM_FOCAL_NDC / 2 * side)
    return np.array([(u - w / 2) * z / focal_px, (v - h / 2) * z / focal_px, z])


def crop_ray_rotation(bbox_xyxy, image_wh, camera) -> np.ndarray:
    """The rotation (3, 3) from PEAR's crop camera to the full camera: the crop camera looks through the bbox
    centre, so PEAR's global orient is the person seen from that ray (CLIFF). Without it a person off the optical
    axis leans by the ray's angle: 12 deg at the median of a 99 deg lens' clip, the person leaning towards the
    camera's centre. ``camera``: a camera_calib model with ``rays``."""
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    d = camera.rays([[(x1 + x2) / 2, (y1 + y2) / 2]], image_wh)[0]
    d = d / np.linalg.norm(d)
    axis = np.cross([0.0, 0.0, 1.0], d)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return np.eye(3)
    return Rotation.from_rotvec(axis / s * np.arctan2(s, d[2])).as_matrix()


def numpy_ops():
    """The vendored pear_anim.numpy_ops, imported the way StreamingPear does (top-level name)."""
    import sys

    from .pear.streaming_backend import pear_src

    src = str(pear_src())
    if src not in sys.path:
        sys.path.insert(0, src)
    from pear_anim import numpy_ops as ops

    return ops


def person_boxes(pred: np.ndarray, ratio: float, shape: tuple[int, int]):
    """All person boxes (xyxy, source pixels) and scores, best first: numpy_ops.yolox_postprocess
    without its top-1 cut (same arithmetic, so boxes[0] is exactly what it would return)."""
    ops = numpy_ops()
    CONF_THRE, NMS_THRE, NUM_CLASSES = ops.CONF_THRE, ops.NMS_THRE, ops.NUM_CLASSES
    _nms, yolox_decode_grid = ops._nms, ops.yolox_decode_grid

    p = pred[0].astype(np.float32).copy()
    grids, strides = yolox_decode_grid()
    p[:, :2] = (p[:, :2] + grids[0]) * strides[0]
    p[:, 2:4] = np.exp(p[:, 2:4]) * strides[0]
    boxes = np.empty((p.shape[0], 4), np.float32)
    boxes[:, 0] = p[:, 0] - p[:, 2] / 2
    boxes[:, 1] = p[:, 1] - p[:, 3] / 2
    boxes[:, 2] = p[:, 0] + p[:, 2] / 2
    boxes[:, 3] = p[:, 1] + p[:, 3] / 2
    cls = p[:, 5:5 + NUM_CLASSES]
    class_pred = cls.argmax(1)
    class_conf = cls[np.arange(cls.shape[0]), class_pred]
    obj = p[:, 4]
    mask = obj * class_conf >= CONF_THRE
    empty = np.zeros((0, 4), np.float32), np.zeros(0, np.float32)
    if not mask.any():
        return empty
    boxes, obj, class_conf, class_pred = boxes[mask], obj[mask], class_conf[mask], class_pred[mask]
    keep = _nms(boxes, obj * class_conf, NMS_THRE)
    boxes, obj, class_conf, class_pred = boxes[keep], obj[keep], class_conf[keep], class_pred[keep]
    person = class_pred == 0
    if not person.any():
        return empty
    boxes, scores = boxes[person], (obj * class_conf)[person]
    order = np.argsort(-scores)
    boxes, scores = boxes[order] / ratio, scores[order]
    h, w = shape
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)
    return boxes, scores


def _iou(boxes: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1 = np.maximum(boxes[:, 0], box[0])
    y1 = np.maximum(boxes[:, 1], box[1])
    x2 = np.minimum(boxes[:, 2], box[2])
    y2 = np.minimum(boxes[:, 3], box[3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + (box[2] - box[0]) * (box[3] - box[1]) - inter, 1e-9)


class TrackedPersonPick:
    """Drop-in for yolox_postprocess: keep the person overlapping the last pick; the top-scoring
    person is (re)acquired only at start or after ``reacquire_after`` detections without it.
    Returning a miss makes StreamingPear keep its last box and report no hit (frame dropped).

    With a standing ``zone`` (x2u.zone.tracker.ZoneTracker) every detection's boxes feed it, and
    (re)acquiring looks only between its two crop_x lines, the person it locked first, else the
    top-scoring one there; while ``zone.lead`` (the show is between rounds) the pick follows the
    zone's locked person, so a round starts on the right one."""

    def __init__(self, boxes_fn=person_boxes, min_iou: float = 0.3, reacquire_after: int = 10, zone=None):
        self.boxes_fn = boxes_fn
        self.min_iou = min_iou
        self.reacquire_after = reacquire_after
        self.zone = zone
        self.previous: np.ndarray | None = None
        self.missed = 0

    def __call__(self, pred, ratio, shape):
        boxes, scores = self.boxes_fn(pred, ratio, shape)
        zone, wh = self.zone, (shape[1], shape[0])
        locked = None
        if zone is not None:
            zone.refresh(boxes, scores, wh)
            locked = zone.locked_box(wh)
            if locked is not None and zone.lead:
                self.previous, self.missed = locked, 0
        if len(boxes) == 0:
            self.missed += 1
            return None, None, 0
        pick = 0
        if self.previous is not None and self.missed < self.reacquire_after:
            iou = _iou(boxes, self.previous)
            pick = int(np.argmax(iou))
            if iou[pick] < self.min_iou:
                self.missed += 1
                return None, None, 0
        elif zone is not None:
            pick = self._acquire(boxes, locked, wh)
            if pick is None:
                self.missed += 1
                return None, None, 0
        self.previous, self.missed = boxes[pick].copy(), 0
        return boxes[pick].tolist(), float(scores[pick]), int(len(boxes))

    def _acquire(self, boxes: np.ndarray, locked, wh) -> int | None:
        band = np.flatnonzero(self.zone.in_band(boxes, wh))
        if len(band) == 0:
            return None
        if locked is not None:
            iou = _iou(boxes[band], locked)
            if iou.max() >= self.min_iou:
                return int(band[int(np.argmax(iou))])
        return int(band[0])  # boxes are best first


class PearPose:
    name = "pear"

    def __init__(self, bundle: Path, *, min_score: float = DEFAULT_MIN_SCORE,
                 detector_interval: int = 3, allow_cpu: bool = False, pitch_down_deg: float = 0.0,
                 hfov_deg: float = DEFAULT_HFOV_DEG, camera=None, crop_ray: bool | None = None,
                 roll_deg: float = 0.0):
        """``camera``: the camera model (camera_calib.load_camera); None: the assumed ``Pinhole`` of
        ``hfov_deg`` pitched by ``pitch_down_deg`` and rolled by ``roll_deg``. ``crop_ray``: turn the pose from the crop
        camera to the full one (``crop_ray_rotation``); None: with a calibration only (the assumed pinhole keeps the
        old frame)."""
        onnx = Path(bundle) / "models/onnx"
        missing = [n for n in ("yolox_x_640_bs1.onnx", "pear_parameter_network_bs1.onnx")
                   if not (onnx / n).is_file()]
        if missing:
            raise RuntimeError(f"PEAR ONNX weights missing in {onnx}: {missing}")
        os.environ["PEAR_PKG"] = str(bundle)  # read by pear_anim at import time
        from .pear.streaming_backend import POSE_NEUTRAL_FK, StreamingPear

        self.pear = StreamingPear(detector_interval=detector_interval,
                                  require_cuda=not allow_cpu, pose_backend=POSE_NEUTRAL_FK)
        self.parents = np.asarray(self.pear.fk.parents[:22])
        self.min_score = min_score
        self.camera = camera if camera is not None else Pinhole(hfov_deg, pitch_down_deg, roll_deg)
        self.to_world = self.camera.to_world
        self.crop_ray = isinstance(self.camera, CameraCalib) if crop_ray is None else crop_ray
        self.last_timing: dict = {}
        self.root_cam: np.ndarray | None = None  # pelvis in the camera frame, last frame
        self.last_obs: dict | None = None
        self._camera_raw: np.ndarray | None = None
        decode = self.pear._decode_outputs

        def decode_keeping_camera(raw):
            self._camera_raw = np.asarray(raw["camera_raw"])[0].astype(np.float64)
            return decode(raw)

        self.pear._decode_outputs = decode_keeping_camera
        self.pear._yolox_postprocess = TrackedPersonPick()

    @property
    def zone(self):
        return self.pear._yolox_postprocess.zone

    def attach_zone(self, zone) -> None:
        """Feed a standing zone (x2u.zone.tracker.ZoneTracker) and pick people with it (TrackedPersonPick)."""
        self.pear._yolox_postprocess.zone = zone

    def __call__(self, image_bgr: np.ndarray, stamp_s: float, dt: float):
        self.root_cam = None
        self.last_obs = None
        if self.zone is not None:
            self.zone.frame(stamp_s)
        obs = self.pear.infer(image_bgr)
        self.last_timing = {k: obs[k] for k in ("detector_ms", "net_ms", "ehm_ms")}
        if not obs["detector_hit"] or obs["detector_score"] < self.min_score:
            return None
        dec = obs["decoded"]
        points = np.asarray(obs["joints"][:22], np.float64)
        local = np.concatenate((dec["global_orient"], dec["body_pose"])).astype(np.float64)
        if not (np.isfinite(points).all() and np.isfinite(local).all()):
            return None
        if not np.allclose(local @ local.transpose(0, 2, 1), np.eye(3), atol=1e-4) or np.any(
                np.linalg.det(local) <= 0):
            return None
        h, w = image_bgr.shape[:2]
        self.root_cam = pear_root_camera(self._camera_raw, obs["bbox"], points[0], (w, h), self.camera)
        # Camera-frame record for evaluation / calibration (eval/stage_a_perceive.py): the 22 body
        # joints relative to the pelvis in camera axes, the person box and the image size.
        self.last_obs = {"joints_cam": points - points[0], "bbox": np.asarray(obs["bbox"], float),
                         "score": float(obs["detector_score"]), "image_wh": (w, h)}
        to_world = self.to_world.as_matrix()
        if self.crop_ray:
            to_world = to_world @ crop_ray_rotation(obs["bbox"], (w, h), self.camera)
        rot = np.empty((22, 3, 3))
        rot[0] = to_world @ local[0]
        for j, p in enumerate(self.parents[1:], start=1):
            rot[j] = rot[p] @ local[j]
        points = (points - points[0]) @ to_world.T
        quats = Rotation.from_matrix(rot).as_quat(scalar_first=True)
        return {k: (points[j], quats[j]) for k, j in SMPLX_JOINTS.items()}

    def close(self):
        pass
