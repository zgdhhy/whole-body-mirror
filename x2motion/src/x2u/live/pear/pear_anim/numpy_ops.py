"""Torch-free reimplementation of the pre/post-processing around the models.

`crop_bbox` and `decode_outputs` are transcribed verbatim from
`$PEAR_PKG/src/runtime/portable_common.py`. They were already pure
numpy/OpenCV there -- only the module's torch import stood between them and a
torch-free process. Do not "clean up" the arithmetic: the ONNX backend is
accepted against the torch backend at the 0.05 mm level, and crop_bbox in
particular sits on a fixed-point resampling grid where a reordered expression
can flip an interpolation weight and move a joint by ~0.8 mm.

`yolox_postprocess` replicates `yolox.utils.boxes.postprocess(..., 80,
conf_thre=0.01, nms_thre=0.65, class_agnostic=True)` followed by the top-person
selection in pear_preview.yolox_detect.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

YOLOX_SIZE = 640
YOLOX_PAD = 114
CONF_THRE = 0.01
NMS_THRE = 0.65
NUM_CLASSES = 80


def crop_bbox(image: np.ndarray, bbox_xyxy: Sequence[float], target: int = 256) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(float, bbox_xyxy)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * 1.25
    src = np.float32([[cx - side / 2, cy - side / 2], [cx + side / 2, cy - side / 2],
                      [cx - side / 2, cy + side / 2]])
    dst = np.float32([[0, 0], [target - 1, 0], [0, target - 1]])
    affine = cv2.getAffineTransform(src, dst)
    patch = cv2.warpAffine(image, affine, (target, target), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return np.ascontiguousarray(patch.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def decode_outputs(outputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    pose = np.asarray(outputs["smplx_pose_raw"])
    x = pose.reshape(*pose.shape[:-1], -1, 2, 3).astype(np.float64)
    a1, a2 = x[..., 0, :], x[..., 1, :]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12)
    b2r = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2r / np.maximum(np.linalg.norm(b2r, axis=-1, keepdims=True), 1e-12)
    b3 = np.cross(b1, b2)
    rot = np.stack((b1, b2, b3), axis=-1).astype(np.float32)
    scale = np.asarray(outputs["smplx_scale"])
    flame = np.asarray(outputs["flame_pose"])
    return {
        "global_orient": rot[:, 0:1], "body_pose": rot[:, 1:22],
        "left_hand_pose": rot[:, 22:37], "right_hand_pose": rot[:, 37:52],
        "betas": np.asarray(outputs["smplx_shape"]),
        "expression": np.asarray(outputs["smplx_expression"]),
        "hand_scale": scale[:, :3], "head_scale": scale[:, 3:],
        "flame_eye_pose": flame[:, :6], "flame_pose": flame[:, 6:9],
        "flame_jaw_pose": flame[:, 9:12], "flame_eyelid": flame[:, 12:14],
        "flame_shape": np.asarray(outputs["flame_shape"]),
        "flame_expression": np.asarray(outputs["flame_expression"]),
    }


def yolox_preprocess(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """Letterbox to 640x640 on a 114-grey canvas, top-left anchored (no centring)."""
    h, w = frame.shape[:2]
    ratio = min(YOLOX_SIZE / h, YOLOX_SIZE / w)
    rw, rh = int(w * ratio), int(h * ratio)
    padded = np.full((YOLOX_SIZE, YOLOX_SIZE, 3), YOLOX_PAD, np.uint8)
    padded[:rh, :rw] = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_LINEAR)
    x = np.ascontiguousarray(padded.transpose(2, 0, 1)[None].astype(np.float32))
    return x, ratio


def _nms(boxes: np.ndarray, scores: np.ndarray, thr: float) -> list[int]:
    """Greedy IoU NMS, matching torchvision.ops.nms ordering (descending score)."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= thr]
    return keep


_GRID_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def yolox_decode_grid(size: int = 640, strides=(8, 16, 32)):
    """Grid/stride tables for YOLOX head decoding, cached per input size.

    The exported ONNX has `decode_in_inference` OFF, so its [1,8400,85] is raw
    per-anchor offsets, not pixels -- the torch path gets this step for free
    inside YOLOXHead.forward. Skipping it does not crash: it yields plausible
    tiny boxes near the origin, which is exactly the kind of silent wrong that
    only a bbox comparison against the torch path catches. Verbatim from
    src/yolox/yolox/models/yolo_head.py:236-251.
    """
    if size not in _GRID_CACHE:
        grids, strd = [], []
        for stride in strides:
            hs = ws = size // stride
            yv, xv = np.meshgrid(np.arange(hs), np.arange(ws), indexing="ij")
            grid = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(grid)
            strd.append(np.full((1, grid.shape[1], 1), stride))
        _GRID_CACHE[size] = (np.concatenate(grids, 1).astype(np.float32),
                             np.concatenate(strd, 1).astype(np.float32))
    return _GRID_CACHE[size]


def yolox_postprocess(pred: np.ndarray, ratio: float, shape: tuple[int, int]):
    """[1,8400,85] -> (bbox_xyxy in source pixels, score, n_person) or (None, None, 0)."""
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
    if not mask.any():
        return None, None, 0
    boxes, obj, class_conf, class_pred = boxes[mask], obj[mask], class_conf[mask], class_pred[mask]

    keep = _nms(boxes, obj * class_conf, NMS_THRE)
    boxes, obj, class_conf, class_pred = boxes[keep], obj[keep], class_conf[keep], class_pred[keep]

    person = class_pred == 0
    if not person.any():
        return None, None, 0
    boxes, scores = boxes[person], (obj * class_conf)[person]
    order = np.argsort(-scores)
    boxes, scores = boxes[order], scores[order]

    h, w = shape
    bbox = boxes[0] / ratio
    bbox[[0, 2]] = np.clip(bbox[[0, 2]], 0, w)
    bbox[[1, 3]] = np.clip(bbox[[1, 3]], 0, h)
    return bbox.tolist(), float(scores[0]), int(len(boxes))
