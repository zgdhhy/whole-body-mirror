"""Quaternion conventions. x2motion stores wxyz with w >= 0 everywhere (clip contract);
scipy and stock GMR use xyzw, so convert only through these helpers."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    return np.asarray(q)[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.asarray(q)[..., [1, 2, 3, 0]]


def canonical_wxyz(q: np.ndarray) -> np.ndarray:
    """Unit quaternion(s), wxyz, sign flipped so w >= 0."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    sign = np.where(q[..., :1] < 0, -1.0, 1.0)
    return q * sign


def rotation_from_wxyz(q: np.ndarray) -> Rotation:
    return Rotation.from_quat(wxyz_to_xyzw(q))


def wxyz_from_rotation(r: Rotation) -> np.ndarray:
    return canonical_wxyz(xyzw_to_wxyz(r.as_quat()))
