"""Quaternion helpers on numpy arrays. Quaternions are (w, x, y, z), as in MuJoCo."""

from __future__ import annotations

import math

import numpy as np

GRAVITY_DIR = np.array([0.0, 0.0, -1.0])


def normalize(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by q."""
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_apply_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate v by q^-1 (world -> body frame)."""
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def yaw_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    out = np.zeros(q.shape, dtype=np.result_type(q, np.float64))
    out[..., 0] = np.cos(yaw / 2)
    out[..., 3] = np.sin(yaw / 2)
    return out


# Single quaternions (the live show's per-frame math).


def yaw_of(q) -> float:
    """Heading (rad) of one quaternion."""
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def quat_from_rotvec(rv) -> np.ndarray:
    a = float(np.linalg.norm(rv))
    return np.array([1.0, 0, 0, 0]) if a < 1e-12 else np.concatenate([[math.cos(a / 2)], math.sin(a / 2) * rv / a])


def rotvec(q) -> np.ndarray:
    """Rotation vector of one unit quaternion."""
    q = q if q[0] >= 0 else -q
    n = float(np.linalg.norm(q[1:]))
    return np.zeros(3) if n < 1e-12 else q[1:] / n * 2 * math.atan2(n, q[0])


def quat_rotate(q, v) -> np.ndarray:
    """v rotated by one quaternion as q v q* (quat_apply's arithmetic differs in the last bits)."""
    return quat_mul(quat_mul(q, np.concatenate([[0.0], v])), quat_conj(q))[1:]


def slerp_one(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Slerp between two quaternions (``slerp`` is row-wise)."""
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        q = a + t * (b - a)
    else:
        th = math.acos(min(d, 1.0))
        q = (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)
    return q / np.linalg.norm(q)


def projected_gravity(q: np.ndarray) -> np.ndarray:
    return quat_apply_inverse(q, np.broadcast_to(GRAVITY_DIR, q.shape[:-1] + (3,)))


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    m = np.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        axis=-1,
    )
    return m.reshape(q.shape[:-1] + (3, 3))


def quat_error_magnitude(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Rotation angle (rad) between q1 and q2."""
    d = quat_mul(q1, quat_conj(q2))
    return 2.0 * np.arctan2(np.linalg.norm(d[..., 1:], axis=-1), np.abs(d[..., 0]))


def slerp(q0: np.ndarray, q1: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Row-wise slerp between (N,4) quaternions with weights t (N,)."""
    dot = np.sum(q0 * q1, axis=-1)
    q1 = np.where(dot[:, None] < 0, -q1, q1)
    dot = np.abs(dot)
    t = t[:, None]
    lin = dot > 0.9995
    theta = np.arccos(np.clip(dot, -1.0, 1.0))[:, None]
    s = np.sin(theta)
    s = np.where(s < 1e-9, 1.0, s)
    out = np.where(lin[:, None], (1 - t) * q0 + t * q1, (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / s)
    return normalize(out)


def quat_to_angvel_world(q: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity of a (T,4) quaternion sequence by central differences."""
    q = q.copy()
    for i in range(1, len(q)):  # make the sequence sign-continuous
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    dq = np.gradient(q, dt, axis=0)
    w = 2.0 * quat_mul(dq, quat_conj(q))  # world-frame angular velocity as a pure quaternion
    return w[:, 1:]
