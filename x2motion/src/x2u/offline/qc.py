"""Per-clip QC metrics (ported from AgibotX2-Retargeter retarget_quality.py and the batch
pipeline's qc_checks) and threshold evaluation against config/qc.yaml."""

from __future__ import annotations

import mujoco
import numpy as np
import yaml

from x2u.core.config import CONFIG_DIR
from x2u.core.robot import X2Robot

QC_VERSION = 3  # 2: dwell against operating limits (ADR 0005); 3: per-joint dwell recorded

# Endpoint-aware rules for the asymmetric X2 arms: a straight elbow and shoulder-roll stops
# occur in valid poses; deep flexion and sustained shoulder pitch/yaw/waist stops indicate an
# unreachable target or a bad IK branch.
ENFORCED_LIMIT_ENDPOINTS = {
    "waist_yaw_joint": ("lower", "upper"),
    "waist_pitch_joint": ("lower", "upper"),
    "waist_roll_joint": ("lower", "upper"),
    "left_shoulder_pitch_joint": ("lower", "upper"),
    "right_shoulder_pitch_joint": ("lower", "upper"),
    "left_shoulder_yaw_joint": ("lower", "upper"),
    "right_shoulder_yaw_joint": ("lower", "upper"),
    "left_elbow_joint": ("lower",),
    "right_elbow_joint": ("lower",),
}
LIMIT_TOLERANCE_RAD = np.deg2rad(1.0)
STANCE_Z_M = 0.02
SELF_COLLISION_STRIDE = 5


def load_thresholds() -> dict:
    return yaml.safe_load((CONFIG_DIR / "qc.yaml").read_text())


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


_NEAR_PAIRS: dict[int, frozenset] = {}


def _near_pairs(model: mujoco.MjModel) -> frozenset:
    """Body pairs within kinematic-tree distance 2 (shells that legitimately overlap)."""
    if id(model) in _NEAR_PAIRS:
        return _NEAR_PAIRS[id(model)]
    def chain(b):
        out = []
        while b > 0:
            out.append(b)
            b = model.body_parentid[b]
        return out + [0]

    chains = [chain(b) for b in range(model.nbody)]
    pairs = set()
    for a in range(model.nbody):
        for b in range(a + 1, model.nbody):
            common = next(x for x in chains[a] if x in chains[b])
            if chains[a].index(common) + chains[b].index(common) <= 2:
                pairs.add((a, b))
    _NEAR_PAIRS[id(model)] = frozenset(pairs)
    return _NEAR_PAIRS[id(model)]


def clip_metrics(
    robot: X2Robot,
    clip: dict[str, np.ndarray],
    link_err: np.ndarray,
    link_names: list[str],
    rate_clipped_frames: int,
    clamped_deg: dict[str, float],
    joint_ranges: np.ndarray | None = None,
) -> dict:
    """``joint_ranges`` (29, 2): the operating limits the clip was retargeted under (limit
    dwell is measured against them); default the training model's ranges."""
    ranges = robot.joint_ranges if joint_ranges is None else np.asarray(joint_ranges)
    fps = float(clip["fps"][0])
    jp, jv = clip["joint_pos"].astype(np.float64), clip["joint_vel"].astype(np.float64)
    n = len(jp)
    feet = [i for i, name in enumerate(link_names) if "ankle" in name]

    dwell = {}
    for name, ends in ENFORCED_LIMIT_ENDPOINTS.items():
        k = robot.joint_names.index(name)
        lo, hi = ranges[k]
        mask = np.zeros(n, bool)
        if "lower" in ends:
            mask |= jp[:, k] <= lo + LIMIT_TOLERANCE_RAD
        if "upper" in ends:
            mask |= jp[:, k] >= hi - LIMIT_TOLERANCE_RAD
        dwell[name] = _longest_run(mask) / fps
    worst_dwell = max(dwell, key=dwell.get)

    model, data = robot.model, robot.new_data()
    radius = model.geom_size[robot.foot_geoms, 0]
    near = _near_pairs(model)
    lowest = np.empty(n)
    lowest_xy = np.empty((n, 2))
    collided = sampled = 0
    for t in range(n):
        robot.set_qpos(data, clip["root_pos_w"][t], clip["root_quat_w"][t], jp[t])
        if t % SELF_COLLISION_STRIDE == 0:
            mujoco.mj_fwdPosition(model, data)
            sampled += 1
            for c in data.contact[: data.ncon]:
                b1, b2 = sorted((model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]))
                if c.dist < 0 and b1 > 0 and (b1, b2) not in near:
                    collided += 1
                    break
        else:
            mujoco.mj_kinematics(model, data)
        z = data.geom_xpos[robot.foot_geoms, 2] - radius
        g = int(np.argmin(z))
        lowest[t] = z[g]
        lowest_xy[t] = data.geom_xpos[robot.foot_geoms[g], :2]

    stance = lowest < STANCE_Z_M
    slide = np.linalg.norm(np.gradient(lowest_xy, 1.0 / fps, axis=0), axis=1)[stance]
    per_link_p95 = np.percentile(link_err, 95, axis=0)
    return {
        "qc_version": QC_VERSION,
        "seconds": round(n / fps, 3),
        "link_error_mean_m": round(float(link_err.mean()), 4),
        "link_error_p95_m": round(float(per_link_p95.max()), 4),
        "link_error_p95_worst": link_names[int(per_link_p95.argmax())],
        "foot_error_p95_m": round(float(per_link_p95[feet].max()), 4) if feet else None,
        "max_joint_vel": round(float(np.abs(jv).max()), 3),
        "max_root_lin_vel": round(float(np.linalg.norm(clip["root_lin_vel_w"], axis=1).max()), 3),
        "max_root_ang_vel": round(float(np.linalg.norm(clip["root_ang_vel_w"], axis=1).max()), 3),
        "max_limit_dwell_s": round(dwell[worst_dwell], 3),
        "max_limit_dwell_joint": worst_dwell,
        "limit_dwell_s": {name: round(s, 3) for name, s in dwell.items()},
        "max_clamp_deg": round(max(clamped_deg.values(), default=0.0), 2),
        "rate_clipped_fraction": round(rate_clipped_frames / n, 4),
        "stance_float_m": round(float(np.median(lowest)), 4),
        "stance_slide_p95_mps": round(float(np.percentile(slide, 95)), 3) if slide.size else 0.0,
        "self_collision_fraction": round(collided / max(sampled, 1), 4),
    }


def checked_limit_dwell(metrics: dict, th: dict) -> tuple[float, str | None]:
    """Longest limit dwell over the joints QC enforces (qc.yaml limit_dwell_exempt_joints are
    left out), and its joint."""
    per_joint = metrics.get("limit_dwell_s")
    if per_joint is None:  # metrics from before QC_VERSION 3
        return metrics.get("max_limit_dwell_s"), metrics.get("max_limit_dwell_joint")
    exempt = set(th.get("limit_dwell_exempt_joints", ()))
    kept = {k: v for k, v in per_joint.items() if k not in exempt}
    if not kept:
        return 0.0, None
    worst = max(kept, key=kept.get)
    return kept[worst], worst


def failures(metrics: dict, th: dict) -> list[str]:
    dwell, dwell_joint = checked_limit_dwell(metrics, th)
    metrics = {**metrics, "max_limit_dwell_s": dwell}
    checks = [
        ("seconds", ">=", th["min_seconds"]),
        ("link_error_p95_m", "<=", th["max_link_error_p95_m"]),
        ("foot_error_p95_m", "<=", th["max_foot_error_p95_m"]),
        ("limb_angle_error_p95_deg", "<=", th["max_limb_angle_error_p95_deg"]),
        ("max_joint_vel", "<=", th["max_joint_vel"]),
        ("max_root_lin_vel", "<=", th["max_root_lin_vel"]),
        ("max_root_ang_vel", "<=", th["max_root_ang_vel"]),
        ("max_limit_dwell_s", "<=", th["max_limit_dwell_s"]),
        ("max_clamp_deg", "<=", th["max_clamp_deg"]),
        ("rate_clipped_fraction", "<=", th["max_rate_clipped_fraction"]),
        ("stance_float_m", "<=", th["max_stance_float_m"]),
        ("self_collision_fraction", "<=", th["max_self_collision_fraction"]),
    ]
    out = []
    for key, op, bound in checks:
        value = metrics.get(key)
        if value is None:
            continue
        ok = value >= bound if op == ">=" else value <= bound
        if not ok:
            where = f" [{dwell_joint}]" if key == "max_limit_dwell_s" and dwell_joint else ""
            out.append(f"{key}={value}{where} (need {op} {bound})")
    return out
