"""Provenance script: generate x2motion's X2 task definition and source adapters (ADR 0003, 0006).

  x2_task.json              links + IK weights from soma-retargeter's X2 retargeter config, with
                            the deviations listed in TASK_DEVIATIONS (each measured, ADR 0006);
                            posture/collision/rate limits from AgibotX2-Retargeter; operating
                            joint limits (ADR 0005).
  adapters/bones_seed.json  native SOMA bones, soma's uniform human scale, and bone->link offsets
                            calibrated the way soma's Robot Configurator does, but on x2motion's
                            training model (X2 Ultra v1.3.0) instead of soma's v1.4.0 URDF.
  adapters/smplx.json       AgibotX2-Retargeter's calibrated SMPL-X offsets (unchanged).
  adapters/mediapipe.json   hand-written (identity offsets), not generated here.

Sources:
  soma-retargeter @ cbdb2b4 (X2 assets identical to 1733b82):
    soma_retargeter/assets/robotics/agibot/x2/configs/soma_to_agibot_x2ultra_*_config.json
    soma_retargeter/assets/robotics/agibot/x2/desc/agibot_x2ultra.urdf   (joint order of q)
    soma_retargeter/assets/soma/soma_zero_frame0.bvh                    (calibration pose)
  AgibotX2-Retargeter/gmr_x2_overlay/ik_configs @ bb582d9: smplx_to_x2_official.json

GMR applies only table-1 offsets to human data (offset_human_data), so an adapter carries one
rotation/position offset per keypoint.

Run: .venv/bin/python tools/gen_retarget_configs.py <ik_configs dir> <soma-retargeter checkout>
(.venv-live/bin/python works too; setup.sh only creates .venv-live.)
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

OUT = Path(__file__).resolve().parents[1] / "src/x2u/retarget/configs"
SIDES = ("left", "right")

# canonical keypoint -> (robot link, soma ik_match_table / SOMA bone)
KEYPOINTS = {
    "pelvis": ("pelvis", "Hips"),
    "spine3": ("torso_link", "Chest"),
    **{f"{s}_{kp}": (f"{s}_{link}", f"{S}{bone}")
       for s, S in (("left", "Left"), ("right", "Right"))
       for kp, link, bone in (("shoulder", "shoulder_roll_link", "Arm"),
                              ("elbow", "elbow_link", "ForeArm"),
                              ("wrist", "wrist_roll_link", "Hand"),
                              ("hip", "hip_roll_link", "Leg"),
                              ("knee", "knee_link", "Shin"),
                              ("ankle", "ankle_roll_link", "Foot"))},
}

# soma weights are for its Levenberg-Marquardt residuals; mink's costs see them x WEIGHT_SCALE
# (only the ratio to the posture task matters). Measured on all 491 BONES-SEED clips against soma
# itself and the previous AgibotX2-derived task (ADR 0006):
WEIGHT_SCALE = 10.0
TASK_DEVIATIONS = {
    # keypoint: (position factor, rotation factor)
    # The shoulder_roll_link orientation fights the upper-arm direction on raised arms: the
    # worst-segment error of the clips it broke fell from 24.7 to 12.3 deg without it.
    "left_shoulder": (1.0, 0.0),
    "right_shoulder": (1.0, 0.0),
    "left_elbow": (1.0, 0.3),
    "right_elbow": (1.0, 0.3),
}
# soma tracks the head (welded here, so a second torso term) and its left hand on
# wrist_pitch_link (right: wrist_roll_link); x2motion drops the head and tracks both wrist_roll
# links (left forearm error 8.3 -> 3.7 deg).

# Posture: a weak pull to the zero pose (elbows bent by limb_rebuild). waist_pitch is free so the
# torso follows the person's bend up to the joint limit.
POSTURE = {"default": 0.05, "match": [["waist_pitch_joint", 0.0]]}
ARM = ("elbow", "wrist_yaw", "wrist_pitch", "wrist_roll")
LOWER = ["pelvis", "torso_link"] + [
    f"{s}_{p}_link" for s in SIDES for p in ("hip_pitch", "hip_roll", "hip_yaw", "knee")
]
COLLISION = {
    "margin": 0.005,
    "pairs": [
        [[f"{s}_{p}_link" for s in SIDES for p in ARM], LOWER],
        [[f"left_{p}_link" for p in ARM], [f"right_{p}_link" for p in ARM]],
    ],
}

# Operating limits tighter than the training MJCF (ADR 0005), from soma-retargeter
# soma_retargeter/assets/robotics/agibot/x2/desc/agibot_x2ultra.urdf @1733b82, minus its
# v1.4.0 waist_pitch (+/-0.4887, wider than X2 Ultra v1.3.0's +/-0.314).
JOINT_LIMITS = {
    "_doc": "Operating limits (rad) tighter than the training MJCF, from soma-retargeter "
    "agibot_x2ultra.urdf @1733b82 (hip_yaw/ankle_roll also match the AgiBot deploy model). "
    "Effective range = these limits intersected with the training MJCF; a bound wider than the "
    "training model is an error (ADR 0005). soma's waist_pitch +/-0.4887 comes from v1.4.0 and "
    "is not used: X2 Ultra (v1.3.0) is +/-0.314.",
    "rad": {
        "left_hip_yaw_joint": [-1.684243, 3.429572],
        "right_hip_yaw_joint": [-3.429572, 1.684243],
        "left_ankle_roll_joint": [-0.261799, 0.261799],
        "right_ankle_roll_joint": [-0.261799, 0.261799],
        "waist_yaw_joint": [-3.43, 2.111848],
        "left_shoulder_pitch_joint": [-3.08, 2.033309],
        "right_shoulder_pitch_joint": [-3.08, 2.033309],
        "left_shoulder_roll_joint": [-0.061, 2.984513],
        "right_shoulder_roll_joint": [-2.984513, 0.061],
    },
}

SOMA_X2 = "soma_retargeter/assets/robotics/agibot/x2"


def task_definition(soma: Path) -> dict:
    rt = json.loads((soma / SOMA_X2 / "configs/soma_to_agibot_x2ultra_retargeter_config.json").read_text())
    weights = {}
    for kp, (link, bone) in KEYPOINTS.items():
        e = rt["ik_match_table"][bone]
        fp, fr = TASK_DEVIATIONS.get(kp, (1.0, 1.0))
        weights[link] = [round(e["t_weight"] * WEIGHT_SCALE * fp, 4), round(e["r_weight"] * WEIGHT_SCALE * fr, 4)]
    return {
        "_doc": "X2 task definition (ADR 0003, 0006): robot links tracked per canonical keypoint, "
        "IK weights per GMR stage (soma-retargeter's X2 weights x10 with measured deviations), "
        "posture/collision/rate limits, operating joint limits. Human-side offsets live in "
        "adapters/*.json.",
        "robot_root_link": "pelvis",
        "root_keypoint": "pelvis",
        "links": {link: kp for kp, (link, _) in KEYPOINTS.items()},
        "stage1": weights,
        "stage2": json.loads(json.dumps(weights)),
        "posture": POSTURE,
        "collision": COLLISION,
        "joint_velocity_limit": 12.0,
        "warm_start_iterations": 20,
        "limb_rebuild": {"enabled": True, "elbow_rest_bend_deg": 20.0},
        "smooth_limit_filter": {
            "_doc": "soma's smooth joint filter: inside offset rad of a limit, pull toward the range "
            "centre (x2u.retarget.task.SmoothLimitTask). joint: [mask, offset lower, offset upper].",
            "weight": round(rt["smooth_joint_filter_weight"] * WEIGHT_SCALE, 4),
            # Not on shoulder_roll: its range is lopsided (-3.5..171 deg), so soma's band covers the
            # hanging arm and holds both arms ~24 deg out (soma's upper-arm error is 17 deg).
            "joints": {body.replace("_link", "_joint"): v
                       for body, v in rt["smooth_joint_filter_objective_body_masks"].items()
                       if "shoulder_roll" not in body},
        },
        "joint_limits": JOINT_LIMITS,
    }


def _soma_zero_pose(soma: Path, scale: float) -> dict[str, tuple[np.ndarray, R]]:
    """SOMA calibration pose scaled to the robot, turned to face +x like the robot (soma's
    Robot Configurator does this with its human gizmo)."""
    from x2u.retarget.sources.bones_seed import global_poses

    bones = [bone for _, bone in KEYPOINTS.values()]
    pos, rot, _ = global_poses(soma / "soma_retargeter/assets/soma/soma_zero_frame0.bvh", bones)
    left = pos["LeftLeg"][0] - pos["RightLeg"][0]
    face = R.from_euler("z", np.pi / 2 - np.arctan2(left[1], left[0]))  # left hip -> +y
    return {b: (face.apply(scale * pos[b][0]), face * rot[b][0]) for b in bones}


def _robot_reference(model: mujoco.MjModel, soma: Path, q: list[float]) -> mujoco.MjData:
    """soma's reference_joint_q (newton: root xyz, quat xyzw, joints in URDF order) posed on
    the training model."""
    urdf = ET.parse(soma / SOMA_X2 / "desc/agibot_x2ultra.urdf").getroot()
    joints = [j.get("name") for j in urdf.findall("joint") if j.get("type") != "fixed"]
    if len(q) != 7 + len(joints):
        raise ValueError(f"reference_joint_q has {len(q)} values, URDF has {len(joints)} joints")
    data = mujoco.MjData(model)
    data.qpos[:3] = q[:3]
    data.qpos[3:7] = [q[6], q[3], q[4], q[5]]
    for name, value in zip(joints, q[7:]):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:  # welded head joints are absent
            data.qpos[model.jnt_qposadr[jid]] = value
    mujoco.mj_kinematics(model, data)
    return data


def bones_seed_adapter(soma: Path) -> dict:
    """offset_q = q_h^-1 q_r, offset_p = q_r^-1 (p_r - p_h) for each keypoint at the calibration
    pose (soma robot_config_generator._compute_local_offset), so the scaled bone transform composed
    with the offset lands on the robot link."""
    from x2u.core.robot import load_robot

    sc = json.loads((soma / SOMA_X2 / "configs/soma_to_agibot_x2ultra_scaler_config.json").read_text())
    scale = float(sc["human_scale_ratio"])
    human = _soma_zero_pose(soma, scale)
    model = load_robot().model
    data = _robot_reference(model, soma, sc["reference_joint_q"])
    keypoints = {}
    for kp, (link, bone) in KEYPOINTS.items():
        bid = model.body(link).id
        p_r, q_r = data.xpos[bid], R.from_matrix(data.xmat[bid].reshape(3, 3))
        p_h, q_h = human[bone]
        off_q = (q_h.inv() * q_r).as_quat(scalar_first=True)
        off_q *= 1 if off_q[0] >= 0 else -1
        keypoints[kp] = {
            "bone": bone,
            "pos_offset": [round(float(v), 5) for v in q_r.inv().apply(p_r - p_h)],
            "rot_offset": [round(float(v), 6) for v in off_q],
            "scale": round(scale, 6),
        }
    return {
        "_doc": "BONES-SEED native SOMA bones (sources/bones_seed.py) -> canonical keypoints. "
        "Uniform scale and offsets calibrated on the training model against soma-retargeter's "
        "X2 reference pose and SOMA zero pose (tools/gen_retarget_configs.py, ADR 0006).",
        "human_height_assumption": 1.0,  # the loader passes no height: scale is used as is
        "keypoints": keypoints,
    }


def smplx_adapter(ik_configs: Path) -> dict:
    sx = json.loads((ik_configs / "smplx_to_x2_official.json").read_text())
    # AgibotX2's SMPL-X table tracks shoulder_yaw_link with the shoulder; the shoulder rotation
    # weight is 0 in this task, so its offset is carried over unused. All other links agree.
    old = {"left_shoulder_roll_link": "left_shoulder_yaw_link",
           "right_shoulder_roll_link": "right_shoulder_yaw_link"}
    keypoints = {}
    for kp, (link, _) in KEYPOINTS.items():
        e = sx["ik_match_table1"][old.get(link, link)]
        keypoints[kp] = {"bone": e[0], "pos_offset": e[3], "rot_offset": e[4],
                         "scale": sx["human_scale_table"][e[0]]}
        if kp.endswith(("_elbow", "_wrist")):
            # PEAR's forearm/hand orientations are not usable as targets: on a real video they
            # doubled the forearm error (13.6 -> 31.5 deg) under this task's weights (ADR 0006).
            keypoints[kp]["rotation"] = False
    return {
        "_doc": "SMPL-X joints (Z-up, GMR smplx convention) -> canonical keypoints.",
        "human_height_assumption": sx["human_height_assumption"],
        "keypoints": keypoints,
    }


def main(ik_configs: Path, soma: Path) -> None:
    (OUT / "adapters").mkdir(parents=True, exist_ok=True)
    for path, data in ((OUT / "x2_task.json", task_definition(soma)),
                       (OUT / "adapters/smplx.json", smplx_adapter(ik_configs)),
                       (OUT / "adapters/bones_seed.json", bones_seed_adapter(soma))):
        path.write_text(json.dumps(data, indent=2) + "\n")
        print("wrote", path)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
