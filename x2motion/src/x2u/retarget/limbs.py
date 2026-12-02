"""Rebuild limb keypoints on X2's own geometry (ported from AgibotX2-Retargeter
pear_camera_pose.PearCameraPose, generalised to every source, ADR 0003).

Arms and legs keep the person's segment directions, but shoulders and hips sit where X2's
are and segments get X2's lengths; the torso target is X2's torso link turned by the person's
chest. Uniformly scaled human limbs are narrower and shorter
than X2's; as position targets they make the IK straighten bent elbows to reach the wrist,
pull the torso forward (waist pitch pinned at its limit) and tilt the legs inward until
knees and ankles collide.

GMR maps a human point p to s_root*root + s*(p - root); targets are built in robot space and
that map is inverted so GMR lands on them. Position offsets of rebuilt keypoints are zeroed
because the rebuilt targets are already X2 link origins.
"""

from __future__ import annotations

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

SIDES = ("left", "right")


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < 1e-6:
        raise ValueError("degenerate limb segment")
    return v / n


class LimbRebuild:
    def __init__(self, gmr, elbow_rest_bend_deg: float = 20.0):
        self.gmr = gmr
        model = gmr.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        pelvis = data.body("pelvis")
        pelvis_rot = pelvis.xmat.reshape(3, 3)
        torso = data.body("torso_link").xmat.reshape(3, 3)
        waist = data.xanchor[model.joint("waist_yaw_joint").id].copy()
        self.waist_in_pelvis = pelvis_rot.T @ (waist - pelvis.xpos)
        # The torso target too sits where X2's torso link is, turned by the person's chest
        # (a source's chest joint is not X2's torso_link origin).
        self.torso_in_torso = torso.T @ (data.body("torso_link").xpos - waist)
        self.rest_pelvis_height = float(pelvis.xpos[2])
        self.rest_ankle_height = min(data.body(f"{s}_ankle_roll_link").xpos[2] for s in SIDES)
        scale = gmr.human_scale_table
        self.chains = []
        for side in SIDES:
            arm = [
                data.xanchor[model.joint(f"{side}_shoulder_roll_joint").id].copy(),
                data.body(f"{side}_elbow_link").xpos.copy(),
                data.body(f"{side}_wrist_roll_link").xpos.copy(),
            ]
            leg = [data.body(f"{side}_{p}_link").xpos.copy() for p in ("hip_roll", "knee", "ankle_roll")]
            for names, parent, anchor, pts in (
                ([f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"], "torso",
                 torso.T @ (arm[0] - waist), arm),
                ([f"{side}_hip", f"{side}_knee", f"{side}_ankle"], "pelvis",
                 pelvis_rot.T @ (leg[0] - pelvis.xpos), leg),
            ):
                scales = {scale[n] for n in names}
                if len(scales) != 1:
                    raise ValueError(f"{names} need one shared scale in the adapter")
                self.chains.append(dict(names=names, parent=parent, anchor=anchor,
                                        lengths=np.linalg.norm(np.diff(pts, axis=0), axis=1),
                                        scale=scales.pop()))
                for offsets in (gmr.pos_offsets1, gmr.pos_offsets2):
                    for n in names:
                        if n in offsets:
                            offsets[n] = np.zeros(3)
        for offsets in (gmr.pos_offsets1, gmr.pos_offsets2):
            if "spine3" in offsets:
                offsets["spine3"] = np.zeros(3)
        self.torso_scale = scale["spine3"]
        self.root_scale = scale[gmr.human_root_name]
        self._bend_posture_elbows(np.deg2rad(elbow_rest_bend_deg))

    def _bend_posture_elbows(self, bend: float) -> None:
        """A straight elbow sits on its joint limit where shoulder yaw cannot move the wrist,
        and the IK then never finds a raised forearm."""
        model = self.gmr.model
        target = model.qpos0.copy()
        for side in SIDES:
            j = model.joint(f"{side}_elbow_joint")
            low, high = model.jnt_range[j.id]
            target[model.jnt_qposadr[j.id]] = bend if high > -low else -bend
        for tasks in (self.gmr.tasks1, self.gmr.tasks2):
            for task in tasks:
                if isinstance(task, mink.PostureTask):
                    task.set_target(target)

    def robot_space(self, frame: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Robot-space chain points relative to the robot pelvis, and the human root."""
        rot1 = self.gmr.rot_offsets1
        root_name = self.gmr.human_root_name
        root = np.asarray(frame[root_name][0], float)
        frames = {
            "pelvis": (R.from_quat(frame[root_name][1], scalar_first=True) * rot1[root_name]).as_matrix(),
            "torso": (R.from_quat(frame["spine3"][1], scalar_first=True) * rot1["spine3"]).as_matrix(),
        }
        bases = {"pelvis": np.zeros(3), "torso": frames["pelvis"] @ self.waist_in_pelvis}
        robot = {"spine3": bases["torso"] + frames["torso"] @ self.torso_in_torso}
        for chain in self.chains:
            human = np.array([frame[n][0] for n in chain["names"]], float)
            pos = bases[chain["parent"]] + frames[chain["parent"]] @ chain["anchor"]
            robot[chain["names"][0]] = pos
            for name, length, seg in zip(chain["names"][1:], chain["lengths"], np.diff(human, axis=0)):
                pos = pos + length * _unit(seg)
                robot[name] = pos
        return root, robot

    def lowest_ankle(self, robot: dict[str, np.ndarray]) -> float:
        return min(robot[f"{s}_ankle"][2] for s in SIDES)

    def apply(self, frame: dict, robot_root: np.ndarray, robot: dict[str, np.ndarray]) -> dict:
        """Human-space frame whose GMR mapping puts the pelvis at ``robot_root`` and every
        chain keypoint at robot_root + robot[name]."""
        root = robot_root / self.root_scale
        human_root = np.asarray(frame[self.gmr.human_root_name][0], float)
        out = {k: [np.asarray(p, float) - human_root + root, np.asarray(q, float)]
               for k, (p, q) in frame.items()}
        for chain in self.chains:
            for name in chain["names"]:
                out[name][0] = root + robot[name] / chain["scale"]
        out["spine3"][0] = root + robot["spine3"] / self.torso_scale
        return out
