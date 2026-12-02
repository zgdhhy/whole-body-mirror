"""BONES-SEED BVH (SOMA base skeleton) loader. Bones keep their native SOMA names and
bone-local frames; configs/adapters/bones_seed.json maps them onto X2 links with offsets
calibrated the way soma-retargeter calibrates them (tools/gen_retarget_configs.py, ADR 0006).

The person's size is not estimated per clip: the adapter carries one human-to-robot scale for
all actors (as soma-retargeter does), and LimbRebuild gives every limb X2's own lengths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from x2u.core.rotations import canonical_wxyz, rotation_from_wxyz, wxyz_from_rotation

# The SOMA base skeleton bones the adapter may reference (a loaded clip must have them all).
SOMA_BONES = (
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Head",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
    "RightLeg", "RightShin", "RightFoot", "RightToeBase",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
)

# BVH Y-up (cm) -> Z-up (m): +90 deg about x (soma-retargeter's "Mujoco" facing conversion).
Y_UP_TO_Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)


@dataclass
class HumanMotion:
    """Per-bone world trajectories of one human clip."""

    fps: float
    positions: dict[str, np.ndarray]  # bone -> (T, 3) m
    rotations: dict[str, np.ndarray]  # bone -> (T, 4) wxyz
    human_height: float | None = None  # GMR actual_human_height; None = the adapter's scale as is

    @property
    def num_frames(self) -> int:
        return len(next(iter(self.positions.values())))

    def frame(self, t: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        return {b: (self.positions[b][t], self.rotations[b][t]) for b in self.positions}


def read_bvh(path: Path):
    """Minimal BVH reader with per-joint channel counts.

    Returns names, parents, local positions (F, J, 3), local rotations (scipy, per joint
    list of length J of Rotation over F frames) and frame time.
    """
    lines = Path(path).read_text().splitlines()
    names, parents, offsets, chans = [], [], [], []
    stack: list[int | None] = []
    pending = None
    i = 0
    while i < len(lines):
        tok = lines[i].split()
        i += 1
        if not tok:
            continue
        key = tok[0]
        if key in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            chans.append([])
            pending = "joint"
        elif key == "End":
            pending = "end"
        elif key == "{":
            stack.append(len(names) - 1 if pending == "joint" else None)
        elif key == "}":
            stack.pop()
        elif key == "OFFSET" and stack and stack[-1] is not None:
            offsets[stack[-1]] = [float(v) for v in tok[1:4]]
        elif key == "CHANNELS":
            chans[stack[-1]] = tok[2:]
        elif key == "MOTION":
            break
    num_frames = int(lines[i].split()[1])
    frame_time = float(lines[i + 1].split()[2])
    data = np.loadtxt(lines[i + 2 : i + 2 + num_frames], ndmin=2)
    if data.shape[0] != num_frames:
        raise ValueError(f"{path}: header says {num_frames} frames, found {data.shape[0]}")

    pos = np.tile(np.asarray(offsets)[None], (num_frames, 1, 1))
    rots = []
    c = 0
    for j, ch in enumerate(chans):
        block = data[:, c : c + len(ch)]
        c += len(ch)
        pos_idx = [k for k, n in enumerate(ch) if n.endswith("position")]
        rot_idx = [k for k, n in enumerate(ch) if n.endswith("rotation")]
        if pos_idx:
            pos[:, j] = block[:, pos_idx]
        if rot_idx:
            order = "".join(ch[k][0] for k in rot_idx)  # e.g. "ZYX", intrinsic
            rots.append(R.from_euler(order, block[:, rot_idx], degrees=True))
        else:
            rots.append(R.identity(num_frames))
    if c != data.shape[1]:
        raise ValueError(f"{path}: channel count mismatch ({c} declared, {data.shape[1]} in data)")
    return names, np.asarray(parents), pos, rots, frame_time


def global_poses(path: Path, bones=SOMA_BONES):
    """World (Z-up, m) positions (T, 3) and rotations (scipy, T) of ``bones`` in a SOMA BVH,
    plus the frame time."""
    names, parents, local_pos, local_rot, frame_time = read_bvh(path)
    index = {n: k for k, n in enumerate(names)}
    missing = [n for n in bones if n not in index]
    if missing:
        raise ValueError(f"{path}: not a SOMA/BONES-SEED skeleton, missing {missing}")
    g_rot: list[R] = [None] * len(names)  # type: ignore[list-item]
    g_pos = np.zeros_like(local_pos)
    for j, p in enumerate(parents):  # parents precede children in BVH order
        if p < 0:
            g_rot[j], g_pos[:, j] = local_rot[j], local_pos[:, j]
        else:
            g_rot[j] = g_rot[p] * local_rot[j]
            g_pos[:, j] = g_rot[p].apply(local_pos[:, j]) + g_pos[:, p]
    to_z_up = R.from_matrix(Y_UP_TO_Z_UP)
    pos = {b: g_pos[:, index[b]] @ Y_UP_TO_Z_UP.T / 100.0 for b in bones}
    rot = {b: to_z_up * g_rot[index[b]] for b in bones}
    return pos, rot, frame_time


def load_bones_seed(path: Path) -> HumanMotion:
    pos, rot, frame_time = global_poses(path)
    # Frame Time is stored rounded (0.008333), so snap to an integer fps.
    return HumanMotion(int(round(1.0 / frame_time)), pos,
                       {b: wxyz_from_rotation(r) for b, r in rot.items()})


def resample_motion(motion: HumanMotion, fps_out: float) -> HumanMotion:
    """Per-bone linear position / slerp rotation resampling (D16: 120 -> 50 fps before IK)."""
    from scipy.spatial.transform import Slerp

    n = motion.num_frames
    t_in = np.arange(n) / motion.fps
    n_out = int(np.floor(t_in[-1] * fps_out + 1e-6)) + 1
    t_out = np.minimum(np.arange(n_out) / fps_out, t_in[-1])
    positions, rotations = {}, {}
    for bone, pos in motion.positions.items():
        positions[bone] = np.stack([np.interp(t_out, t_in, pos[:, k]) for k in range(3)], -1)
        slerp = Slerp(t_in, rotation_from_wxyz(motion.rotations[bone]))
        rotations[bone] = canonical_wxyz(wxyz_from_rotation(slerp(t_out)))
    return HumanMotion(fps_out, positions, rotations, motion.human_height)
