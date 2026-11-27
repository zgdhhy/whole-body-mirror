"""The robot's silhouette on the wall: every link's convex outline projected onto the wall plane, rasterized onto
the wall's grid.

The wall stands across the robot's heading. Wall coordinates: ``u`` along the wall (the robot's left is +u, so the
image seen from behind the robot is the player's view, the robot's left on the left), ``z`` the height above the
floor. Images are ``WALL_H / RES`` rows (top = ``WALL_H``) by ``WALL_W / RES`` columns (left = +``WALL_W / 2``).

Each geom keeps only its extreme vertices along ``DIRS_3D`` directions (computed once); a frame projects them and
takes the extremes along ``DIRS_2D`` in-plane directions, which are the corners of the projected convex outline in
order. All vectorized: a silhouette is about a millisecond.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from policy_arena.core.math_utils import quat_from_yaw, quat_mul, yaw_of

WALL_W = 3.0  # m
WALL_H = 2.4  # m
RES = 0.01  # m per pixel
COLS = round(WALL_W / RES)
ROWS = round(WALL_H / RES)
DIRS_3D = 160
DIRS_2D = 40

WALL_RGB = (226, 116, 64)
HOLE_EDGE_RGB = (120, 52, 22)


def _sphere_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1)


def _circle_dirs(n: int) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([np.cos(a), np.sin(a)], 0)  # (2, n)


def _geom_vertices(m: mujoco.MjModel, g: int) -> np.ndarray | None:
    """The geom's vertices in its own frame (primitives: points on their surface)."""
    t, s = int(m.geom_type[g]), m.geom_size[g]
    G = mujoco.mjtGeom
    if t == int(G.mjGEOM_MESH):
        mid = m.geom_dataid[g]
        return m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(np.float64)
    d = _sphere_dirs(200)
    if t == int(G.mjGEOM_SPHERE):
        return d * s[0]
    if t == int(G.mjGEOM_ELLIPSOID):
        return d * s[:3]
    if t == int(G.mjGEOM_CAPSULE):
        return np.concatenate([d * s[0] + [0, 0, s[1]], d * s[0] - [0, 0, s[1]]])
    if t == int(G.mjGEOM_CYLINDER):
        a = np.linspace(0, 2 * math.pi, 32, endpoint=False)
        ring = np.stack([np.cos(a) * s[0], np.sin(a) * s[0], np.zeros_like(a)], 1)
        return np.concatenate([ring + [0, 0, s[1]], ring - [0, 0, s[1]]])
    if t == int(G.mjGEOM_BOX):
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64) * s[:3]
    return None


PARTS = ("head", "torso", "left_arm", "right_arm", "left_leg", "right_leg")


def body_part(name: str) -> str:
    """The body part (``PARTS``) a link belongs to, by its name (the robot's left is the player's left: the
    retargeting maps the person's left arm to the robot's)."""
    n = name.lower().rsplit("/", 1)[-1]
    if "head" in n or "neck" in n:
        return "head"
    side = "left" if n.startswith(("left", "l_")) else "right" if n.startswith(("right", "r_")) else None
    if side and any(k in n for k in ("shoulder", "elbow", "wrist", "hand", "arm")):
        return side + "_arm"
    if side and any(k in n for k in ("hip", "knee", "ankle", "foot", "leg", "thigh", "toe")):
        return side + "_leg"
    return "torso"


def robot_geoms(robot) -> list[int]:
    """The geoms drawn for the robot: its visual geoms (no contacts) when it has any, else all of them."""
    m = robot.model
    root = m.body_rootid[robot.root_body_id]
    ours = [g for g in range(m.ngeom) if m.body_rootid[m.geom_bodyid[g]] == root and m.geom_bodyid[g] != 0
            and int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE)]
    visual = [g for g in ours if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 and m.geom_group[g] in (0, 1, 2)]
    return visual or ours


class Silhouette:
    """Silhouettes of one robot model. ``polygons`` / ``mask`` need ``data`` posed (geom_xpos / geom_xmat)."""

    def __init__(self, robot):
        self.robot = robot
        self.model = robot.model
        self.data = mujoco.MjData(self.model)  # scratch, for poses given as qpos
        self.geoms = robot_geoms(robot)
        dirs = _sphere_dirs(DIRS_3D)
        points = []
        for g in self.geoms:
            v = _geom_vertices(self.model, g)
            if v is None or not len(v):
                points.append(np.zeros((DIRS_3D, 3)))
                continue
            points.append(v[np.argmax(v @ dirs.T, axis=0)])  # extremes: (DIRS_3D, 3), repeats are fine
        self.local = np.stack(points)  # (G, P, 3)
        self.dirs2d = _circle_dirs(DIRS_2D)
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[g])) or "" for g in self.geoms]
        self.parts = [body_part(n) for n in names]  # per geom

    # ------------------------------------------------------------------ geometry

    def world_points(self, data) -> np.ndarray:
        g = self.geoms
        R = data.geom_xmat[g].reshape(-1, 3, 3)
        return np.einsum("gij,gpj->gpi", R, self.local) + data.geom_xpos[g][:, None, :]

    def polygons(self, data, origin, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        """The outline of every geom in wall coordinates (G, DIRS_2D, 2: u, z) for a wall facing ``yaw`` through
        ``origin`` (xy), and the robot's extent along the heading (min, max of the forward coordinate)."""
        pts = self.world_points(data)
        fwd = np.array([math.cos(yaw), math.sin(yaw)])
        left = np.array([-math.sin(yaw), math.cos(yaw)])
        rel = pts[..., :2] - np.asarray(origin, dtype=np.float64)[:2]
        uz = np.stack([rel @ left, pts[..., 2]], -1)  # (G, P, 2)
        best = np.argmax(uz @ self.dirs2d, axis=1)  # (G, D)
        polys = np.take_along_axis(uz, best[..., None], axis=1)
        along = rel @ fwd
        return polys, np.array([along.min(), along.max()])

    def pose(self, qpos) -> mujoco.MjData:
        d = self.data
        d.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, d)
        return d


def canonical_qpos(robot, qpos) -> np.ndarray:
    """``qpos`` with the root moved over the origin and turned to face +x (height, tilt and joints kept)."""
    q = np.array(qpos, dtype=np.float64)
    adr = robot.model.jnt_qposadr[robot.model.body_jntadr[robot.root_body_id]]
    quat = q[adr + 3: adr + 7] / np.linalg.norm(q[adr + 3: adr + 7])
    q[adr: adr + 2] = 0.0
    q[adr + 3: adr + 7] = quat_mul(quat_from_yaw(-yaw_of(quat)), quat)
    return q


def to_pixels(polys: np.ndarray) -> np.ndarray:
    """Wall coordinates (u, z) -> image (column, row), floats."""
    return np.stack([(WALL_W / 2 - polys[..., 0]) / RES, (WALL_H - polys[..., 1]) / RES], -1)


def rasterize_parts(polys: np.ndarray, parts: list[str]) -> dict[str, np.ndarray]:
    """Filled outlines per body part -> {part: bool mask}."""
    images = {p: Image.new("L", (COLS, ROWS), 0) for p in dict.fromkeys(parts)}
    draws = {p: ImageDraw.Draw(img) for p, img in images.items()}
    for poly, part in zip(to_pixels(polys), parts):
        draws[part].polygon([(float(x), float(y)) for x, y in poly], fill=255)
    return {p: np.asarray(img) > 0 for p, img in images.items()}


def rasterize(polys: np.ndarray) -> np.ndarray:
    """Filled outlines -> bool mask (ROWS, COLS)."""
    img = Image.new("L", (COLS, ROWS), 0)
    draw = ImageDraw.Draw(img)
    for poly in to_pixels(polys):
        draw.polygon([(float(x), float(y)) for x, y in poly], fill=255)
    return np.asarray(img) > 0


def dilate(mask: np.ndarray, cm: float) -> np.ndarray:
    """Grow ``mask`` by a disc of ``cm`` centimetres."""
    r = round(cm / 100 / RES)
    if r <= 0:
        return mask.copy()
    pad = np.pad(mask, r)
    out = np.zeros_like(mask)
    h, w = mask.shape
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= pad[r + dy: r + dy + h, r + dx: r + dx + w]
    return out


def hole_image(hole: np.ndarray, figure: np.ndarray | None = None, hits: np.ndarray | None = None,
               figure_rgba=(40, 44, 52, 150)) -> Image.Image:
    """The wall as RGBA: solid wall (its rim around the hole darker), the hole transparent; ``figure`` drawn over it
    (e.g. the pose), ``hits`` red."""
    img = np.zeros((ROWS, COLS, 4), np.uint8)
    img[~hole] = (*WALL_RGB, 255)
    p = np.pad(hole, 1)
    rim = ~hole & (p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])
    img[rim] = (*HOLE_EDGE_RGB, 255)
    if figure is not None:
        img[figure & hole] = figure_rgba
    if hits is not None:
        img[hits] = (214, 40, 40, 255)
    return Image.fromarray(img, "RGBA")
