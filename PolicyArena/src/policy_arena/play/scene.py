"""The wall in the browser scene: the hole's mask cut out of a slab (solid runs merged into boxes), moved along the
robot's heading as the game says. Drawn under ``/arena`` so follow mode shifts it with the scene.

A shattered wall (game.py) is swapped for its pieces: the slab cut into Voronoi cells (denser around where the robot
hit it), each piece flying off on its own (the wall's speed through the robot, thrown outward from the hit and up,
spinning), falling, bouncing on the floor and coming to rest; gone after ``DEBRIS_S``. A display only: the pieces
touch nothing (the robot's knock-back is its own, stage.knock_back)."""

from __future__ import annotations

import math

import numpy as np

from policy_arena.core.math_utils import quat_from_rotvec, quat_mul
from policy_arena.play import silhouette as sil

HIDE_PAST = 0.6  # m: the wall disappears this far past the robot (it would stand in front of the camera)
THICKNESS = 0.12
PIECES = 34  # Voronoi cells: half spread over the wall, half around the hit
DEBRIS_S = 4.5  # s the pieces stay
GRAVITY = 9.81
SEED = 7


def wall_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Solid (not ``mask``) cells as rectangles (row0, row1, col0, col1), exclusive ends: each row's runs, runs
    of the same columns in consecutive rows merged."""
    open_: dict[tuple[int, int], int] = {}
    out = []
    rows = mask.shape[0]
    for r in range(rows + 1):
        runs = set()
        if r < rows:
            solid = np.concatenate([[False], ~mask[r], [False]])
            edges = np.flatnonzero(solid[1:] != solid[:-1])
            runs = set(zip(edges[::2].tolist(), edges[1::2].tolist()))
        for run in list(open_):
            if run not in runs:
                out.append((open_.pop(run), r, *run))
        for run in runs:
            open_.setdefault(run, r)
    return out


def wall_mesh(mask: np.ndarray, thickness: float = THICKNESS) -> tuple[np.ndarray, np.ndarray]:
    """Vertices / faces in the wall's frame: x through the wall (its centre at 0), y = u (the robot's left), z up."""
    boxes = wall_boxes(mask)
    corner = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64)
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    verts, tris = [], []
    for i, (r0, r1, c0, c1) in enumerate(boxes):
        lo = np.array([-thickness / 2, sil.WALL_W / 2 - c1 * sil.RES, sil.WALL_H - r1 * sil.RES])
        hi = np.array([thickness / 2, sil.WALL_W / 2 - c0 * sil.RES, sil.WALL_H - r0 * sil.RES])
        verts.append(lo + corner * (hi - lo))
        tris.append(faces + 8 * i)
    if not verts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    return np.concatenate(verts).astype(np.float32), np.concatenate(tris).astype(np.uint32)


def shatter_cells(hole: np.ndarray, impact: tuple[float, float], rng: np.random.Generator) -> list[np.ndarray]:
    """The wall's solid part cut into Voronoi cells: bool masks of the solid pixels of each (empty ones dropped).
    ``impact``: (u, z) on the wall where it was hit; half the seeds gather there (smaller pieces where it broke)."""
    rows, cols = hole.shape
    n_near = PIECES // 2
    far = np.column_stack([rng.uniform(0, rows, PIECES - n_near), rng.uniform(0, cols, PIECES - n_near)])
    r0, c0 = (sil.WALL_H - impact[1]) / sil.RES, (sil.WALL_W / 2 - impact[0]) / sil.RES
    near = np.column_stack([np.clip(rng.normal(r0, rows * 0.16, n_near), 0, rows - 1), np.clip(rng.normal(c0, cols * 0.14, n_near), 0, cols - 1)])
    seeds = np.vstack([far, near])
    rr, cc = np.mgrid[0:rows, 0:cols]
    d = (rr[..., None] - seeds[:, 0]) ** 2 + (cc[..., None] - seeds[:, 1]) ** 2
    label = np.argmin(d, axis=-1)
    solid = ~hole
    cells = []
    for k in range(len(seeds)):
        cell = solid & (label == k)
        if cell.sum() > 30:  # specks are not worth a piece
            cells.append(cell)
    return cells


class Debris:
    """The pieces of one shattered wall, stepped on the stage's clock."""

    def __init__(self, scene, wall: dict, t0: float):
        rng = np.random.default_rng(SEED + int(wall["serial"] * 1000) % 1000)
        yaw = wall["yaw"]
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        centre = np.array([*(wall["origin"] + fwd[:2] * wall["pos"]), 0.0])
        q_wall = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        iu, iz = wall.get("impact", (0.0, 1.0))
        travel = -fwd * wall["speed"]  # the wall comes towards the robot (along -fwd)
        self.t, self.pieces = t0, []
        self.root = scene.add_frame("/arena/play_debris", show_axes=False)
        for k, cell in enumerate(shatter_cells(wall["hole"].mask, (iu, iz), rng)):
            v, f = wall_mesh(~cell)  # the cell's solid pixels (the mask's "hole" is everything else)
            if not len(v):
                continue
            mid_local = v.mean(axis=0)  # wall frame: x through, y = u, z up
            v = (v - mid_local).astype(np.float32)
            pos = centre + fwd * mid_local[0] + left * mid_local[1] + up * mid_local[2]
            off_u, off_z = mid_local[1] - iu, mid_local[2] - iz
            dist = math.hypot(off_u, off_z) + 1e-6
            near = math.exp(-dist / 0.7)
            out = (left * off_u + up * off_z) / dist
            vel = (travel * (0.7 + 0.4 * rng.random()) - fwd * (2.2 * near + 0.4 * rng.random())  # on through the robot
                   + out * (1.6 * near + 0.5 * rng.random()) + up * (0.8 + 1.6 * near * rng.random()))
            spin = rng.normal(size=3)
            spin *= (2.0 + 7.0 * near * rng.random()) / (np.linalg.norm(spin) + 1e-9)
            handle = scene.add_frame(f"/arena/play_debris/p{k}", show_axes=False, position=tuple(pos), wxyz=tuple(q_wall))
            scene.add_mesh_simple(f"/arena/play_debris/p{k}/mesh", v, f, color=sil.WALL_RGB, flat_shading=True,
                                  cast_shadow=True, receive_shadow=False)
            low = float(-v[:, 2].min())  # how far the piece reaches below its middle (its rest height, roughly)
            self.pieces.append({"h": handle, "p": pos, "v": vel, "q": q_wall, "w": spin, "low": max(low * 0.6, THICKNESS / 2),
                                "rest": False})

    def step(self, t: float) -> bool:
        """Advance to the stage time ``t``; False when the pieces are gone."""
        dt = min(max(t - self.t, 0.0), 0.1)
        self.t = t
        for piece in self.pieces:
            if piece["rest"] or dt == 0:
                continue
            piece["v"][2] -= GRAVITY * dt
            piece["p"] = piece["p"] + piece["v"] * dt
            piece["q"] = quat_mul(quat_from_rotvec(piece["w"] * dt), piece["q"])
            if piece["p"][2] < piece["low"]:  # the floor: a dull bounce, friction, the spin dying
                piece["p"][2] = piece["low"]
                piece["v"][2] = -piece["v"][2] * 0.28
                piece["v"][:2] *= 0.55
                piece["w"] *= 0.5
                if abs(piece["v"][2]) < 0.25 and np.linalg.norm(piece["v"][:2]) < 0.2:
                    piece["rest"] = True
            piece["h"].position = tuple(float(x) for x in piece["p"])
            piece["h"].wxyz = tuple(float(x) for x in piece["q"] / np.linalg.norm(piece["q"]))
        return True

    def remove(self) -> None:
        self.root.remove()


class WallView:
    def __init__(self, server):
        self.server = server
        self.frame = None
        self.mesh = None
        self.shown_id = None
        self.debris: Debris | None = None
        self.debris_for = None  # the wall (id, serial) the debris came from
        self.debris_until = 0.0

    def _clear(self) -> None:
        if self.mesh is not None:
            self.mesh.remove()
        self.mesh, self.shown_id = None, None

    def _clear_debris(self) -> None:
        if self.debris is not None:
            self.debris.remove()
        self.debris = None

    def update(self, stage, rebuilt: bool) -> None:
        """Stage lock held, after the scene was posed."""
        scene = self.server.scene
        if rebuilt or self.frame is None:
            self.frame = scene.add_frame("/arena/play_wall", show_axes=False, visible=False)
            self.mesh, self.shown_id, self.debris = None, None, None
        w = stage.game.wall
        key = (w["id"], w["serial"]) if w is not None else None
        if w is not None and w.get("shattered") and self.debris_for != key:  # it just broke: pieces instead of the wall
            self._clear_debris()
            self.debris = Debris(scene, w, stage.time)
            self.debris_for, self.debris_until = key, stage.time + DEBRIS_S
        if self.debris is not None:
            if stage.time >= self.debris_until or stage.time < self.debris.t - 1.0:
                self._clear_debris()
            else:
                self.debris.step(stage.time)
        visible = w is not None and w["pos"] > -HIDE_PAST and not w.get("shattered")
        if not visible:
            if self.frame.visible:
                self.frame.visible = False
            return
        if self.shown_id != key:
            self._clear()
            v, f = wall_mesh(w["hole"].mask)
            self.mesh = scene.add_mesh_simple("/arena/play_wall/mesh", v, f, color=sil.WALL_RGB, flat_shading=True,
                                              cast_shadow=True, receive_shadow=True)
            self.shown_id = key
        yaw = w["yaw"]
        c = np.array([math.cos(yaw), math.sin(yaw)])
        xy = w["origin"] + c * w["pos"]
        self.frame.position = (float(xy[0]), float(xy[1]), 0.0)
        self.frame.wxyz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        if not self.frame.visible:
            self.frame.visible = True
