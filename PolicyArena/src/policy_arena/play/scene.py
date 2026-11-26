"""The wall in the browser scene: the hole's mask cut out of a slab (solid runs merged into boxes), moved along the
robot's heading as the game says. Drawn under ``/arena`` so follow mode shifts it with the scene."""

from __future__ import annotations

import math

import numpy as np

from policy_arena.play import silhouette as sil

HIDE_PAST = 0.6  # m: the wall disappears this far past the robot (it would stand in front of the camera)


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


def wall_mesh(mask: np.ndarray, thickness: float = 0.12) -> tuple[np.ndarray, np.ndarray]:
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
    return np.concatenate(verts).astype(np.float32), np.concatenate(tris).astype(np.uint32)


class WallView:
    def __init__(self, server):
        self.server = server
        self.frame = None
        self.mesh = None
        self.shown_id = None

    def _clear(self) -> None:
        if self.mesh is not None:
            self.mesh.remove()
        self.mesh, self.shown_id = None, None

    def update(self, stage, rebuilt: bool) -> None:
        """Stage lock held, after the scene was posed."""
        scene = self.server.scene
        if rebuilt or self.frame is None:
            self.frame = scene.add_frame("/arena/play_wall", show_axes=False, visible=False)
            self.mesh, self.shown_id = None, None
        w = stage.game.wall
        visible = w is not None and w["pos"] > -HIDE_PAST
        if not visible:
            if self.frame.visible:
                self.frame.visible = False
            return
        if self.shown_id != (w["id"], w["serial"]):
            self._clear()
            v, f = wall_mesh(w["hole"].mask)
            self.mesh = scene.add_mesh_simple("/arena/play_wall/mesh", v, f, color=sil.WALL_RGB, flat_shading=True,
                                              cast_shadow=True, receive_shadow=True)
            self.shown_id = (w["id"], w["serial"])
        yaw = w["yaw"]
        c = np.array([math.cos(yaw), math.sin(yaw)])
        xy = w["origin"] + c * w["pos"]
        self.frame.position = (float(xy[0]), float(xy[1]), 0.0)
        self.frame.wxyz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        if not self.frame.visible:
            self.frame.visible = True
