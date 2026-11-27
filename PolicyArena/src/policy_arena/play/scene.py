"""The wall in the browser scene: the hole's mask cut out of a slab (solid runs merged into boxes), moved along the
robot's heading as the game says. Drawn under ``/arena`` so follow mode shifts it with the scene.

A shattered wall (game.py) is swapped for its pieces: the slab cut into Voronoi cells (denser around where the robot
hit it), each piece flying off on its own (the wall's speed through the robot, thrown outward from the hit and up,
spinning), falling, bouncing on the floor and coming to rest. The break plays in slow motion first (``SLOW`` of the
time for ``SLOW_S``, easing back to real time by ``SLOW_END_S``); the pieces lie where they fell for ``DEBRIS_LIFE_S``
and dissolve, fading, shrinking and sinking into the floor over ``DISSOLVE_S`` (the game waits for them before the next
wall). A wall that went through passes on behind the robot, fading out (``HIDE_PAST`` .. ``GONE_PAST``). A display only: the pieces touch nothing (the robot's knock-back is its own,
stage.knock_back)."""

from __future__ import annotations

import math

import numpy as np

from policy_arena.core.math_utils import quat_from_rotvec, quat_mul
from policy_arena.play import silhouette as sil

HIDE_PAST = 0.6  # m: past the robot the wall fades out (it comes towards the camera behind) ...
GONE_PAST = 2.6  # m: ... and is gone this far past it
THICKNESS = 0.12
PIECES = 34  # Voronoi cells: half spread over the wall, half around the hit
SLOW, SLOW_S, SLOW_END_S = 0.45, 0.5, 1.2  # the break in slow motion: this fraction of the time, then easing back
DEBRIS_LIFE_S = 2.2  # s the pieces of a shattered wall lie there before dissolving (the game waits for them)
DISSOLVE_S = 0.8  # s they take to dissolve
CHIP_S = 1.0  # s the blocks knocked out of a wall the robot went through stay before dissolving
CHIP_DISSOLVE_S = 0.5  # s they take to dissolve
CARVE_CM = 4.0  # a knocked-out block a little larger than the overlap (a chunk, not the outline)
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
    """The pieces of one shattered wall, stepped on the stage's clock. ``cells`` (chips): the given pieces of a wall the
    robot went through, knocked out gently (left behind by the moving wall, dropping), dissolving after ``CHIP_S``."""

    def __init__(self, scene, wall: dict, t0: float, cells: list | None = None, name: str = "/arena/play_debris"):
        rng = np.random.default_rng(SEED + int(wall["serial"] * 1000) % 1000 + (len(cells) if cells else 0))
        chips = cells is not None
        yaw = wall["yaw"]
        fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        up = np.array([0.0, 0.0, 1.0])
        centre = np.array([*(wall["origin"] + fwd[:2] * wall["pos"]), 0.0])
        q_wall = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
        iu, iz = wall.get("impact", (0.0, 1.0))
        travel = -fwd * wall["speed"]  # the wall comes towards the robot (along -fwd)
        self.t, self.t0, self.pieces = t0, t0, []
        self.slow = not chips  # a shattering plays in slow motion, chips in real time
        self.dissolve_s = CHIP_DISSOLVE_S if chips else DISSOLVE_S
        self.fade_at: float | None = (t0 + CHIP_S) if chips else None  # when the dissolving began
        self.root = scene.add_frame(name, show_axes=False)
        for k, cell in enumerate(cells if chips else shatter_cells(wall["hole"].mask, (iu, iz), rng)):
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
            if chips:  # a block the robot hit: knocked back the way the wall came, up a little, tumbling, dropping
                vel = fwd * (0.8 + 0.6 * rng.random()) + left * rng.normal(0, 0.25) + up * (0.6 + 0.6 * rng.random())
                spin = rng.normal(size=3)
                spin *= (3.0 + 3.0 * rng.random()) / (np.linalg.norm(spin) + 1e-9)
            else:
                vel = (travel * (0.7 + 0.4 * rng.random()) - fwd * (2.2 * near + 0.4 * rng.random())  # on through the robot
                       + out * (1.6 * near + 0.5 * rng.random()) + up * (0.8 + 1.6 * near * rng.random()))
                spin = rng.normal(size=3)
                spin *= (2.0 + 7.0 * near * rng.random()) / (np.linalg.norm(spin) + 1e-9)
            handle = scene.add_frame(f"{name}/p{k}", show_axes=False, position=tuple(pos), wxyz=tuple(q_wall))
            mesh = scene.add_mesh_simple(f"{name}/p{k}/mesh", v, f, color=sil.WALL_RGB, flat_shading=True,
                                         cast_shadow=True, receive_shadow=False)
            low = float(-v[:, 2].min())  # how far the piece reaches below its middle (its rest height, roughly)
            self.pieces.append({"h": handle, "m": mesh, "p": pos, "v": vel, "q": q_wall, "w": spin,
                                "low": max(low * 0.6, THICKNESS / 2), "rest": False})

    def fade(self, t: float) -> None:
        """Start dissolving (the next wall is here, or the round is long over)."""
        if self.fade_at is None:
            self.fade_at = t

    def step(self, t: float) -> bool:
        """Advance to the stage time ``t``; False when the pieces are gone (dissolved)."""
        dt = min(max(t - self.t, 0.0), 0.1)
        self.t = t
        age = t - self.t0
        if self.slow:
            dt *= SLOW if age < SLOW_S else SLOW + (1 - SLOW) * min(1.0, (age - SLOW_S) / (SLOW_END_S - SLOW_S))
        if self.fade_at is not None and t >= self.fade_at:
            k = min(1.0, (t - self.fade_at) / self.dissolve_s)
            if k >= 1.0:
                return False
            for piece in self.pieces:
                piece["m"].opacity = float(1.0 - k)
                piece["m"].scale = float(1.0 - 0.7 * k)
                p = piece["p"].copy()
                p[2] -= 0.25 * k
                piece["h"].position = tuple(float(x) for x in p)
            return True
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
        self.carved = None  # what has been knocked out of the shown wall (the hits so far)
        self.chips: list[Debris] = []  # the pieces knocked out of walls the robot went through
        self.chip_n = 0
        self.knocked_for = None  # the wall (id, serial) its blocks were knocked out of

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
            self.mesh, self.shown_id, self.debris, self.chips = None, None, None, []
        w = stage.game.wall
        key = (w["id"], w["serial"]) if w is not None else None
        if w is not None and w.get("shattered") and self.debris_for != key:  # it just broke: pieces instead of the wall
            self._clear_debris()
            self.debris = Debris(scene, w, stage.time)
            self.debris_for = key
        d = self.debris
        if d is not None:
            if stage.time < d.t - 1.0:  # the stage went back (a reset clock): gone at once
                self._clear_debris()
            else:
                if stage.time - d.t0 >= DEBRIS_LIFE_S:
                    d.fade(stage.time)
                if not d.step(stage.time):
                    self._clear_debris()
        self.chips = [c for c in self.chips if c.step(stage.time) or c.remove()]  # dissolved ones gone
        visible = w is not None and w["pos"] > -GONE_PAST and not w.get("shattered")
        if not visible:
            if self.frame.visible:
                self.frame.visible = False
            return
        if self.shown_id != key:
            self._clear()
            self.carved = np.zeros_like(w["hole"].mask)
            v, f = wall_mesh(w["hole"].mask)
            self.mesh = scene.add_mesh_simple("/arena/play_wall/mesh", v, f, color=sil.WALL_RGB, flat_shading=True,
                                              cast_shadow=True, receive_shadow=True)
            self.shown_id = key
        knock = w.get("knock")
        if knock and self.knocked_for != key:  # just hit: the overlapping blocks knocked out, the wall goes on with the gaps
            self.knocked_for = key
            blocks, taken = [], w["hole"].mask.copy()
            for m in knock:
                block = sil.dilate(m, CARVE_CM) & ~taken  # a part's block (not again what another part took)
                if block.sum() > 30:
                    blocks.append(block)
                    taken |= block
            if blocks:
                self.carved = taken & ~w["hole"].mask
                v, f = wall_mesh(taken)
                self.mesh = scene.add_mesh_simple("/arena/play_wall/mesh", v, f, color=sil.WALL_RGB, flat_shading=True,
                                                  cast_shadow=True, receive_shadow=True)
                self.chip_n += 1
                self.chips.append(Debris(scene, w, stage.time, cells=blocks, name=f"/arena/play_chips{self.chip_n}"))
        yaw = w["yaw"]
        c = np.array([math.cos(yaw), math.sin(yaw)])
        xy = w["origin"] + c * w["pos"]
        self.frame.position = (float(xy[0]), float(xy[1]), 0.0)
        self.frame.wxyz = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        past = -w["pos"] - HIDE_PAST  # passing on: fading out towards the camera
        opacity = None if past <= 0 else max(0.0, 1.0 - past / (GONE_PAST - HIDE_PAST))
        if self.mesh is not None and self.mesh.opacity != opacity:
            self.mesh.opacity = opacity
        if not self.frame.visible:
            self.frame.visible = True
