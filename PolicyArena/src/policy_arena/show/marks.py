"""Ground marks of the retargeted root (root translation on): where the reference's root projects onto the floor
now (a flat disc) and the trail of that projection over the last seconds,
so the person's movement as the robot is asked to follow it can be read off the floor.

Display only: the reference itself is unchanged. Drawn under ``/arena`` so follow mode shifts them with the scene.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

COLOR = np.array([18, 168, 160])  # teal: next to the ghost's blue, but told apart
FLOOR = np.array([236, 238, 241])
DISC_RADIUS = 0.07
LIFT = 0.004  # above the floor (z-fighting)
TRAIL_S = 6.0  # trail length (s)
TRAIL_STEP_S = 0.05  # one trail point per this much simulated time
JUMP_M = 1.0  # a jump of the projection (re-entry, recenter) starts a new trail


def disc_mesh(radius: float = DISC_RADIUS, ring: float = 0.012, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """A flat disc with a darker-looking rim: a filled centre and a ring (both in the z = 0 plane)."""
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    inner = np.stack([c * radius * 0.45, s * radius * 0.45, np.zeros(n)], 1)
    ring_in = np.stack([c * (radius - ring), s * (radius - ring), np.zeros(n)], 1)
    ring_out = np.stack([c * radius, s * radius, np.zeros(n)], 1)
    vertices = np.concatenate([[[0.0, 0.0, 0.0]], inner, ring_in, ring_out])
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([0, 1 + i, 1 + j])  # centre fan
        a0, a1, b0, b1 = 1 + n + i, 1 + n + j, 1 + 2 * n + i, 1 + 2 * n + j
        faces += [[a0, b0, b1], [a0, b1, a1]]  # ring
    return vertices.astype(np.float32), np.array(faces, dtype=np.uint32)


class RootMarks:
    def __init__(self, server):
        self.server = server
        self.trail: deque = deque(maxlen=int(TRAIL_S / TRAIL_STEP_S) + 1)
        self._last_t: float | None = None
        self._resets: int | None = None
        self._handles: dict = {}

    def _create(self) -> None:
        scene = self.server.scene
        v, f = disc_mesh()
        self._handles = {
            "disc": scene.add_mesh_simple("/arena/root_mark/disc", v, f, color=tuple(int(x) for x in COLOR), opacity=0.9,
                                          flat_shading=True, side="double", cast_shadow=False, receive_shadow=False,
                                          visible=False),
            "trail": scene.add_point_cloud("/arena/root_mark/trail", np.zeros((1, 3), np.float32),
                                           np.zeros((1, 3), np.uint8), point_size=0.03, point_shape="circle",
                                           point_shading="flat", visible=False),
        }

    def _hide(self) -> None:
        for h in self._handles.values():
            if h.visible:
                h.visible = False

    def update(self, stage, rebuilt: bool) -> None:
        """Call with ``stage.lock`` held, after the scene was posed (``rebuilt``: the scene was rebuilt)."""
        if rebuilt or not self._handles:
            self._create()
        s, a = stage.session, stage.agent
        bridge = getattr(stage, "bridge", None)
        on = (s is not None and a is not None and a.ref is not None and a.ref.T > 0 and bridge is not None
              and bool(getattr(bridge.options, "root_translation", False)) and s.mode in ("entering", "live"))
        if s is not None and s.resets != self._resets:
            self._resets = s.resets
            self.trail.clear()
        if not on:
            self.trail.clear()
            self._last_t = None
            self._hide()
            return
        root = np.asarray(a.ref.root_pos[a.ref_index], dtype=np.float64) + np.asarray(stage.offset(0))
        shift = getattr(a, "ghost_shift", None)
        if shift is not None:
            root[:2] += shift[:2]
        ground = np.array([root[0], root[1], LIFT])
        if self.trail and np.linalg.norm(ground[:2] - self.trail[-1][:2]) > JUMP_M:
            self.trail.clear()
        if self._last_t is None or stage.time < self._last_t or stage.time - self._last_t >= TRAIL_STEP_S:
            self.trail.append(ground.copy())
            self._last_t = stage.time
        h = self._handles
        h["disc"].position = tuple(ground)
        pts = np.array(self.trail, dtype=np.float32)
        age = np.linspace(1.0, 0.0, len(pts))[:, None]  # oldest -> newest
        h["trail"].points = pts
        h["trail"].colors = np.round(COLOR * (1 - 0.75 * age) + FLOOR * (0.75 * age)).astype(np.uint8)
        for handle in h.values():
            if not handle.visible:
                handle.visible = True
