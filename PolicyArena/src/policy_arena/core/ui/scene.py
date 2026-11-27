"""MuJoCo geometry and viser scene streaming for any stage (core/stage.py), independent of any dashboard.

``SceneView`` owns everything a browser scene needs: the world (floor, sky, lights), the display model rebuilt when
the stage's actors change, follow mode and a "best view" camera. ``SceneSync`` streams one display model.
"""

from __future__ import annotations

import mujoco
import numpy as np
import trimesh
import viser
from PIL import Image

from policy_arena.core.display import Display
from policy_arena.core.stage import Stage
from policy_arena.core.ui import palette

# The colours come from core/ui/palette.py, shared with the native window (display.BASE_XML).
FLOOR_TILE = 1.0  # metres per checker texture (2 x 2 squares)
FLOOR_SIZE = 60.0
DEFAULT_RGBA = np.array([0.5, 0.5, 0.5, 1.0])


def _u8(c) -> np.ndarray:
    return np.array([round(255 * v) for v in c], dtype=np.uint8)


FLOOR_UNDERSIDE_ALPHA = 0.45  # how much of the floor a camera below it sees: a tinted glass, not a wall


def _checker_image(n: int = 256) -> np.ndarray:
    h = n // 2
    img = np.empty((n, n, 3), np.uint8)
    light, dark, mark = palette.floor_colours()
    img[:] = _u8(light)
    img[:h, :h] = img[h:, h:] = _u8(dark)
    img[0, :] = img[:, 0] = _u8(mark)
    return img


def _floor_quad(faces: list[list[int]], material: trimesh.visual.material.PBRMaterial) -> trimesh.Trimesh:
    s = FLOOR_SIZE / 2
    v = np.array([[-s, -s, 0], [s, -s, 0], [s, s, 0], [-s, s, 0]], dtype=np.float64)
    mesh = trimesh.Trimesh(v, np.array(faces), process=False)
    mesh.visual = trimesh.visual.TextureVisuals(uv=v[:, :2] / FLOOR_TILE, material=material)
    return mesh


def checker_floor() -> trimesh.Trimesh:
    """The floor seen from above: opaque, facing up (single-sided, so it is culled from below)."""
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(_checker_image()), metallicFactor=0.0, roughnessFactor=0.85
    )
    return _floor_quad([[0, 1, 2], [0, 2, 3]], mat)


def floor_underside() -> trimesh.Trimesh:
    """The floor seen from below: the same checker facing down, translucent, so the scene above shows through it."""
    img = np.dstack([_checker_image(), np.full((256, 256), round(255 * FLOOR_UNDERSIDE_ALPHA), np.uint8)])
    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(img, "RGBA"), metallicFactor=0.0, roughnessFactor=1.0, alphaMode="BLEND"
    )
    return _floor_quad([[0, 2, 1], [0, 3, 2]], mat)


def sky_gradient(h: int = 256) -> np.ndarray:
    """The browser scene's background image (top row first)."""
    return palette.sky_image(512, h)


def geom_mesh(m: mujoco.MjModel, g: int) -> trimesh.Trimesh | None:
    t = int(m.geom_type[g])
    s = m.geom_size[g]
    G = mujoco.mjtGeom
    if t == int(G.mjGEOM_MESH):
        mid = m.geom_dataid[g]
        v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        return trimesh.Trimesh(m.mesh_vert[v0 : v0 + nv].copy(), m.mesh_face[f0 : f0 + nf].copy(), process=False)
    if t == int(G.mjGEOM_SPHERE):
        return trimesh.creation.icosphere(subdivisions=2, radius=s[0])
    if t == int(G.mjGEOM_CAPSULE):
        return trimesh.creation.capsule(radius=s[0], height=2 * s[1], count=[12, 12])
    if t == int(G.mjGEOM_CYLINDER):
        return trimesh.creation.cylinder(radius=s[0], height=2 * s[1], sections=16)
    if t == int(G.mjGEOM_BOX):
        return trimesh.creation.box(extents=2 * s)
    if t == int(G.mjGEOM_ELLIPSOID):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        mesh.apply_scale(s)
        return mesh
    return None  # planes are drawn as a grid; hfields / sdf are not supported


def geom_rgba(m: mujoco.MjModel, g: int) -> np.ndarray:
    rgba = m.geom_rgba[g]
    mat = m.geom_matid[g]
    if mat >= 0 and np.allclose(rgba, DEFAULT_RGBA):
        return m.mat_rgba[mat]
    return rgba


class SceneSync:
    """One viser frame per drawable body of the display model; geoms merged per (body, colour)."""

    def __init__(self, server: viser.ViserServer, display: Display):
        self.server = server
        self.display = display
        m = display.model
        self.frames: dict[int, viser.FrameHandle] = {}
        self.body_actor: dict[int, tuple[int, str]] = {}
        for i, gm in enumerate(display.geoms):
            for kind, geoms in gm.items():
                for g in geoms:
                    self.body_actor[int(m.geom_bodyid[g])] = (i, kind)
        groups: dict[tuple, list] = {}
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b not in self.body_actor:
                continue
            mesh = geom_mesh(m, g)
            if mesh is None:
                continue
            T = np.eye(4)
            T[:3, :3] = _quat_mat(m.geom_quat[g])
            T[:3, 3] = m.geom_pos[g]
            mesh.apply_transform(T)
            rgba = tuple(np.round(geom_rgba(m, g), 3))
            groups.setdefault((b, rgba), []).append(mesh)
        for (b, rgba), meshes in groups.items():
            if b not in self.frames:
                i, kind = self.body_actor[b]
                self.frames[b] = server.scene.add_frame(f"/arena/actors/a{i}{kind}/b{b}", show_axes=False)
            merged = trimesh.util.concatenate(meshes)
            server.scene.add_mesh_simple(
                f"/arena/actors/a{self.body_actor[b][0]}{self.body_actor[b][1]}/b{b}/m{abs(hash(rgba)) % 10**8}",
                np.asarray(merged.vertices, dtype=np.float32), np.asarray(merged.faces, dtype=np.uint32),
                color=tuple(int(255 * c) for c in rgba[:3]), opacity=float(rgba[3]) if rgba[3] < 1 else None,
                cast_shadow=rgba[3] >= 1,
            )

    def update(self) -> None:
        d = self.display.data
        first = self.display.first_visible()
        with self.server.atomic():
            for b, fr in self.frames.items():
                i, kind = self.body_actor[b]
                vis = self.display.shown(i, kind, first)
                fr.visible = vis
                if vis:
                    fr.position = d.xpos[b].copy()
                    fr.wxyz = d.xquat[b].copy()

    def remove(self) -> None:
        self.server.scene.reset()


def _quat_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


class SceneView:
    """A stage drawn in a viser server: world, display model (rebuilt when the actors change) and camera helpers.

    Follow mode never writes the browser camera (that fights the user's orbit drag): it shifts the whole scene under
    ``/arena`` so the actors stay put in front of a camera the user controls freely; the anchor is where they sit
    in the displayed scene. Lights stay fixed in ``/world`` so shadows stay centred on the followed actors.
    Call ``refresh`` and the camera helpers with ``stage.lock`` held.
    """

    def __init__(self, server: viser.ViserServer, stage: Stage):
        self.server = server
        self.stage = stage
        self.display: Display | None = None
        self.scene: SceneSync | None = None
        self.follow_offset = np.zeros(3)
        self._follow_anchor = None
        # best_view's framing: nearest distance (m), height above the floor it looks at (m), angle from above (deg)
        self.view_distance = 3.2
        self.view_look_height = 0.5
        self.view_elevation_deg = 18.0
        self.view_margin = 0.8  # m around the row of robots the view keeps in frame
        server.initial_camera.look_at = (0.0, 0.0, 0.75)
        server.initial_camera.position = (3.0, 3.0, 3.75)
        self.setup_world()

    def setup_world(self) -> None:
        scene = self.server.scene
        scene.set_up_direction("+z")
        scene.configure_default_lights(enabled=False)
        scene.configure_environment_map(None)
        scene.set_background_image(sky_gradient())
        self.root = scene.add_frame("/arena", show_axes=False, position=tuple(-self.follow_offset))
        scene.add_mesh_trimesh("/arena/floor", checker_floor(), cast_shadow=False, receive_shadow=True)
        scene.add_mesh_trimesh("/arena/floor_underside", floor_underside(), cast_shadow=False, receive_shadow=False)
        scene.add_light_ambient("/world/ambient", intensity=0.45)
        scene.add_light_hemisphere("/world/hemi", sky_color=(255, 255, 255), ground_color=(120, 120, 130), intensity=0.7)
        scene.add_light_directional("/world/top", intensity=2.4, cast_shadow=True, position=(1.0, -1.5, 6.0))
        scene.add_light_directional("/world/fill", intensity=0.6, cast_shadow=False, position=(-3.0, 4.0, 2.0))

    def refresh(self, ghost: bool, follow: bool, dt: float) -> bool:
        """Pose the scene after the stage moved; returns True when it was rebuilt (the actors changed)."""
        rebuilt = False
        if self.display is None or self.display.stale():
            if self.scene is not None:
                self.scene.remove()
                self.setup_world()
            self.display = Display(self.stage)
            self.scene = SceneSync(self.server, self.display)
            rebuilt = True
        self.display.show_ghost = ghost
        self.display.sync()
        tracked = any(a.visible and a.error is None for a in self.stage.actors)
        self.update_follow(self.display.focus_point(), follow and tracked, dt)
        with self.server.atomic():  # actors and scene shift land in the same browser frame
            self.scene.update()
            self.root.position = tuple(-self.follow_offset)
        return rebuilt

    def settled_offset(self) -> np.ndarray:
        """The scene's follow offset (xy) once following settles: it eases there after a jump, so a view framed with
        it still holds the actors when the floor stops sliding."""
        if self._follow_anchor is None or self.display is None:
            return self.follow_offset[:2].copy()
        focus = self.display.focus_point()
        return np.array([focus[0], focus[1]]) - self._follow_anchor[:2]

    def reset_follow(self) -> None:
        """The scene as at the start: no follow offset; following anchors the actors where they stand now."""
        self.follow_offset = np.zeros(3)
        self._follow_anchor = None

    def update_follow(self, focus: np.ndarray, follow: bool, dt: float) -> None:
        """Ease the scene offset so the actors' mean root stays at the anchor.

        Turning follow off freezes the offset (nothing jumps); turning it on anchors the
        actors where they currently appear, so a view the user set up is kept."""
        if not follow:
            self._follow_anchor = None
            return
        focus = np.array([focus[0], focus[1], 0.0])
        if self._follow_anchor is None:
            self._follow_anchor = focus - self.follow_offset
        gap = focus - self._follow_anchor - self.follow_offset
        if np.linalg.norm(gap) > 1.0:  # clip change / restart: jump instead of sliding the floor across
            self.follow_offset = self.follow_offset + gap
        else:
            self.follow_offset = self.follow_offset + (1.0 - np.exp(-8.0 * dt)) * gap

    def best_view(self) -> tuple[np.ndarray, np.ndarray] | None:
        """A camera (position, look_at) that frames every visible actor from straight in front.

        Looks at the actors' centre just below the hips along their mean heading (the camera faces the robots'
        fronts; side-by-side lanes run across the view), slightly from above, far enough back to fit the whole row."""
        if self.display is None:
            return None
        roots = self.display.visible_roots()
        if not roots:
            return None
        data = self.display.data
        points = np.array([data.xpos[b][:2] for b in roots]) - self.settled_offset()  # where they come to rest
        center = points.mean(0)
        headings = []
        for b in roots:
            w, x, y, z = data.xquat[b]
            headings.append(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        heading = np.arctan2(np.mean(np.sin(headings)), np.mean(np.cos(headings)))
        azimuth = heading  # the camera sits in front of the robots, looking back at them
        half_width = float(np.max(np.linalg.norm(points - center, axis=1))) + self.view_margin
        distance = max(self.view_distance, 1.15 * half_width / np.tan(np.radians(25)))
        elevation = np.radians(self.view_elevation_deg)
        look_at = np.array([center[0], center[1], self.view_look_height])
        direction = np.array([np.cos(azimuth) * np.cos(elevation), np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
        return look_at + distance * direction, look_at

    def apply_view(self, position: np.ndarray, look_at: np.ndarray, clients=None) -> None:
        """Move the cameras of ``clients`` (default: every connected browser)."""
        for client in (clients if clients is not None else self.server.get_clients().values()):
            try:
                with client.atomic():
                    # Position first: viser's position setter drags look_at along by the same offset.
                    client.camera.position = position
                    client.camera.look_at = look_at
            except (RuntimeError, KeyError):
                pass  # A browser disconnected between the client listing and the camera update.
