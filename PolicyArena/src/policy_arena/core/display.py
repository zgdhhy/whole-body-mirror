"""Display model: every actor's robot (solid) and, for actors with ``ghost``, its reference pose (translucent),
attached into one MjSpec.

Physics (if any) runs in each actor's own model; this model is only posed (mj_kinematics) for drawing, so robots
never collide with each other and different robots can share one screen. Works on any stage (core/stage.py).
"""

from __future__ import annotations

import warnings

import mujoco
import numpy as np

from policy_arena.core.stage import Stage
from policy_arena.core.ui import palette

GHOST_RGBA = (0.25, 0.55, 1.0, 0.30)
GHOST_ALPHA = 0.32


def ghost_rgba(color: tuple) -> tuple:
    """Translucent, slightly lightened version of an actor colour (so each actor's reference is told apart)."""
    return (*(0.6 * c + 0.4 for c in color[:3]), GHOST_ALPHA)


HIDDEN = np.array([0.0, 0.0, -1000.0])

BASE_XML = """
<mujoco model="policy_arena">
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.4 0.4 0.4" specular="0.1 0.1 0.1"/>
    <map znear="0.01"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="{floor_light}" rgb2="{floor_dark}" width="512" height="512" mark="edge" markrgb="{floor_mark}"/>
    <material name="grid" texture="grid" texrepeat="2 2" texuniform="true" reflectance="0.05"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="{sky_top}" rgb2="{sky_bottom}" width="256" height="256"/>
  </asset>
  <worldbody>
    <light name="top" pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="0"/>
  </worldbody>
</mujoco>
"""


def base_xml() -> str:
    """The display model's world (floor, sky, light) in the shared scene colours (core/ui/palette.py)."""
    top, horizon = palette.sky_pair(palette.NATIVE_HORIZON_BAND, palette.NATIVE_TOP_BAND)
    light, dark, mark = palette.floor_colours()
    # MuJoCo's gradient skybox runs from rgb1 (zenith) to rgb2 (nadir): the horizon is their mean.
    bottom = np.clip(2 * horizon - top, 0, 1)
    return BASE_XML.format(sky_top=palette.mj(top), sky_bottom=palette.mj(bottom), floor_light=palette.mj(light),
                           floor_dark=palette.mj(dark), floor_mark=palette.mj(mark))


def _is_visual(g) -> bool:
    return g.contype == 0 and g.conaffinity == 0


def _robot_subtree(robot, ghost: bool, tint: tuple | None):
    """A fresh copy of the robot's spec reduced to drawable geoms; returns (spec, root body).

    `tint` colours the robot (solid) or the ghost (translucent); an untinted ghost is the default blue."""
    s = robot.fresh_mjspec()
    root = s.body(robot.root_body_full)
    geoms = list(root.find_all(mujoco.mjtObj.mjOBJ_GEOM))
    has_visual = any(_is_visual(g) for g in geoms)
    for g in geoms:
        if has_visual and not _is_visual(g):
            s.delete(g)
            continue
        g.contype = 0
        g.conaffinity = 0
        g.group = 1 if ghost else 2
        if ghost:
            g.material = ""
            g.rgba = ghost_rgba(tint) if tint is not None else GHOST_RGBA
        elif tint is not None:
            g.material = ""
            g.rgba = (*tint, 1.0)
    for site in list(root.find_all(mujoco.mjtObj.mjOBJ_SITE)):
        s.delete(site)
    for cam in list(root.find_all(mujoco.mjtObj.mjOBJ_CAMERA)):
        s.delete(cam)
    for light in list(root.find_all(mujoco.mjtObj.mjOBJ_LIGHT)):
        s.delete(light)
    for key in list(s.keys):  # keyframes are meaningless for the display model
        s.delete(key)
    s.nkey = 0
    # A body whose inertia came from its (now deleted) collision geoms would be massless: the display model is only
    # posed, never stepped, so any positive mass will do.
    s.compiler.boundmass, s.compiler.boundinertia = 1e-4, 1e-8
    return s, root


OPTION_FIELDS = ("timestep", "integrator", "iterations", "ls_iterations", "ccd_iterations", "cone", "solver", "jacobian",
                 "tolerance", "ls_tolerance", "impratio", "noslip_iterations")


def _adopt_options(parent: mujoco.MjSpec, child: mujoco.MjSpec) -> None:
    """attach() reports every option that differs between parent and child; the display model never steps."""
    for f in OPTION_FIELDS:
        try:
            setattr(parent.option, f, getattr(child.option, f))
        except (AttributeError, TypeError):
            pass


class Display:
    """``maps[i][kind]`` / ``geoms[i][kind]``: qpos addresses (robot model -> display model) and display geoms of
    actor i's robot (kind "r") and ghost ("g", only for actors with ``ghost``)."""

    def __init__(self, stage: Stage, tint: bool | None = None):
        self.stage = stage
        self.version = stage.version
        actors = stage.actors
        tint = len(actors) > 1 if tint is None else tint
        spec = mujoco.MjSpec.from_string(base_xml())
        spec.compiler.boundmass, spec.compiler.boundinertia = 1e-4, 1e-8  # see _robot_subtree
        keep = []  # child specs must outlive the compile (only: they hold ~1 GB of processed meshes)
        for i, a in enumerate(actors):
            for kind in self._kinds(a):
                child, root = _robot_subtree(a.robot, ghost=(kind == "g"), tint=a.color if tint else None)
                keep.append(child)
                _adopt_options(spec, child)
                frame = spec.worldbody.add_frame()
                frame.attach_body(root, f"{kind}{i}_", "")
        with warnings.catch_warnings():  # attach() reports option / keyframe merges; irrelevant for drawing
            warnings.simplefilter("ignore")
            self.model = spec.compile()
        del spec, keep
        self.data = mujoco.MjData(self.model)
        m = self.model

        self.maps: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
        self.geoms: list[dict[str, np.ndarray]] = []
        self.root_body: list[int] = []
        for i, a in enumerate(actors):
            rm = a.robot.model
            entry, gentry = {}, {}
            for kind in self._kinds(a):
                src, dst = [], []
                root_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{kind}{i}_{a.robot.root_body_full}")
                fj = m.body_jntadr[root_id]
                src.extend(range(a.robot.free_qadr, a.robot.free_qadr + 7))
                dst.extend(range(m.jnt_qposadr[fj], m.jnt_qposadr[fj] + 7))
                for j, name in zip(a.robot.joint_ids, a.robot.joint_names_full):
                    dj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{kind}{i}_{name}")
                    if dj < 0:
                        continue
                    src.append(rm.jnt_qposadr[j])
                    dst.append(m.jnt_qposadr[dj])
                entry[kind] = (np.array(src), np.array(dst))
                bodies = [b for b in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(f"{kind}{i}_")]
                gentry[kind] = np.where(np.isin(m.geom_bodyid, bodies))[0]
                if kind == "r":
                    self.root_body.append(root_id)
            self.maps.append(entry)
            self.geoms.append(gentry)
        self.show_ghost = True
        self.sync()

    @staticmethod
    def _kinds(actor) -> tuple[str, ...]:
        return ("r", "g") if getattr(actor, "ghost", False) else ("r",)

    def stale(self) -> bool:
        return self.version != self.stage.version

    def shown(self, i: int, kind: str, first: int | None = None) -> bool:
        """Whether actor i's robot ("r") or ghost ("g") is drawn. ``first``: ``first_visible()``, if known."""
        actors = self.stage.actors
        if i >= len(actors):
            return False
        a = actors[i]
        if not (a.visible and a.error is None):
            return False
        if kind == "r":
            return True
        first = self.first_visible() if first is None else first
        return a.ref is not None and self.show_ghost and (self.stage.cfg.layout != "overlay" or first == i)

    def sync(self) -> None:
        """Copy every actor's state and reference pose into the display model (hidden ones are parked below ground)."""
        m, d = self.model, self.data
        first = self.first_visible()
        for i, a in enumerate(self.stage.actors[: len(self.maps)]):
            off = np.array(self.stage.offset(i))
            src, dst = self.maps[i]["r"]
            d.qpos[dst] = a.data.qpos[src]
            d.qpos[dst[:3]] += off if self.shown(i, "r", first) else HIDDEN
            if "g" in self.maps[i]:
                src, dst = self.maps[i]["g"]
                if a.ref is not None:
                    d.qpos[dst] = a.ref.qpos[a.ref_index][src]
                shift = getattr(a, "ghost_shift", None)  # a display-only offset of the ghost (x, y), e.g. to keep it with the robot
                if shift is not None:
                    d.qpos[dst[:2]] += shift[:2]
                d.qpos[dst[:3]] += off if self.shown(i, "g", first) else HIDDEN
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)

    def first_visible(self) -> int:
        for i, a in enumerate(self.stage.actors):
            if a.visible and a.error is None:
                return i
        return -1

    def visible_roots(self) -> list[int]:
        """Display body ids of the visible actors' root bodies."""
        return [self.root_body[i] for i, a in enumerate(self.stage.actors[: len(self.root_body)]) if a.visible and a.error is None]

    def focus_point(self) -> np.ndarray:
        """Mean root position of the visible actors (display frame)."""
        pts = [self.data.xpos[b] for b in self.visible_roots()]
        return np.mean(pts, 0) if pts else np.zeros(3)
