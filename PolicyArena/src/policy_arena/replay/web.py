"""Motion replay web page: the shared web runtime (core/ui/webapp.py) and design (core/ui/static) with replay
commands and a per-frame / whole-clip check snapshot.

``GET /api/live`` streams ``snapshot()``; ``POST /api/command`` takes the shared stage commands plus
``step`` / ``back`` (one frame), ``seek`` {time}, ``problem`` {direction, check?} and imports of robots or motions.
"""
from __future__ import annotations

import math
import time
import weakref
from pathlib import Path
from typing import ClassVar

import mujoco
import numpy as np

from policy_arena.core.diagnostics import ClipCheck
from policy_arena.core.motion import CLIP_SUFFIXES
from policy_arena.core.ui.control import SPEEDS, StageController
from policy_arena.core.ui.dashboard import finite
from policy_arena.core.ui.webapp import WebApp
from policy_arena.replay.puppet import Puppet
from policy_arena.replay.stage import ReplayStage

SCHEMA_VERSION = 1
PAGE = Path(__file__).parent / 'static'
STATIC = {name: PAGE / name for name in ('replay.js', 'replay.css')}
RATES = (None, 30.0, 50.0, 60.0, 100.0, 120.0)  # playback rates offered by the page (None: each clip's own)
TIMELINE_BINS = 480

# Timelines and problem segments depend only on the clip check: computed once per check.
_CLIP_VIEWS: weakref.WeakKeyDictionary[ClipCheck, dict] = weakref.WeakKeyDictionary()


def clip_view(check: ClipCheck) -> dict:
    view = _CLIP_VIEWS.get(check)
    if view is None:
        view = _CLIP_VIEWS[check] = finite({"summary": check.summary(), "timeline": check.timeline(TIMELINE_BINS),
                                            "segments": check.segments()})
    return view


def joint_rows(p: Puppet) -> list[dict]:
    r, m = p.robot, p.robot.model
    q = p.data.qpos[r.qadr]
    excess = np.maximum(np.maximum(r.joint_range[:, 0] - q, q - r.joint_range[:, 1]), 0.0)
    ref_q = p.ref.joint_pos[p.frame] if p.ref is not None else q
    return [{"name": name, "unit": "rad" if m.jnt_type[r.joint_ids[i]] == mujoco.mjtJoint.mjJNT_HINGE else "m",
             "position": float(ref_q[i]), "lower": float(r.joint_range[i, 0]), "upper": float(r.joint_range[i, 1]),
             "velocity": float(p.ref.joint_vel[p.frame, i]) if p.ref is not None else None,
             "excess": float(excess[i]) if excess[i] > 1e-4 else 0.0}
            for i, name in enumerate(r.joint_names)]


def robot_snapshot(p: Puppet) -> dict:
    spec = p.robot.spec
    row = {"id": p.id, "name": p.name, "robot": p.robot.name, "variant": p.robot.variant,
           "mjcf": str(spec.mjcf) if spec.mjcf else None,
           "color": '#' + ''.join(f'{round(channel * 255):02x}' for channel in p.color),
           "visible": p.visible, "error": p.error, "episode": p.episode,
           "frame": p.frame if p.ref is not None else None, "frames": p.ref.T if p.ref is not None else 0,
           "fps": p.ref.fps if p.ref is not None else None, "duration": p.ref.last * p.control_dt if p.ref is not None else 0,
           "joint_count": len(p.robot.joint_names), "mass": float(p.robot.model.body_subtreemass[p.robot.root_body_id]),
           "check": None, "summary": None, "timeline": None, "segments": [], "joints": []}
    if p.check is not None and p.error is None:
        row.update(clip_view(p.check))
        row["check"] = p.frame_check()
        row["joints"] = joint_rows(p)
    return row


class ReplayController(StageController):
    SUFFIXES: ClassVar[dict[str, tuple[str, ...]]] = {'robot': ('.yaml', '.yml', '.xml'), 'motions': CLIP_SUFFIXES}
    TITLE = 'Motion Replay'
    NOUN = 'Robot'
    SETTINGS: ClassVar[dict[str, object]] = {**StageController.SETTINGS, 'fps': RATES}

    def __init__(self, stage: ReplayStage, lang: str = 'zh', file_dialog: str = 'auto'):
        super().__init__(stage, lang, file_dialog, SPEEDS)
        self.replay = stage

    def playback(self) -> dict:
        return {**super().playback(), 'fps': self.replay.cfg.fps}

    def command(self, name, payload: dict) -> dict | None:
        st = self.replay
        if name in ('step', 'back'):
            self.clock.paused = True
            st.step_by(1 if name == 'step' else -1)
        elif name == 'seek':
            t = payload.get('time')
            if type(t) not in (int, float) or not math.isfinite(t):
                raise ValueError('time must be a number of seconds.')
            st.seek(t)
        elif name == 'problem':
            direction, check = payload.get('direction', 1), payload.get('check')
            if direction not in (1, -1) or check not in (None, 'joint', 'floor', 'self'):
                raise ValueError('Invalid problem search.')
            t = st.problem_at(direction, check)
            if t is None:
                return {'ok': True, 'found': False}
            self.clock.paused = True
            st.seek(t)
            return {'ok': True, 'found': True, 'time': t}
        else:
            return None
        return {'ok': True}

    def apply_setting(self, key: str, value) -> None:
        if key == 'fps':
            self.replay.set_fps(value)
        else:
            super().apply_setting(key, value)

    def import_resource(self, kind: str, reference: str, payload: dict) -> dict:
        if kind == 'robot':
            p = self.replay.add_robot(reference)
            return {'ok': True, 'robot': p.id, 'message': p.name, 'warning': p.error}
        before = len(self.replay.actors)
        source = self.replay.add_motions(reference)
        found = [p.name for p in self.replay.actors[before:]]
        return {'ok': True, 'message': f'{source.label} ({len(source)})' + (f' · {found[0]}' if found else ''),
                'robot': self.replay.actors[before].id if found else None}


class ReplayWeb(WebApp):
    log_tag = 'replay'
    banner = 'motion replay'
    frame_on_change = True

    def __init__(self, stage: ReplayStage, host: str = '127.0.0.1', port: int = 8080, lang: str = 'zh',
                 file_dialog: str = 'auto'):
        self.replay = stage
        self.controller = ReplayController(stage, lang, file_dialog)
        super().__init__(stage, host, port, PAGE / 'replay.html', STATIC, 'motion-replay-report.json', 'Motion Replay Scene')

    def snapshot(self) -> dict:
        st = self.replay
        source = st.source
        robots = [robot_snapshot(p) for p in st.puppets]
        return finite({
            "schema_version": SCHEMA_VERSION, "timestamp": time.time(),
            "clip": {"name": st.clip_name, "source": source.label if source else '', "source_index": st.src_idx,
                     "index": st.clip_idx, "count": len(source) if source else 0, "time": st.time, "duration": st.duration},
            "playback": self.controller.playback(), "runtime": dict(self._runtime), "robots": robots,
            "sources": [{"name": item.label, "clips": item.names} for item in st.sources],
            "messages": list(st.messages[-20:]), "events": list(st.events),
            "rates": [rate for rate in RATES], "speeds": list(SPEEDS),
            "units": {"distance": "m", "angle": "rad"},
        })
