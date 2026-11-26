"""The wall game and the pose capture, stepped by the play stage at the control rate (stage lock held).

Game: a round is a queue of holes. Starting it starts the stage's round (the robot follows the person from then on,
until the game ends or is stopped). A wall appears only while the robot follows the person, ``START_DIST`` m in front
of the robot (along the robot's heading then, through its position) and comes at the chosen speed. While its slab overlaps the
robot along that heading, the robot's silhouette on the wall is accumulated every step; the parts of it on the solid
wall are hits. Score = 100 * (1 - hit area / silhouette area): how much of the robot went through the hole. Once
a wall has passed, the robot is reset onto its stand at the centre (it re-enters the stream while the score shows).

Capture: a round too (the robot follows while recording). Every control step's robot pose (the simulated robot: a
pose it can hold) and every camera image while recording; reviewed afterwards on the page, picked frames are dilated and saved to the hole library.
"""

from __future__ import annotations

import random
import time

import numpy as np

from policy_arena.core.math_utils import yaw_of
from policy_arena.play import silhouette as sil
from policy_arena.play.holes import LEVELS, HoleStore, png_bytes
from policy_arena.show.bridge import unpack_camera

START_DIST = 8.0  # m in front of the robot where a wall appears
THICKNESS = 0.12  # m
SPEEDS = {"slow": 0.8, "normal": 1.2, "fast": 1.8}  # m/s
RESULT_S = 2.5  # the score stays up this long before the next wall
GRADES = ((98, "perfect"), (92, "great"), (80, "pass"), (0, "crash"))
MAX_COUNT = 20
VIEW_EVERY = 2  # steps between silhouettes for the page's wall view (25 Hz)
CAPTURE_MAX_S = 60.0
REVIEW_STRIDE = 5  # frames between the review timeline's stops (10 Hz)


def grade(score: float) -> str:
    return next(name for floor, name in GRADES if score >= floor)


class Game:
    def __init__(self, stage):
        self.stage = stage
        self.state = "idle"  # idle | running | done
        self.queue: list[str] = []
        self.index = 0
        self.speed_name = "normal"
        self.mode = None  # {"hole": id} or {"level": ...}
        self.results: list[dict] = []
        self.result_images: dict[int, bytes] = {}
        self.wall: dict | None = None
        self.phase = None  # ready (waiting for the robot to follow) | approach | result
        self._phase_at = 0.0
        self._steps = 0
        self.view: dict = {"version": 0}
        self.fit: float | None = None
        self.games = 0

    # ------------------------------------------------------------------ commands

    def start(self, holes: HoleStore, hole: str | None = None, level: str | None = None, count: int = 5,
              speed: str = "normal") -> None:
        if speed not in SPEEDS:
            raise ValueError("速度只能是慢 / 中 / 快。")
        if hole:
            holes.load(hole)  # checks it
            queue = [hole]
            self.mode = {"hole": hole}
        else:
            level = level or "all"
            if level != "all" and level not in LEVELS:
                raise ValueError("未知的等级。")
            if type(count) is not int or not 1 <= count <= MAX_COUNT:
                raise ValueError(f"墙数要在 1 到 {MAX_COUNT} 之间。")
            pool = holes.ids(level)
            if not pool:
                raise ValueError("这个等级还没有空隙，先去「采集」里做几个。")
            queue = []
            for _ in range(count):  # random, no hole twice in a row when there is a choice
                choices = [h for h in pool if not queue or h != queue[-1]] or pool
                queue.append(random.choice(choices))
            self.mode = {"level": level}
        self.queue, self.index, self.speed_name = queue, 0, speed
        self.results, self.result_images = [], {}
        self.state, self.wall, self.phase = "running", None, "ready"
        self.games += 1
        self.stage.log(f"game {self.games}: {len(queue)} wall(s), {speed}", "info")
        self.stage.begin_round("game")

    def stop(self) -> None:
        if self.state == "running":
            self.stage.log("game stopped", "info")
            self.stage.end_round("game stopped")
        self.state = "idle" if not self.results else "done"
        self.wall, self.phase = None, None

    # ------------------------------------------------------------------ per step

    def _spawn(self) -> None:
        a, holes = self.stage.agent, self.stage.holes
        hole_id = self.queue[self.index]
        hole = holes.load(hole_id)
        r = a.robot
        yaw = yaw_of(r.root_quat(a.data))
        self.wall = {"id": hole_id, "hole": hole, "origin": r.root_pos(a.data)[:2].copy(), "yaw": yaw,
                     "pos": START_DIST, "speed": SPEEDS[self.speed_name], "seen": None, "hits": None,
                     "inside": False, "done": False, "serial": self.stage.time}
        self.phase, self._phase_at = "approach", self.stage.time

    def tick(self, dt: float) -> None:
        a, s = self.stage.agent, self.stage.silhouette
        self._steps += 1
        w = self.wall if self.state == "running" else None
        if self.state == "running" and w is None:
            if self.index >= len(self.queue):
                self.state, self.phase = "done", None
                self.stage.log(f"game over: {self.total():.0f} points", "info")
                self.stage.end_round("game over")
            elif self.stage.following:
                self._spawn()
                w = self.wall
            else:
                self.phase = "ready"
        if w is not None:
            w["pos"] -= w["speed"] * dt
            origin, yaw = w["origin"], w["yaw"]
        else:
            origin, yaw = a.robot.root_pos(a.data)[:2], yaw_of(a.robot.root_quat(a.data))
        scoring = w is not None and not w["done"]
        if not scoring and self._steps % VIEW_EVERY:
            self._after(w)
            return
        polys, extent = s.polygons(a.data, origin, yaw)
        if scoring:
            figure = sil.rasterize(polys)
            solid = ~w["hole"].mask
            slab = (w["pos"] - THICKNESS / 2, w["pos"] + THICKNESS / 2)
            inside = slab[0] <= extent[1] and slab[1] >= extent[0]
            if inside:
                w["seen"] = figure if w["seen"] is None else (w["seen"] | figure)
                hit = figure & solid
                w["hits"] = hit if w["hits"] is None else (w["hits"] | hit)
                w["inside"] = True
            elif w["inside"] or slab[1] < extent[0]:  # through the robot (or past it without overlapping: no body?)
                self._score(w)
            area = int(figure.sum())
            self.fit = 1.0 - float((figure & solid).sum()) / area if area else None
        elif w is None:
            self.fit = None
        if self._steps % VIEW_EVERY == 0:
            px = np.round(sil.to_pixels(polys)).astype(int)
            self.view = {"version": self.view["version"] + 1, "polys": px.reshape(len(px), -1).tolist(),
                         "wall": w["id"] if w else None, "fit": self.fit,
                         "dist": float(w["pos"] - extent[1]) if w and not w["done"] else None,
                         "phase": self.phase, "result": self.results[-1]["n"] if w and w["done"] and self.results else None}
        self._after(w)

    def _after(self, w) -> None:
        if w is not None and w["done"] and self.stage.time - self._phase_at >= RESULT_S:
            self.wall, self.phase = None, None
            self.index += 1

    def _score(self, w) -> None:
        seen = w["seen"] if w["seen"] is not None else np.zeros((sil.ROWS, sil.COLS), bool)
        hits = w["hits"] if w["hits"] is not None else np.zeros_like(seen)
        area = int(seen.sum())
        score = 100.0 * (1.0 - hits.sum() / area) if area else 0.0
        n = len(self.results) + 1
        result = {"n": n, "hole": w["id"], "score": round(score, 1), "grade": grade(score),
                  "hit_cm2": round(float(hits.sum()) * (sil.RES * 100) ** 2)}
        self.results.append(result)
        self.result_images[n] = png_bytes(sil.hole_image(w["hole"].mask, seen, hits))
        w["done"] = True
        self.phase, self._phase_at = "result", self.stage.time
        self.stage.log(f"wall {n} ({w['id']}): {result['score']:.0f} points, {result['grade']}", "info")
        if self.index + 1 >= len(self.queue):  # the last wall: stop following first, so the robot stays at the centre
            self.stage.end_round("game over")
        self.stage.reset_robot("wall passed")

    # ------------------------------------------------------------------ state

    def total(self) -> float:
        return sum(r["score"] for r in self.results) / len(self.results) if self.results else 0.0

    def snapshot(self) -> dict:
        w = self.wall
        return {"state": self.state, "mode": self.mode, "speed": self.speed_name, "count": len(self.queue),
                "index": self.index, "phase": self.phase, "wall": w["id"] if w else None,
                "results": self.results, "total": round(self.total(), 1) if self.results else None,
                "queue": list(self.queue), "speeds": dict(SPEEDS), "max_count": MAX_COUNT,
                "grades": [{"min": floor, "grade": name} for floor, name in GRADES]}


class Capture:
    def __init__(self, stage):
        self.stage = stage
        self.state = "idle"  # idle | recording | review
        self.t0 = 0.0
        self.times: list[float] = []
        self.qpos: list[np.ndarray] = []
        self.live: list[bool] = []
        self.latency: list[float] = []  # s from the camera image to the robot's pose of the frame
        self.images: list[tuple[float, bytes]] = []
        self._camera_version = None
        self.started_wall: float | None = None

    def start(self) -> None:
        self.state = "recording"
        self.t0 = self.stage.time
        self.times, self.qpos, self.live, self.latency, self.images = [], [], [], [], []
        self._camera_version = None
        self.started_wall = time.time()
        self.stage.log("capture started", "info")
        self.stage.begin_round("capture")

    def stop(self) -> None:
        if self.state != "recording":
            return
        self.state = "review" if self.qpos else "idle"
        self.stage.end_round("capture stopped")
        self.stage.log(f"capture stopped: {len(self.qpos) * self.stage.agent.control_dt:.1f} s", "info")

    def discard(self) -> None:
        self.state = "idle"
        self.times, self.qpos, self.live, self.latency, self.images = [], [], [], [], []

    def tick(self) -> None:
        if self.state != "recording":
            return
        st, a, s = self.stage, self.stage.agent, self.stage.session
        t = st.time - self.t0
        self.times.append(t)
        self.qpos.append(a.data.qpos.copy())
        self.live.append(s is not None and s.mode == "live" and not s.lost)
        snap_ms = s.delay_ms + float((st.bridge.stats if st.bridge else {}).get("capture_to_pose_ms") or 0.0) if s else 0.0
        self.latency.append(snap_ms / 1000)
        image = st.bridge.camera() if st.bridge is not None else None
        if image is not None and image[0] != self._camera_version:
            self._camera_version = image[0]
            try:
                self.images.append((t, unpack_camera(image[1])[2]))
            except ValueError:
                pass
        if t >= CAPTURE_MAX_S:
            self.stop()

    def check(self, index) -> int:
        if self.state != "review" or type(index) is not int or not 0 <= index < len(self.qpos):
            raise ValueError("请选择本次采集里的一帧。")
        return index

    def camera_at(self, index: int) -> bytes | None:
        """The camera image the robot's pose of frame ``index`` came from (its latency earlier)."""
        if not self.images:
            return None
        t = self.times[index] - self.latency[index]
        times = np.array([i[0] for i in self.images])
        return self.images[int(np.argmin(np.abs(times - t)))][1]

    def snapshot(self) -> dict:
        n = len(self.qpos)
        dt = self.stage.agent.control_dt if self.stage.agent else 0.02
        live = self.live[::REVIEW_STRIDE]
        return {"state": self.state, "frames": n, "duration": n * dt, "max_s": CAPTURE_MAX_S,
                "stride": REVIEW_STRIDE, "dt": dt, "images": len(self.images),
                "live": "".join("1" if v else "0" for v in live) if self.state == "review" else "",
                "started": self.started_wall}


def figure_from_qpos(silhouette, robot, qpos) -> np.ndarray:
    """The silhouette of a robot pose, canonical (over the origin, facing +x)."""
    d = silhouette.pose(sil.canonical_qpos(robot, qpos))
    return sil.rasterize(silhouette.polygons(d, (0.0, 0.0), 0.0)[0])
