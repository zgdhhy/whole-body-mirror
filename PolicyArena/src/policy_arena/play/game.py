"""The wall game and the pose capture, stepped by the play stage at the control rate (stage lock held).

Game: a round is a queue of holes. Starting it starts the stage's round (the robot follows the person from then on,
until the game ends or is stopped). A wall appears only while the robot follows the person, ``START_DIST`` m in front
along the camera's frame (session.py: the frame the person and the ghost are in, never the robot's): from its
forward (+x, where a person facing the camera looks), through its origin (where the stand and the ghost are), and comes
at the chosen speed. The robot's own drift off the origin is its own (the silhouette is taken where it is). While its slab overlaps the
robot along that heading the wall is judged once, at the contact (the first step the slab reaches the robot): the
robot's silhouette on the wall then is the score, the result picture and the outline the page keeps showing (what the
robot does after, staggering or flying, changes none of it); the parts of it on the solid
wall are hits, but for a ``TOLERANCE_CM`` band along the hole's edge (centimetres of retargeting and tracking
jitter are not the player's). Score = 100 * (1 - hit area / silhouette area): how much of the robot went through. Once
a wall has passed, the robot is reset onto its stand at the centre (it re-enters the stream while the score shows).
A wall the robot meets with a quarter or more of itself out of the hole (``SHATTER_FIT``) shatters at once: scored by
the pose at the contact, the pieces flying (scene.py), the robot knocked back (stage.knock_back) and reset after.

Two kinds of round: match (random walls of a level, or one hole) and ranked (the library's ranked set, its speed; a
finished one goes on the set's board). A round's holes are loaded when it starts (a random pool drops the ones that
cannot be read; a chosen hole or the ranked set refuses to start) and kept for it: the library may change meanwhile.
Each wall also records how the player got there (the fit along the approach, when they were in place for good:
``ready_s`` before the contact) and which body parts hit; a round ends with a report (``report``) for the page's
summary.

Capture: a round too (the robot follows while recording). Every control step's robot pose (the simulated robot: a
pose it can hold) and every camera image while recording; reviewed afterwards on the page, picked frames are dilated and saved to the hole library.
"""

from __future__ import annotations

import random
import time

import numpy as np

from policy_arena.play import silhouette as sil
from policy_arena.play.holes import LEVELS, Hole, HoleStore, png_bytes
from policy_arena.show.bridge import unpack_camera

START_DIST = 8.0  # m in front of the robot where a wall appears
THICKNESS = 0.12  # m
FORWARD_YAW = 0.0  # the camera's frame: its forward (+x) is the way a person facing the camera faces; walls come from it
SPEEDS = {"slow": 0.8, "normal": 1.2, "fast": 1.8}  # m/s
RESULT_S = 2.5  # the score stays up this long before the next wall
# A wall that went through with some of the robot on it pushes it back at the contact (a stagger of a step or two, the
# policy keeps running): an impulse from PUSH_MIN to PUSH_MAX N·s growing with how much was out of the hole (up to the
# shatter's quarter), none under PUSH_FROM out. The robot is reset only after the result (it staggers meanwhile).
PUSH_FROM, PUSH_MIN, PUSH_MAX = 0.015, 26.0, 38.0  # X2 13k, the retargeting cut: a stagger of two steps or so
# Every wall ends one of three ways, judged at the contact, each with the retargeting cut (the robot holds the pose it
# had) and a follow-through before the next wall: clean (it holds still while the wall passes on, RESULT_S), a graze
# (blocks knocked out, pushed back: it staggers while the wall passes on, RESULT_S) or a shatter (thrown, the pieces
# fly and dissolve, SHATTER_HOLD_S: the next wall once they are gone, scene.py's DEBRIS_LIFE_S + DISSOLVE_S).
SHATTER_HOLD_S = 3.0
GRADES = ((90, "perfect"), (80, "great"), (75, "pass"), (0, "crash"))  # 3, 2, 1 stars; under 75 (SHATTER_FIT) it shatters
TOLERANCE_CM = 2.0  # the robot on the wall this close to the hole's edge is not a hit (retargeting and tracking jitter)
READY_FIT = 0.9  # in place: this much of the robot would go through the hole (held until the contact)
SHATTER_FIT = 3 / 4  # at the contact, less than this much of the robot in the hole (a quarter or more out): the wall
# shatters, the robot is knocked back; the wall's score is the pose at the contact
CURVE_DT = 0.2  # s between the approach curve's points
CURVE_S = 6.0  # the curve's last seconds before the contact
MAX_COUNT = 20
VIEW_EVERY = 2  # steps between silhouettes for the page's wall view (25 Hz)
CAPTURE_MAX_S = 60.0
REVIEW_STRIDE = 5  # frames between the review timeline's stops (10 Hz)


def grade(score: float) -> str:
    """The grade of a shown score (rounded to 0.1: what the page shows is what is graded)."""
    score = round(score, 1)
    return next(name for floor, name in GRADES if score >= floor)


def points(fit: float) -> float:
    """The score a fit shows (0..100, to 0.1); a wall shatters on the same number (``< 100 * SHATTER_FIT``)."""
    return round(100.0 * float(fit), 1)


class Game:
    def __init__(self, stage):
        self.stage = stage
        self.state = "idle"  # idle | running | done
        self.queue: list[str] = []
        self.index = 0
        self.speed_name = "normal"
        self.mode = None  # {"kind": "match", "hole": id | "level": ...} or {"kind": "ranked", "player", "sig"}
        self.report: dict | None = None  # the last round's summary (a round ended, finished or stopped)
        self.results: list[dict] = []
        self.result_images: dict[int, bytes] = {}
        self.wall: dict | None = None
        self.phase = None  # ready (waiting for the robot to follow) | approach | result
        self._phase_at = 0.0
        self._steps = 0
        self.view: dict = {"version": 0}
        self.fit: float | None = None
        self.games = 0
        self._holes: dict[str, Hole] = {}  # this round's holes, loaded at its start

    # ------------------------------------------------------------------ commands

    @staticmethod
    def _load(holes: HoleStore, ids: list[str]) -> tuple[dict[str, Hole], dict[str, str]]:
        """The holes that load, and why the others do not."""
        loaded, broken = {}, {}
        for hole_id in dict.fromkeys(ids):
            try:
                loaded[hole_id] = holes.load(hole_id)
            except ValueError as error:
                broken[hole_id] = str(error)
        return loaded, broken

    def start(self, holes: HoleStore, hole: str | None = None, level: str | None = None, count: int = 5,
              speed: str = "normal", kind: str = "match", player: str | None = None) -> None:
        if kind not in ("match", "ranked"):
            raise ValueError("模式只能是匹配或排位。")
        if kind == "ranked":
            ranked = holes.ranked()
            if not ranked["holes"]:
                raise ValueError("还没有设置排位关卡：在空隙库里选中空隙，点「加入排位」。")
            player = holes.check_player(player)
            queue, speed = list(ranked["holes"]), ranked["speed"]
            loaded, broken = self._load(holes, queue)
            if broken:
                raise ValueError(f"排位关卡里的空隙读不出来：{next(iter(broken.values()))}")
            mode = {"kind": "ranked", "player": player, "sig": ranked["sig"], "legacy": ranked.get("legacy")}
        elif speed not in SPEEDS:
            raise ValueError("速度只能是慢 / 中 / 快。")
        elif hole:
            loaded = {hole: holes.load(hole)}  # checks it
            queue = [hole]
            mode = {"kind": "match", "hole": hole}
        else:
            level = level or "all"
            if level != "all" and level not in LEVELS:
                raise ValueError("未知的等级。")
            if type(count) is not int or not 1 <= count <= MAX_COUNT:
                raise ValueError(f"墙数要在 1 到 {MAX_COUNT} 之间。")
            pool = holes.ids(level)
            if not pool:
                raise ValueError("这个等级还没有空隙，先去「采集」里做几个。")
            loaded, broken = self._load(holes, pool)
            for hole_id, why in broken.items():
                self.stage.log(f"hole {hole_id} left out: {why}", "warning")
            pool = [h for h in pool if h in loaded]
            if not pool:
                raise ValueError("这个等级的空隙都读不出来，请检查空隙库。")
            queue = []
            for _ in range(count):  # random, no hole twice in a row when there is a choice
                choices = [h for h in pool if not queue or h != queue[-1]] or pool
                queue.append(random.choice(choices))
            mode = {"kind": "match", "level": level}
        self.mode, self._holes = mode, {h: loaded[h] for h in queue}
        self.queue, self.index, self.speed_name = queue, 0, speed
        self.results, self.result_images = [], {}
        self.report = None
        self.state, self.wall, self.phase = "running", None, "ready"
        self.games += 1
        self.stage.log(f"game {self.games}: {len(queue)} wall(s), {speed}", "info")
        self.stage.begin_round("game")

    def stop(self) -> None:
        if self.state == "running":
            self.stage.log("game stopped", "info")
            self.stage.end_round("game stopped")
            if self.results:
                self._finish(complete=False)
        self.state = "idle" if not self.results else "done"
        self.wall, self.phase = None, None

    def abort(self, error: BaseException) -> None:
        """An unexpected error in a running round: stopped as from the page (the report of what was played), or at
        least ended when even that fails."""
        if self.state != "running":
            return
        self.stage.log(f"game {self.games} broke off: {error!r}", "error")
        try:
            self.stop()
        except Exception as again:  # noqa: BLE001 (the round must end whatever is broken)
            self.stage.log(f"game {self.games}: stopping failed too: {again!r}", "error")
            self.state, self.wall, self.phase = ("done" if self.report else "idle"), None, None
            self.stage.end_round("game error")

    def uses(self, hole_id) -> bool:
        """The running round still has this hole to play (or plays it now)."""
        return self.state == "running" and hole_id in self.queue[self.index:]

    # ------------------------------------------------------------------ per step

    def _spawn(self) -> None:
        holes = self.stage.holes
        hole_id = self.queue[self.index]
        hole = self._holes.get(hole_id) or holes.load(hole_id)
        self.wall = {"id": hole_id, "hole": hole, "solid": ~sil.dilate(hole.mask, TOLERANCE_CM),
                     "origin": np.zeros(2), "yaw": FORWARD_YAW,
                     "pos": START_DIST, "speed": SPEEDS[self.speed_name], "seen": None, "hits": None,
                     "inside": False, "done": False, "serial": self.stage.time,
                     "curve": [], "curve_at": None, "ready_at": None, "ready_s": None, "part_hits": {}}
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
                self._finish(complete=True)
            elif self.stage.following:
                self._spawn()
                w = self.wall
            else:
                self.phase = "ready"
        if w is not None:
            w["pos"] -= w["speed"] * dt
            origin, yaw = w["origin"], w["yaw"]
        else:  # no wall: the outline as the next wall will see it
            origin, yaw = np.zeros(2), FORWARD_YAW
        scoring = w is not None and not w["done"]
        if not scoring and self._steps % VIEW_EVERY:
            self._after(w)
            return
        polys, extent = s.polygons(a.data, origin, yaw)
        if scoring:
            figure = sil.rasterize(polys)
            solid = w["solid"]  # the wall less the edge band
            slab = (w["pos"] - THICKNESS / 2, w["pos"] + THICKNESS / 2)
            inside = slab[0] <= extent[1] and slab[1] >= extent[0]
            area = int(figure.sum())
            fit = 1.0 - float((figure & solid).sum()) / area if area else None
            if inside:
                contact = not w["inside"]
                if contact:  # how long the player had been in place
                    w["ready_s"] = (self.stage.time - w["ready_at"]) if w["ready_at"] is not None else None
                w["seen"] = figure if w["seen"] is None else (w["seen"] | figure)
                hit = figure & solid
                w["hits"] = hit if w["hits"] is None else (w["hits"] | hit)
                for part, mask in sil.rasterize_parts(polys, s.parts).items():
                    part_hit = mask & solid
                    w["part_hits"][part] = part_hit if part not in w["part_hits"] else (w["part_hits"][part] | part_hit)
                w["inside"] = True
                w["view_polys"] = np.round(sil.to_pixels(polys)).astype(int)  # the page's outline: this pose from now on
                if contact and fit is not None and points(fit) < 100 * SHATTER_FIT:
                    self._shatter(w, figure)
                elif contact and fit is not None and 1.0 - fit > PUSH_FROM:  # through, but some of it hit: pushed back
                    # the blocks knocked out of the wall (scene.py): what overlaps now, one block per body part
                    w["knock"] = [m & solid for m in sil.rasterize_parts(polys, s.parts).values() if (m & solid).sum() > 30]
                    k = min(1.0, (1.0 - fit) / (1.0 - SHATTER_FIT))
                    w["pushed"] = PUSH_MIN + (PUSH_MAX - PUSH_MIN) * k
                    yaw = w["yaw"]
                    self.stage.push_back(-np.array([np.cos(yaw), np.sin(yaw)]), w["pushed"])
                elif contact:  # clean through: held still while the wall passes on
                    self.stage.hold("through the wall")
                if contact and not w["done"]:  # judged now, by this pose (a shatter scored itself)
                    self._score(w)
            elif not w["inside"] and slab[0] > extent[1] and fit is not None:  # the approach (still ahead of the robot)
                if fit >= READY_FIT:
                    if w["ready_at"] is None:
                        w["ready_at"] = self.stage.time
                else:
                    w["ready_at"] = None
                if w["curve_at"] is None or self.stage.time - w["curve_at"] >= CURVE_DT - 1e-9:
                    w["curve"].append(round(fit, 3))
                    w["curve_at"] = self.stage.time
                    del w["curve"][:-int(CURVE_S / CURVE_DT)]
            elif w["inside"] or slab[1] < extent[0]:  # through the robot (or past it without overlapping: no body?)
                self._score(w)
            self.fit = fit
        elif w is None:
            self.fit = None
        if self._steps % VIEW_EVERY == 0:
            frozen = w.get("view_polys") if w is not None and w["done"] else None
            px = frozen if frozen is not None else np.round(sil.to_pixels(polys)).astype(int)
            self.view = {"version": self.view["version"] + 1, "polys": px.reshape(len(px), -1).tolist(),
                         "wall": w["id"] if w else None, "fit": self.fit,
                         "dist": float(w["pos"] - extent[1]) if w and not w["done"] else None,
                         "phase": self.phase, "result": self.results[-1]["n"] if w and w["done"] and self.results else None}
        self._after(w)

    def _after(self, w) -> None:
        hold = SHATTER_HOLD_S if w is not None and w.get("shattered") else RESULT_S
        if w is not None and w["done"] and self.stage.time - self._phase_at >= hold:
            self.stage.reset_robot("wall passed")  # the follow-through over: back to the centre, the camera again
            self.wall, self.phase = None, None
            self.index += 1

    def _shatter(self, w, figure) -> None:
        """The wall breaks on the robot: scored now (the pose at the contact), where it was hit (the silhouette's
        middle on the wall) for the pieces, the robot thrown along the wall's travel."""
        rows, cols = np.nonzero(figure)
        w["shattered"] = True
        w["impact"] = (sil.WALL_W / 2 - (cols.mean() + 0.5) * sil.RES, sil.WALL_H - (rows.mean() + 0.5) * sil.RES) if len(rows) else (0.0, 1.0)
        yaw = w["yaw"]
        self._score(w)
        self.stage.knock_back(-np.array([np.cos(yaw), np.sin(yaw)]), "the wall shattered")

    def _score(self, w) -> None:
        seen = w["seen"] if w["seen"] is not None else np.zeros((sil.ROWS, sil.COLS), bool)
        hits = w["hits"] if w["hits"] is not None else np.zeros_like(seen)
        area = int(seen.sum())
        score = points(1.0 - hits.sum() / area) if area else 0.0  # the contact's: as the fit it shattered on
        n = len(self.results) + 1
        cm2 = (sil.RES * 100) ** 2
        result = {"n": n, "hole": w["id"], "level": w["id"].partition("/")[0], "score": score,
                  "shattered": bool(w.get("shattered")),
                  "grade": grade(score), "hit_cm2": round(float(hits.sum()) * cm2),
                  "parts": {p: round(float(m.sum()) * cm2) for p, m in w["part_hits"].items() if m.any()},
                  "ready_s": round(w["ready_s"], 2) if w["ready_s"] is not None else None, "curve": list(w["curve"])}
        self.results.append(result)
        self.result_images[n] = png_bytes(sil.hole_image(w["hole"].mask, seen, hits))
        w["done"] = True
        self.phase, self._phase_at = "result", self.stage.time
        self.stage.log(f"wall {n} ({w['id']}): {result['score']:.0f} points, {result['grade']}", "info")
        if self.index + 1 >= len(self.queue):  # the last wall: stop following first, so the robot stays at the centre
            self.stage.end_round("game over", keep_held=True)  # the cut held through the result (the page's hint)

    def _finish(self, complete: bool) -> None:
        """The round's report (and its place on the board, a finished ranked round)."""
        res = self.results
        total = self.total()
        readies = [r["ready_s"] for r in res if r["ready_s"] is not None]
        best = max(res, key=lambda r: r["score"])
        worst = min(res, key=lambda r: r["score"])
        kind = (self.mode or {}).get("kind", "match")
        report = {"serial": self.games, "kind": kind, "player": (self.mode or {}).get("player"), "complete": complete,
                  "total": round(total, 1), "grade": grade(total), "walls": len(res), "planned": len(self.queue),
                  "counts": {name: sum(1 for r in res if r["grade"] == name) for _, name in GRADES},
                  "parts": {p: sum(r["parts"].get(p, 0) for r in res) for p in sil.PARTS},
                  "best": best["n"], "worst": worst["n"] if worst["score"] < best["score"] else None,
                  "clean": sum(1 for r in res if r["hit_cm2"] == 0),
                  "shattered": sum(1 for r in res if r.get("shattered")),
                  "ready_avg": round(sum(readies) / len(readies), 2) if readies else None, "ready_n": len(readies)}
        if kind == "ranked":
            holes, sig = self.stage.holes, self.mode["sig"]
            if complete:
                legacy = self.mode.get("legacy")
                report["ranked"] = {**holes.add_entry(self.mode["player"], total, [r["score"] for r in res], sig, legacy),
                                    "board": holes.board(sig, 10, legacy)}
                self.stage.log(f"ranked: {self.mode['player']} {total:.1f}, place {report['ranked']['rank']}", "info")
            else:
                report["ranked"] = {"void": True, "board": holes.board(sig, 10, self.mode.get("legacy"))}
        self.report = report

    # ------------------------------------------------------------------ state

    def total(self) -> float:
        return sum(r["score"] for r in self.results) / len(self.results) if self.results else 0.0

    def snapshot(self) -> dict:
        w = self.wall
        return {"state": self.state, "mode": self.mode, "speed": self.speed_name, "count": len(self.queue),
                "index": self.index, "phase": self.phase, "wall": w["id"] if w else None,
                "results": self.results, "total": round(self.total(), 1) if self.results else None,
                "queue": list(self.queue), "speeds": dict(SPEEDS), "max_count": MAX_COUNT, "report": self.report,
                "ready_fit": READY_FIT, "shatter_fit": SHATTER_FIT, "parts": list(sil.PARTS),
                "grades": [{"min": floor, "grade": name} for floor, name in GRADES], "tolerance_cm": TOLERANCE_CM}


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
