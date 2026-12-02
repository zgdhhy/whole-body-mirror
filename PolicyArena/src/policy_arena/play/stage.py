"""PlayStage: the show's live tracking (one policy following the camera through x2motion) plus the wall game, the
pose capture and the warm-up (the page's 热身: the robot simply follows the person), stepped after every control step.

The robot only follows the person during a round (the session's ``button`` trigger): a game, a capture or a warm-up
starts one (the robot back on its stand at the centre, entering the stream when it sees the person) and ends it.
Between rounds it stands still. A warm-up runs the show's round length (livecfg ``round_s``, read again at every
start: the length set and saved on the show's page; 0: until stopped) on the stage's clock (it stops with a paused page
too); paused, the robot stops following and the clock holds; resumed, it follows again (from the centre). A game or a
capture started meanwhile takes the round over. (The warm-up is called mocap in the code and on the wire.)

The warm-up's auto start (the page's switch, armed while the warm-up page is shown): a person the standing zone locks,
standing on both feet (the stream's foot contact) for ``AUTO_STAND_S`` in all, starts one; a break of up to
``AUTO_GAP_S`` does not restart the count (x2motion's still detector was too strict: on real standing recordings it
never held 3 s). When they step in, x2motion re-zeroes (its gravity levelling and floor calibrate again on the person
standing there; the heading too, which with ``heading: camera`` stays the camera's); its contact restarts with it,
so the first ``AUTO_GRACE_S`` count no breaks. A person a warm-up already ran for starts no other by standing on: they
step out and back in."""

from __future__ import annotations

import numpy as np

from policy_arena.core.math_utils import quat_apply_inverse
from policy_arena.play.game import Capture, Game
from policy_arena.play.holes import HoleStore
from policy_arena.play.silhouette import Silhouette
from policy_arena.show.session import NO_ACTOR
from policy_arena.show.stage import ShowStage, ShowStageCfg
from policy_arena.split import drive

MOCAP_S = 60.0  # a warm-up's length (s) when the shared settings cannot be read
MOCAP_STATES = ("idle", "running", "paused")
AUTO_STAND_S = 1.5  # in the zone on both feet this long in all starts a warm-up (auto start)
AUTO_GAP_S = 0.5  # a break this short does not restart the count
AUTO_GRACE_S = 1.0  # after stepping in no break counts (x2motion's re-zero restarts its foot contact)
AUTO_CONTACT = 0.5  # a foot is down above this contact (the stream frame's, x2motion's image contact)
# Knocked back by a shattered wall: thrown at KNOCK_SPEED (m/s) along the wall's travel, KNOCK_UP (m/s) up, tipping
# over backwards at KNOCK_SPIN (rad/s); back on the stand after KNOCK_S.
KNOCK_SPEED = 3.2
KNOCK_UP = 1.6
KNOCK_SPIN = 4.0
KNOCK_S = 1.5
PUSH_S = 0.25  # a wall's push (game.py, an impulse) is spread over this long on the torso


class PlayStage(ShowStage):
    log_tag = "play"

    def __init__(self, cfg: ShowStageCfg, holes: HoleStore, bridge=None):
        super().__init__(cfg, bridge)
        self.holes = holes
        self.silhouette: Silhouette | None = None
        self.game = Game(self)
        self.capture = Capture(self)
        self.mocap_state = "idle"  # the warm-up: idle | running | paused
        self.mocap_total = self.mocap_duration()  # this warm-up's length (s; 0: until stopped)
        self.mocap_left = self.mocap_total  # its clock (s)
        self.mocap_elapsed = 0.0
        self.mocap_last: str | None = None  # how the last one ended (time | stopped | ...)
        self.mocaps = 0  # warm-ups started (the page's recording key)
        self.knock: dict | None = None  # knocked back by a shattered wall: {until, hold, reason}
        self.push: dict | None = None  # pushed by a wall it went through: {until, force (xyz, N), body}
        self.held = False  # pushed: the retargeting cut (the reference holds the pose it had), until the robot is reset
        self.mocap_auto = False  # the warm-up's auto start armed (the page's switch on, the warm-up page shown)
        self._auto: dict | None = None  # the person standing for it: {actor, since}
        self._auto_used: set[int] = set()  # people a warm-up ran for: they start no other by standing on
        self._game_error: str | None = None  # the last error the game's step raised (logged once)

    @property
    def mocap(self) -> bool:
        """A warm-up is on (running or paused)."""
        return self.mocap_state != "idle"

    def _install(self, agent):
        agent = super()._install(agent)
        s = self.session
        ready = s._ready
        s._ready = lambda: not self.held and ready()  # held: the session does not enter the stream again
        self.silhouette = Silhouette(agent.robot)
        return agent

    # ------------------------------------------------------------------ rounds (stage lock held)

    def begin_round(self, source: str) -> None:
        """Start following the person: the robot back on its stand at the centre, facing forward."""
        s = self.session
        if s is None:
            raise ValueError("策略还没有加载好。")
        if s.round == "running":
            s.stop("restart")
        if self.agent is not None:
            self.agent.error = None
        self.knock = None  # a new round: no longer flying (the session puts the robot back on its stand)
        self.held = False
        if source != "mocap" and self.mocap:  # a game or a capture takes the round over
            self._mocap_end("taken over")
        # The warm-up looks at the robot from the front: mirrored, the person's right hand is the robot's left (as in
        # a mirror). A game and a capture look from behind and must not mirror: a hole is cut for the person's own
        # right and left.
        s.set_mirror(source == "mocap")
        s.start(source)

    def end_round(self, reason: str, keep_held: bool = False) -> None:
        """Stop following: the robot goes back to its stand and waits for the next round (``keep_held``: the last
        wall's cut stays until the robot is reset, the page's hint with it)."""
        if not keep_held:
            self.held = False
        s = self.session
        if s is not None and s.round == "running":
            s.stop(reason)

    def mocap_start(self) -> None:
        """Start a warm-up (a game or a capture running stops) or resume a paused one."""
        if self.mocap_state == "running":
            return
        if self.mocap_state == "idle":
            if self.game.state == "running":
                self.game.stop()
            if self.capture.state == "recording":
                self.capture.stop()
            self.mocap_total = self.mocap_duration()
            self.mocap_left, self.mocap_elapsed = self.mocap_total, 0.0
            self.mocap_last = None
            self.mocaps += 1
            self.log(f"warm-up {self.mocaps} started: " + (f"{self.mocap_total:g} s" if self.mocap_total > 0 else "until stopped"), "info")
        else:
            self.log("warm-up resumed", "info")
        self.begin_round("mocap")
        self.mocap_state = "running"

    def mocap_pause(self) -> None:
        """Hold a warm-up: the robot stops following, the clock holds."""
        if self.mocap_state != "running":
            return
        self.mocap_state = "paused"
        self.end_round("warm-up paused")
        self.log("warm-up paused", "info")

    def mocap_stop(self, reason: str = "stopped") -> None:
        if self.mocap:
            self.end_round(f"warm-up {reason}")
            self._mocap_end(reason)

    _round_cache: tuple = (None, MOCAP_S)

    def mocap_duration(self) -> float:
        """The show's round length (livecfg ``round_s``, the shared settings file; 0: until stopped), read again when
        the file changed."""
        from policy_arena.show import livecfg

        try:
            stamp = livecfg.CONFIG_PATH.stat().st_mtime if livecfg.CONFIG_PATH.is_file() else 0.0
        except OSError:
            stamp = None
        if stamp is None or stamp != PlayStage._round_cache[0]:
            try:
                PlayStage._round_cache = (stamp, max(0.0, float(livecfg.load()["round_s"])))
            except Exception:  # noqa: BLE001 (the warm-up must start whatever the file holds)
                PlayStage._round_cache = (stamp, MOCAP_S)
        return PlayStage._round_cache[1]

    def _mocap_end(self, reason: str) -> None:
        self.mocap_state, self.mocap_last = "idle", reason
        self.mocap_total = self.mocap_duration()
        self.mocap_left, self.mocap_elapsed = self.mocap_total, 0.0
        self.log(f"warm-up over: {reason}", "info")

    def mocap_snapshot(self) -> dict:
        return {"state": self.mocap_state, "on": self.mocap, "left": round(max(0.0, self.mocap_left), 2), "duration": self.mocap_total,
                "elapsed": round(self.mocap_elapsed, 2),
                "serial": self.mocaps, "last": self.mocap_last, "auto": self.auto_snapshot()}

    # ------------------------------------------------------------------ the warm-up's auto start

    def set_mocap_auto(self, on: bool) -> None:
        self.mocap_auto = bool(on)
        self._auto = None

    def _zone_actor(self) -> tuple[dict | None, int]:
        s = self.session
        zone = s.zone if s is not None else None
        if zone is None or not zone.get("calibrated"):
            return zone, NO_ACTOR
        return zone, int(zone.get("actor_id", NO_ACTOR)) if zone.get("present") else NO_ACTOR

    def _auto_tick(self) -> None:
        _, actor = self._zone_actor()
        if self.mocap and actor != NO_ACTOR:
            self._auto_used.add(actor)  # warming up now: not again by standing on
        s = self.session
        idle = (s is not None and s.round != "running" and not self.mocap and self.game.state != "running"
                and self.capture.state != "recording" and not self.knocked)
        if not self.mocap_auto or not idle or actor == NO_ACTOR or actor in self._auto_used:
            self._auto = None
            return
        now = self.time
        if self._auto is None or self._auto["actor"] != actor:  # stepped in: calibrate on them while they stand
            self._auto = {"actor": actor, "entered": now, "acc": 0.0, "last": now, "at": now}
            try:
                self.bridge.command("rezero_heading")
            except (AttributeError, OSError, ValueError):
                pass
            self.log(f"warm-up auto start: person {actor} in the zone, recalibrating", "info")
            return
        a = self._auto
        dt, a["at"] = now - a["at"], now
        if self._feet_down():
            a["acc"] += dt
            a["last"] = now
        elif now - a["last"] > AUTO_GAP_S and now - a["entered"] > AUTO_GRACE_S:
            a["acc"] = 0.0  # off their feet too long: count again
        if a["acc"] >= AUTO_STAND_S:
            self._auto = None
            self._auto_used.add(actor)
            self.log(f"warm-up auto start: person {actor} stood {AUTO_STAND_S:g} s in the zone", "info")
            self.mocap_start()

    def _feet_down(self) -> bool:
        """Both feet down in the stream's newest frame (its image foot contact); no frame or no contact: not."""
        s = self.session
        entry = s._buf.get(s.newest) if s is not None and s.newest is not None else None
        contact = getattr(entry[0], "contact", None) if entry else None
        if contact is None:
            return False
        c = np.asarray(contact, dtype=float).reshape(-1)
        return c.size >= 2 and bool(np.all(c[:2] > AUTO_CONTACT))

    def auto_snapshot(self) -> dict:
        """For the page: off | unavailable (no calibrated zone: why) | empty (nobody in the zone) | again (the person
        warmed up already: step out and back in) | steady (standing: progress 0..1) | busy (something else runs)."""
        if not self.mocap_auto:
            return {"state": "off"}
        zone, actor = self._zone_actor()
        if zone is None or not zone.get("calibrated"):
            reason = (zone or {}).get("error") or "需要 PEAR 和站位区标定"
            return {"state": "unavailable", "reason": reason}
        if self.mocap or self.game.state == "running" or self.capture.state == "recording":
            return {"state": "busy"}
        if actor == NO_ACTOR:
            return {"state": "empty"}
        if actor in self._auto_used:
            return {"state": "again"}
        a = self._auto
        progress = 0.0 if a is None else min(1.0, a["acc"] / AUTO_STAND_S)
        return {"state": "steady", "progress": round(progress, 3), "need_s": AUTO_STAND_S}

    def push_back(self, direction: np.ndarray, impulse: float) -> None:
        """A wall the robot went through but hit: ``impulse`` N·s along ``direction`` (xy) on the torso over ``PUSH_S``,
        the policy running on (it staggers a step or two and finds its feet)."""
        a = self.agent
        if a is None:
            return
        m = a.robot.model
        names = [m.body(i).name for i in range(m.nbody)]
        body = next((i for i, n in enumerate(names) if "torso" in n), a.robot.root_body_id)
        force = np.array([direction[0], direction[1], 0.0]) * impulse / PUSH_S
        self.push = {"until": self.time + PUSH_S, "force": force, "body": body}
        self.log(f"pushed back by the wall: {impulse:.1f} N·s", "info")
        self.hold("pushed by the wall")

    def hold(self, reason: str) -> None:
        """The retargeting cut: the camera no longer moves the robot, its reference holds the pose it had (the policy
        runs on), until the robot is reset (the game's follow-through over)."""
        s = self.session
        if s is None:
            return
        self.held = True
        s._go_stand(reason)
        if s._head is not None:
            s._stand_at, s._blend = s._head.still(), None

    def _apply_push(self) -> None:
        a = self.agent
        if self.push is None or a is None:
            return
        p = self.push
        if self.time >= p["until"] or self.knocked:
            a.data.xfrc_applied[p["body"], :3] = 0.0
            self.push = None
        else:
            a.data.xfrc_applied[p["body"], :3] = p["force"]

    def reset_robot(self, reason: str) -> None:
        """Back on the stand at the centre, facing forward; the round goes on (it re-enters the stream)."""
        self.held = False
        if self.push is not None and self.agent is not None:
            self.agent.data.xfrc_applied[self.push["body"], :3] = 0.0
            self.push = None
        s = self.session
        if s is not None:
            s.reset_to_stand(reason, center=True)
            self.log(f"{reason}: the robot is back on its stand at the centre", "info")

    @property
    def following(self) -> bool:
        """The robot follows the person right now (a round runs, the stream is live, the person seen)."""
        s = self.session
        return s is not None and s.round == "running" and s.mode == "live" and not s.lost and not self.knocked

    # ------------------------------------------------------------------ knocked by a wall

    @property
    def knocked(self) -> bool:
        return self.knock is not None

    def knock_back(self, push: np.ndarray, reason: str) -> None:
        """A wall that shattered on the robot: the policy is cut off (the joints hold the pose they had), the robot is
        thrown along ``push`` (xy, the wall's travel), a little up and tipping over backwards, and tumbles in the
        physics alone for ``KNOCK_S``; then it is back on its stand at the centre (``reset_robot``)."""
        a = self.agent
        if a is None or self.knocked:
            return
        r, d = a.robot, a.data
        push = np.asarray(push, dtype=np.float64)[:2]
        push = push / (np.linalg.norm(push) or 1.0)
        dof = int(r.model.jnt_dofadr[r.model.body_jntadr[r.root_body_id]])
        qadr = int(r.model.jnt_qposadr[r.model.body_jntadr[r.root_body_id]])
        d.qvel[dof:dof + 3] = [KNOCK_SPEED * push[0], KNOCK_SPEED * push[1], KNOCK_UP]
        spin_world = KNOCK_SPIN * np.cross([0.0, 0.0, 1.0], [push[0], push[1], 0.0])  # the top goes along the push
        d.qvel[dof + 3:dof + 6] = quat_apply_inverse(d.qpos[qadr + 3:qadr + 7], spin_world)  # a free joint's: body frame
        self.knock = {"until": self.time + KNOCK_S, "hold": d.qpos[a.qadr].copy(), "reason": reason}
        self.log(f"{reason}: the robot is knocked back", "warning")

    def _knock_step(self) -> None:
        """A control step without the policy: the physics alone, the joints held."""
        a = self.agent
        drive(a.robot.model, a.data, a, self.knock["hold"])
        self.time += a.control_dt
        if self.time >= self.knock["until"]:
            self.knock = None
            self.reset_robot("knocked back")
            self.held = self.game.state == "running"  # on its stand, not following until the pieces are gone

    # ------------------------------------------------------------------ steps

    def _game_tick(self, dt: float) -> None:
        """The game's step; whatever it raises ends the round (as a stop) and never the server's loop."""
        try:
            self.game.tick(dt)
        except Exception as error:  # noqa: BLE001 (a broken wall must not take the page down)
            message = repr(error)
            if self.game.state == "running":
                self.game.abort(error)
            elif message != self._game_error:
                self.log(f"game step failed: {message}", "error")
            self._game_error = message

    def step(self) -> None:
        with self.lock:
            if self.knocked and self.agent is not None:
                self._knock_step()
            else:
                self._apply_push()
                super().step()
            a = self.agent
            if a is None or self.silhouette is None or a.error:
                return
            self.capture.tick()
            self._game_tick(a.control_dt)
            if self.mocap_state == "running":
                self.mocap_left -= a.control_dt
                self.mocap_elapsed += a.control_dt
                if self.mocap_total > 0 and self.mocap_left <= 0:
                    self.mocap_stop("time")
            self._auto_tick()
