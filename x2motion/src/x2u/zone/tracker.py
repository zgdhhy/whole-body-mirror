"""The standing zone fed by PEAR's person detector: 1113's ``ZoneCore`` (copied as is) on x2u's YOLOX boxes.

``ZoneTracker`` is what ``PearPose`` calls: ``frame(stamp)`` before every inference and ``refresh(boxes, scores,
image_wh)`` from inside it whenever YOLOX ran (every ``detector_interval``-th frame, ~10 Hz on the desktop). The
boxes are scaled to the zone's ``image_size`` (the camera's full frame the zone was drawn on) before ``ZoneCore.step``,
so the core's tracks stay in one coordinate system when the frame size changes. The frame size is checked here
instead of by the core: a size other than ``image_size`` is logged once as a WARNING (taken for the calibrated view
scaled; the bridge scales to 640 wide); another aspect (a centre-crop mode such as 640x480) disables the zone with
that reason (``error``, ``calibrated`` false) until frames of the right aspect come back, as scaling would put the
zone in the wrong place. A same-aspect crop (640x512 MJPG of the 1280x1024 sensor) cannot be told from a scaled
frame here (x2u.camera.node logs a mode other than the one asked for).

Staleness: a locked person stays locked (same ``actor_id``) over a refresh gap of up to ``gap_hold_s`` (tuning,
default 3 s): when refreshes come back the core's association (gated, ``gate_*``) takes the person near the last
locked box back as the target, or lets go after ``release_s`` as usual. A longer gap, or one while nobody is locked
beyond ``stale_s``, is ``unknown`` (1113's staleness contract).

1113 counts refreshes (~1 Hz on the 310P); our ``actor_tuning.yaml`` writes those three keys in seconds
(``acquire_s``, ``release_s``, ``track_keep_s``), turned into counts from the measured YOLOX rate (rounded up, at
least 1) and re-turned when the rate moves by more than 20 %, so the zone feels the same on the 3090, the 5090 and
the robopi. The zone and tuning files are read again when they change (``x2u-calib`` writes them): no restart. A
rewrite with the same content changes nothing; a new tuning goes into the running core (the lock stays); a new zone
geometry gets a new core, which keeps the locked person (and ``actor_id``) when their feet are inside the new zone.

Association gates: 1113's ``gate_dx`` / ``gate_dy`` / ``gate_h_ratio`` are off by default there; here a tuning file
that leaves them out gets ``GATES`` (``null`` still turns one off), so a missed target cannot take a box from across
the zone.

``actor_id`` is this tracker's own, unique over reloads: a new lock is a new id, so the show can tell a new person
from the same one standing on (1113's ids restart with each core).
"""

from __future__ import annotations

import hashlib
import math
import os
import statistics
import sys
import tempfile
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from x2u.zone.actor_zone_config import (
    TuningConfig,
    ZoneConfig,
    ZoneConfigError,
    load_tuning,
    load_zone,
    tuning_values,
)
from x2u.zone.actor_zone_core import NO_ACTOR, Box, Homography, ZoneCore, _Track, in_zone

CONFIG_DIR = Path(__file__).resolve().parents[3] / "calibration" / "actor_zone"
DEFAULT_ZONE = CONFIG_DIR / "actor_zone.yaml"
DEFAULT_TUNING = CONFIG_DIR / "actor_tuning.yaml"
# seconds key -> 1113's count key, and its default (1113's count at 1 Hz)
SECONDS = {"acquire_s": ("acquire_updates", 2.0), "release_s": ("release_updates", 3.0),
           "track_keep_s": ("track_keep_updates", 2.0)}
PERSON_CONFIDENCE = 0.30  # 1113's person_confidence_threshold
STALE_S = 1.0  # no YOLOX refresh this long: unknown (nobody locked)
GAP_HOLD_S = 3.0  # default gap_hold_s: a lock outlives a refresh gap this long
# Default association gates (1113: off), in units of the track's box height (dx: sticky foot x, dy: box bottom) and
# a height ratio. A standing box is ~1.7 m, so 0.35 / 0.25 are ~0.6 m of foot travel across / in depth (the zone's
# depth is ~0.28 box heights): far more than a refresh (0.1 s at 10 Hz, ~0.15 m walking) or a short miss allows,
# less than the zone's width (~0.6 box heights), so someone across the zone is not taken for a missed target.
# 2.0 lets a squat (~0.6) or raised arms (~1.3) through.
GATES = {"gate_dx": 0.35, "gate_dy": 0.25, "gate_h_ratio": 2.0}
ASPECT_TOL = 0.01  # frame vs zone aspect, relative
DEFAULT_RATE_HZ = 10.0  # until measured: the detector on every 3rd frame of a 30 fps camera
RATE_WINDOW = 20  # refresh intervals the rate is the median of
RATE_MIN_INTERVALS = 5
RATE_CHANGE = 0.2
CHECK_EVERY_S = 1.0  # file changes are looked for this often (camera time)


@dataclass(frozen=True)
class ZoneTuning:
    """1113's tuning with its three counts given in seconds, and x2u's ``gap_hold_s``."""

    seconds: dict
    base: TuningConfig
    gap_hold_s: float = GAP_HOLD_S

    def same(self, other: ZoneTuning | None) -> bool:
        """Same values (provenance aside)."""
        return other is not None and self.seconds == other.seconds and self.gap_hold_s == other.gap_hold_s and \
            tuning_values(self.base) == tuning_values(other.base)

    def at_rate(self, hz: float) -> TuningConfig:
        counts = {}
        for key, (count, _) in SECONDS.items():
            n = math.ceil(self.seconds[key] * hz - 1e-9)
            counts[count] = max(0 if count == "track_keep_updates" else 1, n)
        return replace(self.base, **counts)


def load_zone_tuning(path: str | Path | None) -> tuple[ZoneTuning, list[str]]:
    """Our ``actor_tuning.yaml`` (None: the defaults): the seconds keys checked here, everything else by 1113's
    ``load_tuning``. Raises ``ZoneConfigError`` naming the field."""
    if path is None or str(path) == "":
        return ZoneTuning({k: d for k, (_, d) in SECONDS.items()}, TuningConfig(**GATES)), []
    path = Path(path)
    try:
        raw = path.read_bytes()
        data = yaml.safe_load(raw)
    except (OSError, yaml.YAMLError) as exc:
        raise ZoneConfigError(f"{path}: cannot read tuning file: {exc}") from exc
    if not isinstance(data, dict):
        raise ZoneConfigError(f"{path}: tuning file must be a mapping")
    seconds = {}
    for key, (count, default) in SECONDS.items():
        if count in data:
            raise ZoneConfigError(f"{path}: {count}: give {key} (seconds) instead")
        value = data.pop(key, default)
        zero = count == "track_keep_updates"  # 1113 allows 0 there (drop a missed track at once)
        ok = not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value) and \
            (0 <= value if zero else 0 < value) and value <= 30
        if not ok:
            raise ZoneConfigError(f"{path}: {key}: must be seconds in {'[0' if zero else '(0'}, 30], got {value!r}")
        seconds[key] = float(value)
    gap = data.pop("gap_hold_s", GAP_HOLD_S)
    if isinstance(gap, bool) or not isinstance(gap, int | float) or not math.isfinite(gap) or not 0 <= gap <= 30:
        raise ZoneConfigError(f"{path}: gap_hold_s: must be seconds in [0, 30], got {gap!r}")
    for key, value in GATES.items():
        data.setdefault(key, value)
    with tempfile.TemporaryDirectory() as tmp:  # the rest, checked by 1113's own code
        rest = Path(tmp) / path.name
        rest.write_text(yaml.safe_dump(data))
        try:
            base, warnings = load_tuning(rest)
        except ZoneConfigError as exc:
            raise ZoneConfigError(str(exc).replace(str(rest), str(path))) from exc
    warnings = [w.replace(str(rest), str(path)) for w in warnings]
    return ZoneTuning(seconds, replace(base, path=str(path), sha256=hashlib.sha256(raw).hexdigest()),
                      float(gap)), warnings


def _shape(zone: ZoneConfig) -> tuple:
    """What ZoneCore uses of a zone."""
    return zone.image_size, zone.crop_x, zone.floor_quad


def _aspect_differs(wh: tuple[int, int], zone_wh: tuple[int, int]) -> bool:
    return abs(wh[0] * zone_wh[1] / (wh[1] * zone_wh[0]) - 1.0) > ASPECT_TOL


class ZoneTracker:
    def __init__(self, zone_path: str | Path = DEFAULT_ZONE, tuning_path: str | Path | None = DEFAULT_TUNING,
                 threshold: float = PERSON_CONFIDENCE, stale_s: float = STALE_S, log=None):
        self.zone_path = Path(zone_path).expanduser()
        self.tuning_path = Path(tuning_path).expanduser() if tuning_path else None
        self.threshold, self.stale_s = float(threshold), float(stale_s)
        self.log = log or (lambda message: print(f"[x2u.zone] {message}", file=sys.stderr, flush=True))
        self.zone: ZoneConfig | None = None
        self.tuning: ZoneTuning | None = None
        self.core: ZoneCore | None = None
        self.error: str | None = None  # the files
        self.size_error: str | None = None  # the frames: another aspect than the zone's image_size
        self.lead = False  # PEAR follows the locked person (the show's round is idle)
        self.stamp: float | None = None  # the frame being inferred
        self.rate_hz: float | None = None  # measured YOLOX refresh rate
        self._rate_used = DEFAULT_RATE_HZ
        self._stamps: deque[float] = deque(maxlen=RATE_WINDOW + 1)
        self._last_refresh: float | None = None
        self._warned: set[tuple[int, int]] = set()  # frame sizes warned about
        self._mtimes = ()
        self._checked = -math.inf
        self._generation = 0
        self._key: tuple[int, int] | None = None
        self._actor = NO_ACTOR
        self._next_actor = 1
        self.reload()

    # ------------------------------------------------------------------ files

    def _file_mtimes(self) -> tuple:
        out = []
        for p in (self.zone_path, self.tuning_path):
            try:
                out.append(None if p is None else os.stat(p).st_mtime_ns)
            except OSError:
                out.append(None)
        return tuple(out)

    def reload(self) -> bool:
        """Read the files again if they changed; True when a new zone geometry is in use."""
        mtimes = self._file_mtimes()
        if mtimes == self._mtimes:
            return False
        self._mtimes = mtimes
        if mtimes[0] is None:
            if self.zone is not None or self.error is None:
                self.log(f"no zone file {self.zone_path}: not calibrated (x2u-calib)")
            self.zone = self.tuning = self.core = None
            self.error = self.size_error = None
            self._set_actor()
            return False
        try:
            zone = load_zone(self.zone_path)
            tuning, warnings = load_zone_tuning(self.tuning_path if mtimes[1] is not None else None)
        except ZoneConfigError as exc:
            self.error = str(exc)
            self.log(f"zone not reloaded: {exc}" + (" (the previous zone stays)" if self.core else ""))
            return False
        for w in warnings:
            self.log(w)
        old, old_tuning = self.core, self.tuning
        self.zone, self.tuning, self.error = zone, tuning, None
        if old is not None and _shape(zone) == _shape(old._zone):  # noqa: SLF001
            # same geometry: the running core (tracks, lock, actor_id) with the new values, if any
            old._zone, old._t = zone, tuning.at_rate(self._rate_used)  # noqa: SLF001
            same = tuning.same(old_tuning)
            self.log(f"zone {zone.path}: {'files rewritten, content unchanged' if same else 'new tuning'}, "
                     f"lock kept; {self.updates()} at {self._rate_used:.1f} Hz")
            return False
        self.core = ZoneCore(zone, tuning.at_rate(self._rate_used), self.threshold)
        self._generation += 1
        self.size_error = None
        self._warned.clear()
        kept = self._carry_lock(old, self.core)
        if kept:
            self._key = (self._generation, self.core.actor_id)  # the same person: the same actor_id
        self._set_actor()
        self.log(f"zone {zone.path} ({zone.sha256[:12]}), {self.updates()} at {self._rate_used:.1f} Hz"
                 + (f"; actor {self._actor} still inside, kept" if kept else ""))
        return True

    def _carry_lock(self, old: ZoneCore | None, new: ZoneCore) -> bool:
        """Seed ``new`` with ``old``'s locked person when their feet (last good position) are inside the new zone.
        1113's core is kept as copied, so its state is set from here."""
        o = old
        if o is None or not o.present or _aspect_differs(o._zone.image_size, new._zone.image_size):  # noqa: SLF001
            return False
        track = o._tracks.get(o._target)  # noqa: SLF001
        if track is None:
            return False
        k = new._zone.image_size[0] / o._zone.image_size[0]  # noqa: SLF001  old zone px -> new
        scale = lambda b: tuple(v * k for v in b)  # noqa: E731
        if not in_zone(Homography(new._zone.floor_quad).to_zone(track.foot_x * k, track.y2 * k)):  # noqa: SLF001
            return False
        new._tracks = {1: _Track(1, scale(track.bbox), track.confidence, track.foot_x * k)}  # noqa: SLF001
        new._next_track, new._target, new._locks, new._actor_id = 2, 1, 1, 1  # noqa: SLF001
        new._state, new._bad, new._reason = o._state, o._bad, o._reason  # noqa: SLF001
        new._bbox, new._confidence, new._last_stamp = scale(o._bbox), o._confidence, o._last_stamp  # noqa: SLF001
        return True

    def updates(self) -> dict:
        t = self.core._t if self.core else None  # noqa: SLF001
        return {} if t is None else {"acquire": t.acquire_updates, "release": t.release_updates,
                                     "track_keep": t.track_keep_updates}

    # ------------------------------------------------------------------ feed

    def frame(self, stamp: float) -> None:
        """Before each inference: file changes, staleness."""
        self.stamp = float(stamp)
        if self.stamp - self._checked >= CHECK_EVERY_S or self.stamp < self._checked:
            self._checked = self.stamp
            self.reload()
        if self.core is not None and self.stale:
            gap = self.stamp - self._last_refresh
            if not (self.core.present and gap <= self.tuning.gap_hold_s):  # a short gap keeps the lock
                self.core.unknown(self.stamp)
                self._set_actor()

    @property
    def stale(self) -> bool:
        """No YOLOX refresh for more than ``stale_s`` before the current frame."""
        return self._last_refresh is not None and self.stamp is not None and \
            self.stamp - self._last_refresh > self.stale_s

    def refresh(self, boxes: np.ndarray, scores: np.ndarray, image_wh: tuple[int, int]) -> None:
        """One YOLOX run: every person box (xyxy, image px) and score."""
        stamp = self.stamp if self.stamp is not None else 0.0
        self._measure(stamp)
        self._last_refresh = stamp
        if self.core is None:
            return
        wh = (int(image_wh[0]), int(image_wh[1]))
        if not self._size_ok(wh, stamp):
            return
        zw, zh = self.zone.image_size
        sx, sy = zw / wh[0], zh / wh[1]
        found = [Box("person", float(s), (float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy))
                 for b, s in zip(np.asarray(boxes).reshape(-1, 4), np.asarray(scores).reshape(-1))]
        report = self.core.step(stamp, (zw, zh), found)
        for w in (report or {}).get("warnings", []):
            self.log(w)
        self._set_actor()

    def _size_ok(self, wh: tuple[int, int], stamp: float) -> bool:
        """False (zone disabled, ``size_error``) for frames of another aspect than the zone's image_size."""
        zw, zh = self.zone.image_size
        if not _aspect_differs(wh, (zw, zh)):
            if self.size_error:
                self.log(f"frames are {wh[0]}x{wh[1]} again: the zone is back")
                self.size_error = None
            if wh != (zw, zh) and wh not in self._warned:
                self._warned.add(wh)
                self.log(f"WARNING frame {wh[0]}x{wh[1]} differs from the zone's image_size {zw}x{zh}: zone scaled "
                         "(right for the calibrated view scaled, wrong for a crop of it)")
            return True
        error = (f"frame {wh[0]}x{wh[1]} has another aspect than the zone's image_size {zw}x{zh} (a crop mode?): "
                 "zone disabled; capture the calibrated view or calibrate the zone again")
        if error != self.size_error:
            self.size_error = error
            self.log(f"ERROR {error}")
        self.core.unknown(stamp)
        self._set_actor()
        return False

    def _measure(self, stamp: float) -> None:
        if self._stamps and stamp <= self._stamps[-1]:
            self._stamps.clear()
        self._stamps.append(stamp)
        if len(self._stamps) <= RATE_MIN_INTERVALS:
            return
        s = list(self._stamps)
        interval = statistics.median(b - a for a, b in zip(s, s[1:]))
        if interval <= 0:
            return
        self.rate_hz = 1.0 / interval
        if abs(self.rate_hz - self._rate_used) > RATE_CHANGE * self._rate_used:
            self._rate_used = self.rate_hz
            if self.core is not None:
                # the same core with new counts: its tracks and lock carry over (ZoneCore reads _t on every step)
                self.core._t = self.tuning.at_rate(self._rate_used)  # noqa: SLF001
                self.log(f"YOLOX at {self._rate_used:.1f} Hz: {self.updates()}")

    def _set_actor(self) -> None:
        cid = self.core.actor_id if self.core is not None else NO_ACTOR
        if cid == NO_ACTOR:
            self._key, self._actor = None, NO_ACTOR
        elif (self._generation, cid) != self._key:
            self._key, self._actor = (self._generation, cid), self._next_actor
            self._next_actor += 1

    # ------------------------------------------------------------------ answers

    @property
    def calibrated(self) -> bool:
        """A zone in use (False also while the frames' aspect disables it: ``size_error``)."""
        return self.core is not None and self.size_error is None

    @property
    def actor_id(self) -> int:
        return self._actor

    def locked_box(self, image_wh: tuple[int, int]) -> np.ndarray | None:
        """The locked person's box in image px, or None."""
        if not self.calibrated or not self.core.present:
            return None
        zw, zh = self.zone.image_size
        x1, y1, x2, y2 = self.core.bbox
        return np.array([x1 * image_wh[0] / zw, y1 * image_wh[1] / zh, x2 * image_wh[0] / zw, y2 * image_wh[1] / zh])

    def in_band(self, boxes: np.ndarray, image_wh: tuple[int, int]) -> np.ndarray:
        """Boxes (image px) that reach between the two crop_x lines (all of them without a usable zone)."""
        boxes = np.asarray(boxes).reshape(-1, 4)
        if self.zone is None or self.size_error:
            return np.ones(len(boxes), bool)
        k = image_wh[0] / self.zone.image_size[0]
        left, right = self.zone.crop_x
        return (boxes[:, 2] >= left * k) & (boxes[:, 0] <= right * k)

    def snapshot(self) -> dict:
        """For the show: the answer, and the geometry normalised to the image (0..1)."""
        out = {"calibrated": self.calibrated, "error": self.error or self.size_error, "file": str(self.zone_path),
               "lead": self.lead, "rate_hz": None if self.rate_hz is None else round(self.rate_hz, 2),
               "actor_id": self._actor}
        if not self.calibrated:
            return out
        zw, zh = self.zone.image_size
        c = self.core
        out.update({"state": c.state, "present": c.present, "reason": c.reason, "persons": c.persons_count,
                    "stale": self.stale,
                    "bbox": [round(c.bbox[0] / zw, 4), round(c.bbox[1] / zh, 4), round(c.bbox[2] / zw, 4),
                             round(c.bbox[3] / zh, 4)] if c.present else None,
                    "crop_x": [round(self.zone.crop_x[0] / zw, 4), round(self.zone.crop_x[1] / zw, 4)],
                    "quad": [[round(x / zw, 4), round(y / zh, 4)] for x, y in self.zone.floor_quad],
                    "image_size": [zw, zh], "updates": self.updates(), "sha256": self.zone.sha256[:12]})
        return out
