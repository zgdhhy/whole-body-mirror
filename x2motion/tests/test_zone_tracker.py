"""x2u.zone.tracker: 1113's ZoneCore on PEAR's YOLOX boxes (seconds tuning, rate conversion, reloads, unique actor
ids, refresh gaps, association gates, frame sizes) and TrackedPersonPick with a zone (re-acquire between the crop_x
lines, lead while the show is between rounds)."""

import math
import os

import numpy as np
import pytest
import yaml

from x2u.live.pear_pose import TrackedPersonPick
from x2u.zone.actor_zone_config import ZoneConfigError
from x2u.zone.actor_zone_core import LOCKED, NO_ACTOR
from x2u.zone.tracker import DEFAULT_TUNING, GATES, ZoneTracker, load_zone_tuning

FULL = (1280, 1024)
IMAGE = (640, 512)  # what PEAR sees: the full frame scaled to 640 wide
ZONE = {"version": 1, "image_size": list(FULL), "crop_x": [320, 960],
        "floor_quad": [[450, 900], [830, 900], [760, 760], [520, 760]], "note": "test"}


def write_zone(tmp_path, zone=ZONE, name="actor_zone.yaml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(zone))
    return path


def person(x, y, h=200.0):
    """A box in IMAGE px with its feet at (x, y)."""
    return [x - 0.15 * h, y - h, x + 0.15 * h, y]


IN_ZONE = person(320, 415)  # feet at (640, 830) in the full frame: the zone's middle
OUT_ZONE = person(200, 415)  # feet at (400, 830): left of the zone, inside the band
OUT_BAND = person(60, 415)  # feet at (120, 830): left of crop_x


def feed(tracker, boxes, seconds, hz=10.0, start=0.0, scores=None):
    n = round(seconds * hz)
    for i in range(n):
        t = start + i / hz
        tracker.frame(t)
        tracker.refresh(np.array(boxes, float).reshape(-1, 4), np.array(scores or [0.9] * len(boxes)), IMAGE)
    return start + n / hz


def test_a_person_in_the_zone_locks_after_acquire_s(tmp_path):
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    t = feed(tracker, [IN_ZONE], 0.7)
    assert tracker.core.state != LOCKED  # 7 refreshes < 10 (acquire_s 1.0 at 10 Hz)
    t = feed(tracker, [IN_ZONE], 0.6, start=t)
    assert tracker.core.state == LOCKED and tracker.actor_id == 1
    assert np.allclose(tracker.locked_box(IMAGE), IN_ZONE, atol=0.01)  # back in image px
    snap = tracker.snapshot()
    assert snap["present"] and snap["actor_id"] == 1 and snap["crop_x"] == [0.25, 0.75]
    assert snap["rate_hz"] == pytest.approx(10.0) and snap["updates"] == {"acquire": 10, "release": 15, "track_keep": 20}
    assert np.allclose(snap["bbox"], np.array(IN_ZONE) / [640, 512, 640, 512], atol=1e-3)


def test_outside_the_zone_never_locks(tmp_path):
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    feed(tracker, [OUT_ZONE, OUT_BAND], 5.0)
    assert tracker.actor_id == NO_ACTOR


def test_stale_detections_release_and_a_new_lock_is_a_new_actor(tmp_path):
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    t = feed(tracker, [IN_ZONE], 2.5)
    assert tracker.actor_id == 1
    tracker.frame(t + 4.0)  # no YOLOX for 4 s (> gap_hold_s 3): unknown, released, then held off
    assert tracker.actor_id == NO_ACTOR
    feed(tracker, [IN_ZONE], 6.0, start=t + 4.1)
    assert tracker.actor_id == 2


def test_a_short_refresh_gap_keeps_the_lock_and_the_actor(tmp_path):
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    t = feed(tracker, [IN_ZONE], 2.5)
    assert tracker.actor_id == 1
    for i in range(1, 76):  # 2.5 s of frames without a YOLOX run (a camera hiccup)
        tracker.frame(t + i / 30)
    assert tracker.actor_id == 1 and tracker.core.present and tracker.snapshot()["stale"]
    moved = person(324, 417)  # back, a little moved: the same person
    feed(tracker, [moved], 1.0, start=t + 2.6)
    assert tracker.actor_id == 1 and tracker.core.state == LOCKED
    assert np.allclose(tracker.locked_box(IMAGE), moved, atol=0.01)


def test_a_gap_while_nobody_is_locked_is_unknown(tmp_path):
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    t = feed(tracker, [IN_ZONE], 0.5)  # acquiring
    tracker.frame(t + 1.5)
    assert tracker.core.state == "IDLE"


def touch_later(path, text):
    before = path.stat().st_mtime_ns
    path.write_text(text)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def test_rewriting_the_files_with_the_same_content_keeps_the_actor(tmp_path):
    zone_file = write_zone(tmp_path)
    tuning_file = tmp_path / "actor_tuning.yaml"
    tuning_file.write_text(DEFAULT_TUNING.read_text())
    tracker = ZoneTracker(zone_file, tuning_file, log=lambda m: None)
    t = feed(tracker, [IN_ZONE], 2.5)
    core = tracker.core
    touch_later(zone_file, yaml.safe_dump(ZONE | {"note": "saved again"}))
    touch_later(tuning_file, DEFAULT_TUNING.read_text() + "\n# comment\n")
    t = feed(tracker, [IN_ZONE], 1.5, start=t)
    assert tracker.core is core and tracker.actor_id == 1 and tracker.zone.note == "saved again"
    touch_later(tuning_file, DEFAULT_TUNING.read_text().replace("release_s: 1.5", "release_s: 2.5"))
    feed(tracker, [IN_ZONE], 1.5, start=t)  # a new tuning: into the running core
    assert tracker.core is core and tracker.actor_id == 1 and tracker.updates()["release"] == 25


def test_a_new_zone_keeps_the_person_still_inside_it(tmp_path):
    zone_file = write_zone(tmp_path)
    tracker = ZoneTracker(zone_file, DEFAULT_TUNING, log=lambda m: None)
    t = feed(tracker, [IN_ZONE], 2.5)
    wider = ZONE | {"floor_quad": [[430, 910], [850, 910], [780, 750], [500, 750]]}
    touch_later(zone_file, yaml.safe_dump(wider))
    t = feed(tracker, [IN_ZONE], 1.5, start=t)
    assert tracker.zone.floor_quad[0] == (430, 910) and tracker.actor_id == 1 and tracker.core.state == LOCKED
    left = ZONE | {"crop_x": [100, 960], "floor_quad": [[150, 900], [450, 900], [430, 760], [200, 760]]}  # not in it
    touch_later(zone_file, yaml.safe_dump(left))
    feed(tracker, [IN_ZONE], 5.0, start=t)
    assert tracker.actor_id == NO_ACTOR


A = person(275, 415)  # feet at (550, 830): the zone's left part
B = person(365, 415)  # feet at (730, 830): its right part, 0.45 box heights from A


def test_a_missed_target_does_not_take_a_newcomer_across_the_zone(tmp_path):
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    t = feed(tracker, [A], 2.5)
    t = feed(tracker, [B], 0.1, start=t)  # A missed just as B is first seen
    t = feed(tracker, [A, B], 1.0, start=t)
    assert tracker.actor_id == 1 and np.allclose(tracker.locked_box(IMAGE), A, atol=0.01)


def test_without_gates_a_missed_target_swaps_to_the_newcomer(tmp_path):
    tuning = tmp_path / "actor_tuning.yaml"
    data = yaml.safe_load(DEFAULT_TUNING.read_text()) | {k: None for k in GATES}
    tuning.write_text(yaml.safe_dump(data))
    tracker = ZoneTracker(write_zone(tmp_path), tuning, log=lambda m: None)
    t = feed(tracker, [A], 2.5)
    t = feed(tracker, [B], 0.1, start=t)
    feed(tracker, [A, B], 1.0, start=t)
    assert tracker.actor_id == 1 and np.allclose(tracker.locked_box(IMAGE), B, atol=0.01)  # 1113's default


def test_gates_default_when_the_tuning_leaves_them_out(tmp_path):
    assert {k: getattr(load_zone_tuning(DEFAULT_TUNING)[0].base, k) for k in GATES} == GATES
    assert {k: getattr(load_zone_tuning(None)[0].base, k) for k in GATES} == GATES
    f = tmp_path / "t.yaml"
    f.write_text("version: 1\n")
    tuning = load_zone_tuning(f)[0]
    assert {k: getattr(tuning.base, k) for k in GATES} == GATES and tuning.gap_hold_s == 3.0
    f.write_text("version: 1\ngate_dx: null\ngap_hold_s: 0\n")
    tuning = load_zone_tuning(f)[0]
    assert tuning.base.gate_dx is None and tuning.base.gate_dy == GATES["gate_dy"] and tuning.gap_hold_s == 0
    f.write_text("version: 1\ngap_hold_s: 31\n")
    with pytest.raises(ZoneConfigError, match="gap_hold_s"):
        load_zone_tuning(f)


def test_frames_of_another_aspect_disable_the_zone(tmp_path):
    logs = []
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=logs.append)
    t = 0.0
    for i in range(30):  # 640x480: a centre-crop mode of the 1280x1024 camera
        t = i / 10
        tracker.frame(t)
        tracker.refresh(np.array([IN_ZONE]), np.array([0.9]), (640, 480))
    snap = tracker.snapshot()
    assert tracker.actor_id == NO_ACTOR and not snap["calibrated"] and "aspect" in snap["error"]
    assert sum(m.startswith("ERROR") and "aspect" in m for m in logs) == 1 and tracker.in_band(np.array([OUT_BAND]), (640, 480)).all()
    feed(tracker, [IN_ZONE], 4.0, start=t + 0.1)  # the calibrated view again
    assert tracker.calibrated and tracker.actor_id == 1 and tracker.snapshot()["error"] is None


def test_a_scaled_frame_warns_once(tmp_path):
    logs = []
    tracker = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=logs.append)
    feed(tracker, [IN_ZONE], 2.0)
    assert sum("WARNING" in m and "640x512" in m and "scaled" in m for m in logs) == 1
    logs.clear()
    full = (np.array(IN_ZONE) * 2).tolist()
    for i in range(5):  # the full frame: no scaling, no warning
        tracker.frame(2.0 + i / 10)
        tracker.refresh(np.array([full]), np.array([0.9]), FULL)
    assert not any("WARNING" in m for m in logs) and tracker.actor_id == 1


def fake_pick(zone, **kw):
    return TrackedPersonPick(boxes_fn=lambda pred, ratio, shape: pred, zone=zone, **kw)


def pick_once(pick, zone, t, boxes, scores):
    zone.frame(t)
    return pick((np.array(boxes, float).reshape(-1, 4), np.array(scores, float)), 1.0, (IMAGE[1], IMAGE[0]))


def test_pick_acquires_between_the_crop_lines_only(tmp_path):
    zone = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    pick = fake_pick(zone)
    box, score, n = pick_once(pick, zone, 0.0, [OUT_BAND, OUT_ZONE], [0.95, 0.6])  # best first
    assert np.allclose(box, OUT_ZONE) and math.isclose(score, 0.6) and n == 2
    pick = fake_pick(zone)
    box, _, _ = pick_once(pick, zone, 0.1, [OUT_BAND], [0.95])
    assert box is None


def test_pick_prefers_the_locked_person_and_follows_it_while_leading(tmp_path):
    zone = ZoneTracker(write_zone(tmp_path), DEFAULT_TUNING, log=lambda m: None)
    pick = fake_pick(zone, reacquire_after=3)
    t = 0.0
    for _ in range(25):  # the zone locks IN_ZONE; PEAR tracks the higher-scoring OUT_ZONE it saw first
        box, _, _ = pick_once(pick, zone, t, [OUT_ZONE, IN_ZONE], [0.9, 0.8])
        t += 0.1
    assert zone.actor_id == 1 and np.allclose(box, OUT_ZONE)
    zone.lead = True  # between rounds: follow the zone's person
    box, _, _ = pick_once(pick, zone, t, [OUT_ZONE, IN_ZONE], [0.9, 0.8])
    assert np.allclose(box, IN_ZONE)
    zone.lead = False  # a round: plain IoU tracking from there
    box, _, _ = pick_once(pick, zone, t + 0.1, [OUT_ZONE, IN_ZONE], [0.9, 0.8])
    assert np.allclose(box, IN_ZONE)
    for i in range(3):  # lost: re-acquire prefers the locked person over the top score
        assert pick_once(pick, zone, t + 0.2 + i / 10, [OUT_BAND], [0.99])[0] is None
    box, _, _ = pick_once(pick, zone, t + 0.6, [OUT_ZONE, IN_ZONE], [0.9, 0.8])
    assert np.allclose(box, IN_ZONE)


def test_pick_without_a_zone_is_unchanged():
    pick = TrackedPersonPick(boxes_fn=lambda pred, ratio, shape: pred)
    box, _, _ = pick((np.array([OUT_BAND, IN_ZONE], float), np.array([0.9, 0.8])), 1.0, (512, 640))
    assert np.allclose(box, OUT_BAND)
