# Copied from IB_Robot 1113_agi @ 8991e40a (src/manipulation_execution/test/test_actor_zone_core.py); only the package path changed
# (manipulation_execution -> x2u.zone). Keep it in step with 1113, do not edit the logic here.
"""The standing-zone actor core, rule by rule (dev plan A2, B1-B23, C1-C15).

``ZoneCore`` decides once per YOLOX refresh which person standing inside the
floor zone the mirror follows. The expectations here are written from the
design (x2_actor_select_design.md sections 5-8), not read off the code: each
test builds one scenario of the plan's table out of synthetic boxes and checks
what the design says the answer must be.

The zone is built in the test, not read from a file. It is a rectangle in the
1344x972 half stream so that zone coordinates can be worked out by hand:
x 472..872 and y 682..932, so u = (x - 472) / 400 and v = (932 - y) / 250. The
image band is x 200..1144. A person is a 400 px tall, 160 px wide box whose
feet are at the box's bottom centre, so b = 0.12 * 400 = 48 px and a body
core is 96 px wide. Refreshes are 1.0 s apart in camera time.

Where a scenario depends on the sticky foot x (design 6.2: the previous foot x
clamped into [x1 + b, x2 - b] of the new box), the comment next to the box
gives the foot that rule produces.
"""


import pytest

from x2u.zone.actor_zone_config import TuningConfig, ZoneConfig
from x2u.zone.actor_zone_core import (
    ACQUIRING,
    GRACE,
    HOLD,
    LOCKED,
    NO_ACTOR,
    Box,
    Homography,
    ZoneCore,
)

SIZE = (1344, 972)
LEFT, RIGHT, NEAR, FAR = 472.0, 872.0, 932.0, 682.0
ZONE_W, ZONE_D = RIGHT - LEFT, NEAR - FAR
BAND = (200.0, 1144.0)
ZONE = ZoneConfig(
    path="/test/actor_zone.yaml",
    sha256="z" * 64,
    image_size=SIZE,
    crop_x=BAND,
    floor_quad=((LEFT, NEAR), (RIGHT, NEAR), (RIGHT, FAR), (LEFT, FAR)),
    near_edge_margin_px=30,
    note="test",
)
DEFAULTS = TuningConfig()
THRESHOLD = 0.30
H = 400.0
W = 160.0
ZERO_BOX = (0.0, 0.0, 0.0, 0.0)


def person(x, y2, h=H, w=W, conf=0.9):
    """A standing person with feet at (x, y2)."""
    return Box("person", conf, (x - w / 2.0, y2 - h, x + w / 2.0, y2))


def at(u, v, **kwargs):
    """A standing person with feet at zone coordinates (u, v)."""
    return person(LEFT + u * ZONE_W, NEAR - v * ZONE_D, **kwargs)


def answer(core):
    return (core.state, core.present, core.actor_id, core.bbox, core.confidence)


class Feed:
    """A ZoneCore fed one refresh per call, camera stamps 1.0 s apart."""

    def __init__(self, tuning=DEFAULTS, zone=ZONE, start=100.0):
        self.core = ZoneCore(zone, tuning, THRESHOLD)
        self.stamp = start - 1.0
        self.answers = []

    def __call__(self, *boxes, dt=1.0):
        self.stamp += dt
        report = self.core.step(self.stamp, SIZE, list(boxes))
        assert report is not None, f"stamp {self.stamp} was not new"
        self.answers.append(answer(self.core))
        return report


def lock_on(feed, *boxes):
    """Two refreshes of the same people: ACQUIRING, then LOCKED (acquire_updates = 2)."""
    feed(*boxes)
    assert feed.core.state == ACQUIRING
    feed(*boxes)
    assert feed.core.state == LOCKED


def target_entry(report):
    return next(t for t in report["tracks"] if t["track"] == report["target_track"])


def other_track(report):
    """The one track in the report that is not the target's."""
    (track,) = [t["track"] for t in report["tracks"] if t["track"] != report["target_track"]]
    return track


# ---------------------------------------------------------------- A2: the homography


def test_trapezoid_corners_map_to_the_unit_square_corners():
    quad = ((452.0, 932.0), (892.0, 932.0), (812.0, 682.0), (532.0, 682.0))
    h = Homography(quad)
    for (x, y), expected in zip(quad, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), strict=True):
        u, v = h.to_zone(x, y)
        assert u == pytest.approx(expected[0], abs=1e-9)
        assert v == pytest.approx(expected[1], abs=1e-9)


# ---------------------------------------------------------------- B: picking and holding on


def test_one_person_entering_is_acquiring_then_locked_with_actor_id_one():
    feed = Feed()
    a = at(0.5, 0.5)
    assert feed.core.actor_id == NO_ACTOR
    feed(a)
    assert feed.core.state == ACQUIRING
    assert not feed.core.present
    assert feed.core.actor_id == NO_ACTOR
    assert feed.core.bbox == ZERO_BOX
    assert feed.core.confidence == 0.0
    assert feed.core.reason == "zone_acquiring"
    feed(a)
    assert feed.core.state == LOCKED
    assert feed.core.present
    assert feed.core.actor_id == 1
    assert feed.core.bbox == a.bbox
    assert feed.core.confidence == pytest.approx(0.9)
    assert feed.core.reason == "zone_locked"


def test_locked_actor_is_kept_when_a_higher_scoring_person_enters_the_zone():
    feed = Feed()
    a = at(0.3, 0.5)  # score 0.56
    lock_on(feed, a)
    b = at(0.55, 0.2)  # score 0.86; cores [544, 640] and [644, 740] do not overlap
    for _ in range(10):
        feed(a, b)
        assert feed.core.state == LOCKED
        assert feed.core.actor_id == 1
        assert feed.core.bbox == a.bbox


def test_eight_people_moving_outside_the_zone_or_the_band_do_not_change_the_actor():
    feed = Feed()
    a = at(0.5, 0.5)
    lock_on(feed, a)
    for i in range(10):
        s = 20.0 if i % 2 else -20.0
        others = [
            # In the band, behind the zone (v > 1).
            person(350.0 + s, 600.0, h=300.0),
            person(560.0 - s, 590.0, h=300.0),
            person(790.0 + s, 600.0, h=300.0),
            person(1000.0 - s, 610.0, h=300.0),
            # In the band, beside the zone.
            person(300.0 + s, 850.0),
            person(1050.0 - s, 850.0),
            # Outside the band.
            person(100.0 + s / 2.0, 850.0),
            person(1260.0 - s / 2.0, 850.0),
        ]
        feed(a, *others)
        assert feed.core.state == LOCKED
        assert feed.core.actor_id == 1
        assert feed.core.bbox == a.bbox
        assert feed.core.persons_count == 9


def step_across(feed):
    """B8: one step from the zone's left side to its right, a bystander standing outside."""
    a_left = at(0.1, 0.5)  # feet (512, 807)
    bystander = person(960.0, 807.0)  # u 1.22: outside the zone, inside the band
    lock_on(feed, a_left, bystander)
    # Box [752, 912]: the foot 512 is pushed to x1 + b = 800, u 0.82, still inside.
    a_right = at(0.9, 0.5)
    return [feed(a_right, bystander) for _ in range(3)], a_right


def test_missing_once_or_twice_is_grace_with_the_last_box_then_locked_again():
    feed = Feed()
    bystander = person(300.0, 650.0, h=300.0)  # in the band, outside the zone
    lock_on(feed, at(0.5, 0.5), bystander)
    last = person(676.0, 807.0, conf=0.8)
    feed(last, bystander)
    assert feed.core.bbox == last.bbox

    for _ in range(2):
        feed(bystander)
        assert feed.core.state == GRACE
        assert feed.core.present
        assert feed.core.actor_id == 1
        assert feed.core.bbox == last.bbox
        assert feed.core.confidence == pytest.approx(0.8)
        assert feed.core.reason == "zone_grace"

    back = person(672.0, 807.0, conf=0.7)
    feed(back, bystander)
    assert feed.core.state == LOCKED
    assert feed.core.bbox == back.bbox
    assert feed.core.confidence == pytest.approx(0.7)
    # The count was cleared: two more misses are grace again, not a release.
    feed(bystander)
    feed(bystander)
    assert feed.core.state == GRACE


def test_missing_three_times_in_a_row_releases_to_hold():
    feed = Feed()
    lock_on(feed, at(0.5, 0.5))
    feed()
    feed()
    assert feed.core.state == GRACE
    feed()
    assert feed.core.state == HOLD
    assert not feed.core.present
    assert feed.core.actor_id == NO_ACTOR
    assert feed.core.bbox == ZERO_BOX
    assert feed.core.confidence == 0.0
    assert feed.core.reason == "zone_hold"


@pytest.mark.parametrize(
    "outside",
    [
        pytest.param(person(380.0, 807.0), id="left"),  # foot pushed to 412, u -0.15
        pytest.param(person(964.0, 807.0), id="right"),  # foot pushed to 932, u 1.15
        pytest.param(person(672.0, 650.0), id="far"),  # v 1.128
        pytest.param(person(672.0, 950.0), id="near"),  # v -0.072, feet still in the frame
    ],
)
def test_three_refreshes_outside_releases_in_every_direction(outside):
    feed = Feed()
    lock_on(feed, person(672.0, 807.0))
    feed(outside)
    assert feed.core.state == GRACE
    feed(outside)
    assert feed.core.state == GRACE
    feed(outside)
    assert feed.core.state == HOLD
    assert not feed.core.present


# ---------------------------------------------------------------- C: occlusion, release, hold


def legs_blocked(feed):
    """C1: someone steps right in front of the actor and hides their legs."""
    a = person(672.0, 807.0)
    lock_on(feed, a)
    # a's bottom is 0.2 h higher (box height 320, core [633.6, 710.4]); the
    # blocker's core [624, 720] covers it, its bottom 173 px lower.
    a_cut = Box("person", 0.9, (592.0, 407.0, 752.0, 727.0))
    blocker = person(672.0, 900.0)
    return [feed(a_cut, blocker) for _ in range(3)]


def test_rule_o_someone_in_front_hiding_the_legs_releases_after_three():
    feed = Feed()
    reports = legs_blocked(feed)
    for report in reports[:2]:
        assert report["state"] == GRACE
        assert target_entry(report)["occluded_by"] == other_track(report)
        # The reference stays at the last good position (y2 807).
        assert target_entry(report)["dy"] == pytest.approx(-0.2)
    assert reports[2]["state"] == HOLD
    assert not feed.core.present


def follow_the_box(feed):
    """C5: b jumps from beside a to right in front of a within one refresh."""
    a = person(672.0, 807.0)
    lock_on(feed, a)
    b_side = person(780.0, 830.0)  # core [732, 828], no overlap with a's [624, 720]
    feed(a, b_side)
    feed(a, b_side)
    # Only b's box is left. a's track: dx 0, dy 73 -> 0.18; b's track: foot
    # 780 -> 704, dx -76, dy 50 -> 0.23. a's track is nearer and takes it.
    b_front = person(672.0, 880.0)
    return [feed(b_front), feed(b_front)], b_front


def slow_cover(feed):
    """C6: b walks in front of a over four refreshes."""
    a = person(672.0, 807.0)
    lock_on(feed, a)
    reports = [feed(a, person(840.0, 880.0))]
    # b's foot: 840 -> 822 -> 772 -> 722. At 722 its core [674, 770] overlaps
    # a's [624, 720] by 46 px (> 28.8): rule O.
    for x in (790.0, 740.0, 690.0):
        reports.append(feed(a, person(x, 880.0)))
    # Then a is hidden: b's box stays with b's own track (foot 722 -> 704).
    b_front = person(672.0, 880.0)
    reports.append(feed(b_front))
    reports.append(feed(b_front))
    return reports


SCENARIOS = {
    "follow_the_box": lambda feed: follow_the_box(feed)[0],
    "slow_cover": slow_cover,
    "step_across": lambda feed: step_across(feed)[0],
}


def leave_with_b_waiting(feed):
    a = at(0.5, 0.5)
    b = at(0.15, 0.5)  # score 0.38, core [484, 580]
    lock_on(feed, a, b)
    assert feed.core.bbox == a.bbox
    for _ in range(3):
        feed(b)
    assert feed.core.state == HOLD
    return b


def test_after_a_release_nobody_is_picked_until_the_hold_ends_then_b_gets_a_new_id():
    feed = Feed()
    b = leave_with_b_waiting(feed)
    for dt in (1.0, 1.0, 0.9):  # 2.9 s of camera time after the release
        feed(b, dt=dt)
        assert feed.core.state == HOLD
        assert not feed.core.present
        assert feed.core.actor_id == NO_ACTOR
    feed(b, dt=0.6)  # 3.5 s
    assert feed.core.state == ACQUIRING
    assert not feed.core.present
    feed(b)
    assert feed.core.state == LOCKED
    assert feed.core.actor_id == 2
    assert feed.core.bbox == b.bbox


def test_camera_time_going_back_clears_tracks_and_restarts_the_hold():
    feed = Feed()
    a = at(0.5, 0.5)
    bystander = person(300.0, 650.0, h=300.0)
    lock_on(feed, a, bystander)
    assert feed.core.track_count == 2

    feed.stamp = 49.0
    feed(a)  # stamp 50, earlier than 101
    assert feed.core.state == HOLD
    assert not feed.core.present
    assert feed.core.track_count == 1, "the bystander's track is gone"
    feed(a)
    feed(a)
    assert feed.core.state == HOLD
    feed(a, dt=1.5)  # 3.5 s after 50
    assert feed.core.state == ACQUIRING
    feed(a)
    assert feed.core.state == LOCKED
    assert feed.core.actor_id == 2


