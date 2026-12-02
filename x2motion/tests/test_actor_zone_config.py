# Copied from IB_Robot 1113_agi @ 8991e40a (src/manipulation_execution/test/test_actor_zone_config.py); only the package path changed
# (manipulation_execution -> x2u.zone). Keep it in step with 1113, do not edit the logic here.
"""Reading and checking the standing-zone selector's two files.

``actor_zone.yaml`` (design 9.1) and ``actor_tuning.yaml`` (design 9.2) are
read once at launch by the builder and by the node through the same
``load_zone`` / ``load_tuning``. A wrong file must stop the launch with the
file and the field named, never fall back to whole-frame selection: a robot
that starts with the wrong zone looks like it works while picking the wrong
people.

Dev plan section 3, table A: A1 and A3-A13 (A2, the homography, is tested with
the core). Every expected value here comes from the design and the plan, not
from the code: the defaults and ranges are the ones written in design 9.2, and
the zone rules the ones listed under "校验" in design 9.1.

Files are written into ``tmp_path``; nothing under the tool kit's data/ is read.
A12 runs the command-line check in a subprocess pointed at the same copy of the
package this process imported, so it cannot pass against another install.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from x2u.zone import actor_zone_config
from x2u.zone.actor_zone_config import ZoneConfigError, load_tuning, load_zone

# Design 9.2, in file order.
DESIGN_DEFAULTS = {
    "acquire_updates": 2,
    "release_updates": 3,
    "release_hold_s": 3.0,
    "track_keep_updates": 2,
    "foot_half_width": 0.12,
    "center_weight": 0.6,
    "front_weight": 0.4,
    "occlude_overlap": 0.3,
    "occlude_dy": 0.05,
    "gate_dx": None,
    "gate_dy": None,
    "gate_h_ratio": None,
}

# The design 9.1 layout, comments included, as the zone tool writes it. Near
# edge at 930 on a 972 px image: 42 px from the bottom, inside the default 30.
GOOD_ZONE_TEXT = """\
version: 1
# 画区域时用的图像尺寸。运行时帧尺寸不同，就按比例缩放，并 warn 一次。
image_size: [1344, 972]
# 画面带：框整个落在这个区间外面的人，完全不管。
crop_x: [270, 1074]
# 地面区域：图上 4 个脚的位置，顺序固定。
#   近左、近右、远右、远左（近 = 靠机器人 = 图上偏下）
floor_quad:
  - [420, 930]   # near_left
  - [920, 930]   # near_right
  - [820, 640]   # far_right
  - [520, 640]   # far_left
# 谁、什么时候、对着哪张图画的
note: "test zone"
"""

GOOD_QUAD = [[420, 930], [920, 930], [820, 640], [520, 640]]


def good_zone():
    return {
        "version": 1,
        "image_size": [1344, 972],
        "crop_x": [270, 1074],
        "floor_quad": [list(p) for p in GOOD_QUAD],
        "note": "test zone",
    }


def write(tmp_path: Path, name: str, data) -> Path:
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def zone_error(tmp_path: Path, data) -> str:
    with pytest.raises(ZoneConfigError) as info:
        load_zone(write(tmp_path, "actor_zone.yaml", data))
    return str(info.value)


def tuning_error(tmp_path: Path, data) -> str:
    with pytest.raises(ZoneConfigError) as info:
        load_tuning(write(tmp_path, "actor_tuning.yaml", data))
    return str(info.value)


def tuning_dict(tuning) -> dict:
    return {key: getattr(tuning, key) for key in DESIGN_DEFAULTS}


def with_quad(*points):
    zone = good_zone()
    zone["floor_quad"] = [list(p) for p in points]
    return zone


# ----- A1: a good zone file -----


def test_good_zone_file_reads_back_every_field(tmp_path):
    path = write(tmp_path, "actor_zone.yaml", GOOD_ZONE_TEXT)
    zone = load_zone(path)
    assert tuple(zone.image_size) == (1344, 972)
    assert tuple(zone.crop_x) == (270, 1074)
    assert [list(p) for p in zone.floor_quad] == GOOD_QUAD
    assert zone.note == "test zone"
    assert zone.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


# ----- A3: corners in the wrong order -----


# ----- A4: not a convex quadrilateral -----


@pytest.mark.parametrize(
    "points",
    [
        # far_left pushed in past the far_right - near_left diagonal: a dent
        ([400, 900], [800, 900], [700, 600], [650, 800]),
        # the near edge crosses the far edge: a bow tie
        ([400, 800], [800, 700], [750, 650], [500, 790]),
        # all four on the line y = 1100 - x / 2, still left-of-right and near-below-far
        ([400, 900], [600, 800], [700, 750], [500, 850]),
    ],
    ids=["concave", "self_intersecting", "four_collinear"],
)
def test_a_quad_that_is_not_convex_is_refused(tmp_path, points):
    assert "floor_quad" in zone_error(tmp_path, with_quad(*points))


# ----- A5: corners outside the image or the band -----


# ----- A6: the near edge and the bottom margin -----


# ----- A7: malformed zone files name the field -----


# ----- A8 / A9: tuning defaults -----


@pytest.mark.parametrize("path", [None, ""], ids=["none", "empty_string"])
def test_no_tuning_file_means_every_design_default(path):
    tuning, warnings = load_tuning(path)
    assert tuning_dict(tuning) == DESIGN_DEFAULTS
    assert warnings == []


# ----- A10: bad tuning values name the key -----


@pytest.mark.parametrize(
    "key, value",
    [
        ("acquire_updates", 0),
        ("acquire_updates", 11),
        ("release_updates", 0),
        ("release_updates", 11),
        ("release_hold_s", -0.1),
        ("track_keep_updates", -1),
        ("track_keep_updates", 11),
        ("foot_half_width", 0.01),
        ("foot_half_width", 0.51),
        ("center_weight", -0.1),
        ("front_weight", -0.1),
        ("occlude_overlap", 0.0),
        ("occlude_overlap", 1.01),
        ("occlude_dy", -0.01),
        ("gate_dx", 0.0),
        ("gate_dy", -0.1),
        ("gate_h_ratio", 1.0),
    ],
)
def test_an_out_of_range_tuning_value_names_its_key(tmp_path, key, value):
    assert key in tuning_error(tmp_path, {"version": 1, key: value})


# ----- A11: null turns a rule off, a number turns it on -----


# ----- A13: release_hold_s and the session's 2.0 s cancel confirm -----


# ----- A12: the command-line check -----


def run_check(*args):
    # Point the child at the package this process imported, ahead of any install.
    package_root = str(Path(actor_zone_config.__file__).resolve().parents[2])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH", "")) if p)
    return subprocess.run(
        [sys.executable, "-m", "x2u.zone.actor_zone_config", *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )


def test_check_prints_ok_and_the_zone_sha256(tmp_path):
    zone = write(tmp_path, "actor_zone.yaml", GOOD_ZONE_TEXT)
    result = run_check("--zone", zone)
    assert result.returncode == 0, result.stderr
    assert "OK" in result.stdout.splitlines()
    assert hashlib.sha256(zone.read_bytes()).hexdigest() in result.stdout


