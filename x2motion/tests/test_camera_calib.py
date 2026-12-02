"""F2 camera calibration: intrinsics solve, the calibration file model (projection round trips)."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from x2u.calib.intrinsics import PATTERN, board_points, next_view, solve
from x2u.live.camera_calib import CameraCalib, pitch_roll_deg, world_from_up
from x2u.live.geometry import CAMERA_TO_Z_UP, camera_to_world

K_TRUE = np.array([[540.0, 0, 650], [0, 541, 520], [0, 0, 1]])
DIST_TRUE = np.array([-0.01, -0.012, 0.0, 0.0, 0.003])


def test_intrinsics_solve_recovers_synthetic_camera(tmp_path):
    rng = np.random.default_rng(0)
    obj = board_points()
    n = 0
    while n < 20:
        r = Rotation.from_euler("xyz", rng.uniform(-35, 35, 3), degrees=True).as_rotvec()
        t = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5), rng.uniform(1.5, 2.5)]) - \
            Rotation.from_rotvec(r).apply(obj.mean(0))
        uv, _ = cv2.projectPoints(obj, r, t, K_TRUE, DIST_TRUE)
        uv = uv.reshape(-1, 2) + rng.normal(0, 0.1, (len(obj), 2))
        if not ((uv > 0).all() and (uv[:, 0] < 1280).all() and (uv[:, 1] < 1024).all()):
            continue
        np.save(tmp_path / f"view_{n:03d}_corners.npy", uv.astype(np.float32))
        n += 1
    (tmp_path / "capture.json").write_text(json.dumps({"image_wh": [1280, 1024], "pattern": list(PATTERN),
                                                       "square_m": 0.08}))
    res = solve(tmp_path, tmp_path / "intrinsics.yaml")
    assert res["rms_px"] < 0.2 and res["views"] == 20
    assert np.allclose(res["K"], K_TRUE, atol=1.5)

    assert [p.name for p in tmp_path.glob(".*")] == []  # intrinsics.yaml written atomically, no temp left


def test_capture_numbers_new_views_after_the_highest(tmp_path):
    assert next_view(tmp_path) == 0
    for i in range(10):
        np.save(tmp_path / f"view_{i:03d}_corners.npy", np.zeros((2, 2), np.float32))
        (tmp_path / f"view_{i:03d}.png").write_bytes(b"")
    for f in ("view_003.png", "view_003_corners.npy"):  # one deleted by hand
        (tmp_path / f).unlink()
    assert next_view(tmp_path) == 10  # not 9 (the count): view_009 stays
    (tmp_path / "view_012.png").write_bytes(b"")  # an image whose corners were not saved
    assert next_view(tmp_path) == 13


def _calib(up_cam, height=1.4):
    R = world_from_up(up_cam)
    return CameraCalib((1280, 1024), K_TRUE.copy(), DIST_TRUE.copy(), R, np.array([2.5, 0.3, height]))


def test_world_from_up_matches_the_level_and_pitched_camera():
    assert np.allclose(world_from_up([0, -1, 0]), CAMERA_TO_Z_UP)
    th = np.deg2rad(12)
    up = np.array([0, -np.cos(th), -np.sin(th)])  # a camera pitched down sees up tilted back (-z)
    assert np.allclose(world_from_up(up), camera_to_world(12).as_matrix(), atol=1e-12)
    assert np.allclose(pitch_roll_deg(world_from_up(up)), (12, 0), atol=1e-9)


def test_pixel_ground_round_trip_and_scaled_image():
    up = Rotation.from_euler("xz", [-15, 3], degrees=True).apply([0, -1, 0])
    cal = _calib(up)
    xy = np.array([[0, 0], [0.5, -0.4], [-1.0, 0.6], [-0.5, 1.0]])
    uv = cal.ground_to_pixel(xy)
    assert np.allclose(cal.pixel_to_ground(uv), xy, atol=1e-6)
    half = cal.ground_to_pixel(xy, (640, 512))
    assert np.allclose(half, uv / 2, atol=1e-9)
    assert np.allclose(cal.pixel_to_ground(half, (640, 512)), xy, atol=1e-6)
    sky = cal.pixel_to_ground([[640, 5]])  # above the horizon
    assert np.isnan(sky).all()
    with pytest.raises(ValueError):
        cal.K_for((640, 480))


def _synthetic_obs(pitch_deg, roll_deg, cam_h, rng, noise_px=1.5):
    from x2u.calib.ground import PersonObs, up_from_angles

    R = world_from_up(up_from_angles(np.deg2rad(pitch_deg), np.deg2rad(roll_deg)))
    centre = np.array([0.0, 0.0, cam_h])

    def px(p):
        pc = (np.atleast_2d(p) - centre) @ R
        uv, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K_TRUE, DIST_TRUE)
        return uv.reshape(-1, 2)

    stations = {"near_left": (-2.2, 0.7), "near_right": (-2.2, -0.7), "far_right": (-4.2, -0.8),
                "far_left": (-4.2, 0.8), "centre": (-3.1, 0.0)}
    obs = []
    for name, (x, y) in stations.items():
        for k in range(4):
            g = np.array([x, y]) + rng.normal(0, 0.03, 2)
            feet = np.array([[g[0] - 0.1, g[1] + 0.1, 0.03], [g[0] - 0.1, g[1] - 0.1, 0.03],
                             [g[0] + 0.1, g[1] + 0.1, 0.03], [g[0] + 0.1, g[1] - 0.1, 0.03]])
            body = {lv: px([g[0], g[1], z])[0] + rng.normal(0, noise_px, 2)
                    for lv, z in (("hip", 0.92), ("shoulder", 1.40), ("ear", 1.58))}
            obs.append(PersonObs(f"{name}_{k}", name, px(feet) + rng.normal(0, noise_px, (4, 2)), body))
    return obs, px


@pytest.mark.slow
def test_fit_ground_from_feet_recovers_tilt_height_and_origin(tmp_path):
    from x2u.calib.ground import fit_observations, set_origin, set_scale

    rng = np.random.default_rng(1)
    intr = {"K": K_TRUE.tolist(), "dist": DIST_TRUE.tolist(), "image_wh": [1280, 1024]}
    for pitch, roll in ((14.0, 3.0), (2.0, -4.0), (25.0, 0.0)):
        obs, px = _synthetic_obs(pitch, roll, 1.45, rng)
        marker = px([[-2.0, 0.0, 0], [-2.0, 0.14, 0], [-2.14, 0.14, 0], [-2.14, 0.0, 0]])[[2, 0, 3, 1]]
        meta = {"origin_px": px([-3.0, 0.2, 0.0])[0].tolist(),
                "scale_marker": {"corners_px": marker.tolist(), "size_m": 0.14}}
        out = fit_observations(obs, intr, meta, out=tmp_path / "camera.yaml")
        cal = CameraCalib.load(out)
        p, r = pitch_roll_deg(cal.R)
        assert abs(p - pitch) < 0.5 and abs(r - roll) < 0.5, (p, r)
        assert abs(cal.height - 1.45) < 0.05
        assert np.allclose(cal.pixel_to_ground([meta["origin_px"]])[0], 0, atol=0.05)
        assert np.allclose(cal.t[:2], [3.0, -0.2], atol=0.12)
    # Without a marker: the assumed person height; set_scale then fixes the metres, set_origin moves the origin.
    meta.pop("scale_marker")
    cal0 = CameraCalib.load(fit_observations(obs, intr, meta, out=tmp_path / "camera.yaml"))
    assert cal0.raw["scale"]["source"] == "assumed_height"
    cal1 = CameraCalib.load(set_scale(marker, 0.14, calib=tmp_path / "camera.yaml"))
    assert abs(cal1.height - 1.45) < 0.05 and np.allclose(cal1.R, cal0.R)
    cal2 = CameraCalib.load(set_origin(px([-2.5, -0.5, 0.0])[0], calib=tmp_path / "camera.yaml"))
    assert np.allclose(cal2.t[:2], [2.5, 0.5], atol=0.1)


@pytest.mark.slow
def test_person_scale_from_measured_body_heights(tmp_path, monkeypatch):
    """The person's body heights measured under a known ground give the scale of a fit from the feet; the marker
    then only checks it (a warning when off) and gives the origin."""
    import yaml

    import x2u.calib.ground as gr
    from x2u.calib.ground import (
        CalibError,
        fit_observations,
        load_person,
        person_heights,
        set_scale,
        up_from_angles,
    )

    rng = np.random.default_rng(4)
    intr = {"K": K_TRUE.tolist(), "dist": DIST_TRUE.tolist(), "image_wh": [1280, 1024]}
    obs, px = _synthetic_obs(6.0, -3.0, 1.35, rng, noise_px=1.0)
    known = CameraCalib((1280, 1024), K_TRUE.copy(), DIST_TRUE.copy(),
                        world_from_up(up_from_angles(np.deg2rad(6.0), np.deg2rad(-3.0))), np.array([0.0, 0.0, 1.35]))
    m = person_heights(obs, known)
    for lv, h in (("hip", 0.92), ("shoulder", 1.40), ("ear", 1.58)):
        assert abs(m["heights_m"][lv] - h) < 0.01, (lv, m)
    person = {"name": "p", "heights_m": m["heights_m"], "path": "-"}
    x0, y0, a = -2.5, 0.3, 0.14
    marker = px([[x0 - a, y0 + a, 0], [x0 - a, y0, 0], [x0, y0 + a, 0], [x0, y0, 0]])
    for size, warned in ((a, False), (0.16, True)):
        meta = {"scale_marker": {"corners_px": marker.tolist(), "size_m": size}}
        raw = yaml.safe_load(fit_observations(obs, intr, meta, out=tmp_path / "camera.yaml", person=person).read_text())
        assert raw["scale"]["source"] == "person" and abs(raw["camera_height_m"] - 1.35) < 0.02, raw["camera_height_m"]
        assert abs(raw["scale"]["marker_check"]["side_m"] - a) < 0.005
        assert ("marker" in raw.get("warnings", {})) == warned
        assert raw["origin"] == "marker" and np.allclose(raw["t"][:2], [-(x0 - a / 2), -(y0 + a / 2)], atol=0.05)
    # A marker click on the person-scaled file checks only (force: rescales).
    h = raw["camera_height_m"]
    raw = yaml.safe_load(set_scale(marker, a, calib=tmp_path / "camera.yaml").read_text())
    assert raw["camera_height_m"] == h and "warnings" not in raw
    raw = yaml.safe_load(set_scale(marker, 0.16, calib=tmp_path / "camera.yaml", force=True).read_text())
    assert raw["scale"]["source"] == "marker" and raw["camera_height_m"] > h * 1.1
    # The person file: auto takes the only one (or meta.json's name), off none.
    monkeypatch.setattr(gr, "PERSON_DIR", tmp_path)
    assert load_person("auto", {}) == (None, None)
    (tmp_path / "person_p.yaml").write_text(yaml.safe_dump({"name": "p", "heights_m": m["heights_m"]}))
    assert load_person("auto", {})[0]["name"] == "p" and load_person("off", {}) == (None, None)
    (tmp_path / "person_q.yaml").write_text(yaml.safe_dump({"name": "q", "heights_m": m["heights_m"]}))
    got, warning = load_person("auto", {})
    assert got is None and warning
    assert load_person("auto", {"person": "q"})[0]["name"] == "q"
    with pytest.raises(CalibError):
        load_person("auto", {"person": "r"})


def test_crop_ray_rotation_turns_z_onto_the_bbox_ray():
    from x2u.live.pear_pose import crop_ray_rotation

    cal = _calib(Rotation.from_euler("x", -3, degrees=True).apply([0, -1, 0]))
    wh = (640, 512)
    for bbox in ((280.0, 100.0, 380.0, 420.0), (40.0, 150.0, 120.0, 500.0)):
        R = crop_ray_rotation(bbox, wh, cal)
        d = cal.rays([[(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]], wh)[0]
        assert np.allclose(R @ [0, 0, 1], d / np.linalg.norm(d), atol=1e-12)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        assert abs((Rotation.from_matrix(R).as_rotvec())[2]) < 1e-12  # no roll about the optical axis
    centred = cal.project(np.array([[0.0, 0.0, 3.0]]), wh)[0]
    assert np.allclose(crop_ray_rotation((*(centred - 20), *(centred + 20)), wh, cal), np.eye(3), atol=1e-6)


def test_without_calibration_the_runtime_is_unchanged(tmp_path, monkeypatch):
    """No camera.yaml: the assumed Pinhole reproduces the pre-calibration arithmetic bit for bit."""
    import x2u.live.camera_calib as cc
    from x2u.live.contact import ImageFootContact
    from x2u.live.pear_pose import pear_root_camera
    from x2u.live.root import focal_from_hfov

    monkeypatch.setattr(cc, "CAMERA_FILE", tmp_path / "camera.yaml")
    for spec in ("off", None, "auto"):
        cam = cc.load_camera(spec, pitch_down_deg=8.0, hfov_deg=70.0)
        assert isinstance(cam, cc.Pinhole)
        assert np.array_equal(cam.to_world.as_matrix(), camera_to_world(8.0).as_matrix())
    raw, bbox, pelvis = np.array([0.03, -0.6, 0.5]), np.array([280.0, 100.0, 380.0, 420.0]), np.array([0, 0.35, 0.02])
    old = pear_root_camera(raw, bbox, pelvis, (640, 512), focal_from_hfov(640, 70.0))
    assert np.array_equal(pear_root_camera(raw, bbox, pelvis, (640, 512), cam), old)
    rng = np.random.default_rng(0)
    a, b = ImageFootContact(70.0), ImageFootContact(cam)
    for _ in range(20):
        joints = rng.normal(0, 0.4, (22, 3))
        assert np.array_equal(a.update(joints, old, bbox, (640, 512), 1 / 30), b.update(joints, old, bbox, (640, 512), 1 / 30))
    assert np.array_equal(a.pos, b.pos)
    yaml_path = tmp_path / "camera.yaml"
    cc.save({"version": 1, "image_wh": [1280, 1024], "K": K_TRUE, "dist": DIST_TRUE, "R": np.eye(3),
             "t": [0, 0, 1.4]}, yaml_path)
    assert isinstance(cc.load_camera("auto"), cc.CameraCalib)
    assert isinstance(cc.load_camera(yaml_path), cc.CameraCalib)
    with pytest.raises(FileNotFoundError):
        cc.load_camera(tmp_path / "missing.yaml")


def test_calibrated_root_and_contact_use_k_and_distortion():
    """With a calibration the pelvis lies on the undistorted ray of its (distorted) pixel, its depth uses the
    calibrated focal, and the contact's projection lands back on the image pixels."""
    from x2u.live.contact import ImageFootContact
    from x2u.live.pear_pose import CAM_FOCAL_NDC, CROP_EXPAND, pear_root_camera

    cal = _calib(Rotation.from_euler("x", -12, degrees=True).apply([0, -1, 0]))
    raw, pelvis = np.array([0.03, -0.6, 0.5]), np.array([0.0, 0.35, 0.02])
    wh = (640, 512)
    for bbox in (np.array([280.0, 100.0, 380.0, 420.0]), np.array([40.0, 150.0, 120.0, 400.0])):
        p = pear_root_camera(raw, bbox, pelvis, wh, cal)
        s = raw[2] + 1.5
        pc = np.array([-pelvis[0] + raw[0], -pelvis[1] + raw[1], pelvis[2] + CAM_FOCAL_NDC / s])
        side = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * CROP_EXPAND
        uv = [(bbox[0] + bbox[2]) / 2 - CAM_FOCAL_NDC * pc[0] / pc[2] * side / 2,
              (bbox[1] + bbox[3]) / 2 - CAM_FOCAL_NDC * pc[1] / pc[2] * side / 2]
        assert np.allclose(cal.project(p, wh)[0], uv, atol=1e-6)
        K = cal.K_for(wh)
        assert abs(p[2] - pc[2] * (K[0, 0] + K[1, 1]) / 2 / (CAM_FOCAL_NDC / 2 * side)) < 1e-9
    c = ImageFootContact(cal)
    assert c.camera is cal
    c.update(np.zeros((22, 3)), p, bbox, wh, 1 / 30)
    assert np.allclose(c.pos[0] / (1.65 / (bbox[3] - bbox[1])), cal.project(p, wh)[0], atol=1e-6)


def test_level_is_a_bounded_residual_with_a_calibration():
    from x2u.core.robot import load_robot
    from x2u.live.camera_calib import Pinhole
    from x2u.live.pipeline import LEVEL_RESIDUAL_DEG, LivePipeline

    class Perception:
        name = "mediapipe"

    robot, p = load_robot(), Perception()
    for camera, deg in ((_calib([0, -1, 0]), LEVEL_RESIDUAL_DEG), (Pinhole(), 30.0)):
        p.camera = camera
        assert np.isclose(LivePipeline(robot, p, level="com").level.max_rad, np.deg2rad(deg))
    assert np.isclose(LivePipeline(robot, p, level="com", level_max_deg=12).level.max_rad, np.deg2rad(12))
    # auto: M1 without a calibration (as com), off with one; an explicit com keeps it on.
    p.camera = Pinhole()
    assert np.isclose(LivePipeline(robot, p, level="auto").level.max_rad, np.deg2rad(30))
    p.camera = _calib([0, -1, 0])
    assert LivePipeline(robot, p, level="auto").level is None
    assert LivePipeline(robot, p, level="com").level is not None
