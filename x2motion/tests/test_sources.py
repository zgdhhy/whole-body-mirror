"""x2u.live.sources: the camera's full view scaled down (capture modes, scaling, MJPG decoding, source names)."""

import cv2
import numpy as np
import pytest

from x2u.live import sources
from x2u.live.sources import decode, parse_capture, parse_source, scale_to_width


def test_capture_modes():
    assert parse_capture("1280x1024") == (1280, 1024)
    assert parse_capture("640X512") == (640, 512)
    assert parse_capture("default") is None and parse_capture("") is None and parse_capture(None) is None


def test_the_full_frame_is_scaled_not_cropped():
    image = np.zeros((1024, 1280, 3), np.uint8)
    image[:, :640] = 200  # left half bright: a crop of the middle would be half bright, half dark at another split
    out = scale_to_width(image, 640)
    assert out.shape == (512, 640, 3)
    assert out[:, :318].min() == 200 and out[:, 322:].max() == 0
    assert scale_to_width(image, 0) is image and scale_to_width(out, 640) is out


def test_decode_keeps_the_mjpg_bytes():
    image = np.full((64, 80, 3), 90, np.uint8)
    ok, jpeg = cv2.imencode(".jpg", image)
    assert ok
    decoded, raw = decode(jpeg.reshape(1, -1))
    assert decoded.shape == (64, 80, 3) and raw == jpeg.tobytes()
    same, none = decode(image)
    assert same is image and none is None


def test_source_names(monkeypatch):
    opened = []
    monkeypatch.setattr(sources, "WebcamSource", lambda dev, capture, width: opened.append(("webcam", dev, capture, width)))
    monkeypatch.setattr(sources, "RosImageSource",
                        lambda topic, width, autostart: opened.append(("ros", topic, width, autostart)))
    parse_source("webcam")
    parse_source("webcam:2", capture="default")
    parse_source("webcam:/dev/v4l/by-id/cam")
    parse_source("ros")
    parse_source("ros:/other/compressed", autostart=False)
    assert opened == [("webcam", 0, (1280, 1024), 640), ("webcam", 2, None, 0),
                      ("webcam", "/dev/v4l/by-id/cam", (1280, 1024), 640),
                      ("ros", sources.ROS_TOPIC, 640, True), ("ros", "/other/compressed", 640, False)]
    with pytest.raises(ValueError):
        parse_source("rtsp://camera")
