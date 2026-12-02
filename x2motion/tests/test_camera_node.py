"""x2u.camera.node without ROS: the frame size read from the MJPG bytes, and its check against --size."""

import numpy as np
import pytest

from x2u.camera.node import SizeCheck, jpeg_size

cv2 = pytest.importorskip("cv2")


def jpeg(w, h):
    return cv2.imencode(".jpg", np.zeros((h, w, 3), np.uint8))[1].tobytes()


def test_jpeg_size():
    assert jpeg_size(jpeg(640, 512)) == (640, 512)
    assert jpeg_size(jpeg(1280, 1024)) == (1280, 1024)
    assert jpeg_size(b"not a jpeg") is None and jpeg_size(b"\xff\xd8\xff") is None


def test_a_wrong_size_is_an_error_every_period_while_it_lasts():
    check = SizeCheck((1280, 1024), every_s=10.0)
    assert check(jpeg(1280, 1024), 0.0) is None
    wrong = jpeg(640, 480)
    level, message = check(wrong, 1.0)
    assert level == "error" and "1280x1024" in message and "640x480" in message
    assert check(wrong, 5.0) is None and check(wrong, 10.9) is None
    assert check(wrong, 11.0)[0] == "error"
    assert check(jpeg(1280, 1024), 12.0)[0] == "info" and check(jpeg(1280, 1024), 30.0) is None
    assert SizeCheck(None)(wrong, 0.0) is None  # the driver's default mode: nothing asked
