import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from card_detection import detect_card_corners, order_points


def test_order_points_labels_corners():
    shuffled = np.array([[400, 500], [100, 100], [100, 500], [400, 100]],
                        dtype="float32")
    ordered = order_points(shuffled)
    assert ordered.tolist() == [[100, 100], [400, 100], [400, 500], [100, 500]]


def test_detects_rotated_card_like_rectangle():
    image = np.full((900, 700, 3), 40, np.uint8)
    corners = np.array([[180, 120], [520, 180], [460, 760], [120, 700]],
                       np.int32)
    cv2.fillPoly(image, [corners], (240, 240, 240))
    detected = detect_card_corners(image)
    assert detected is not None
    # Each detected corner should land near one true corner.
    for point in detected:
        distances = np.linalg.norm(corners - point, axis=1)
        assert distances.min() < 25


def test_blank_image_has_no_card():
    image = np.full((900, 700, 3), 40, np.uint8)
    assert detect_card_corners(image) is None
