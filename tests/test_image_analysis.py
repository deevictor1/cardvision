import cv2
import numpy as np

from src.image_analysis import highlight_anomalies


def blank_card(value=200):
    return np.full((880, 630, 3), value, dtype=np.uint8)


def test_compact_dark_spot_is_flagged():
    card = blank_card()
    cv2.circle(card, (315, 440), 12, (40, 40, 40), -1)
    _, boxes = highlight_anomalies(card)
    assert len(boxes) == 1
    x, y, w, h = boxes[0]
    assert x <= 315 <= x + w and y <= 440 <= y + h


def test_long_thin_print_line_is_not_flagged():
    card = blank_card()
    cv2.rectangle(card, (60, 430), (570, 438), (40, 40, 40), -1)
    _, boxes = highlight_anomalies(card)
    assert boxes == []


def test_faint_smudge_below_threshold_is_not_flagged():
    card = blank_card()
    cv2.circle(card, (315, 440), 14, (175, 175, 175), -1)
    _, boxes = highlight_anomalies(card)
    assert boxes == []
