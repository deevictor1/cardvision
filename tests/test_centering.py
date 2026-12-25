import pathlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from centering import analyse_centring, centring_ratios


def test_perfect_centring():
    horizontal, vertical = centring_ratios(50, 50, 60, 60)
    assert horizontal == (50.0, 50.0)
    assert vertical == (50.0, 50.0)


def test_off_centre():
    horizontal, vertical = centring_ratios(42, 38, 35, 45)
    assert horizontal == (52.5, 47.5)
    assert vertical == (43.8, 56.2)


def test_ratios_sum_to_100():
    horizontal, vertical = centring_ratios(31, 57, 22, 71)
    assert abs(sum(horizontal) - 100) < 0.2
    assert abs(sum(vertical) - 100) < 0.2


def test_analyse_centring_measures_border_colour_frame():
    # White border frame around a blue inner area, known border widths.
    warped = np.full((880, 630, 3), 255, np.uint8)
    cv2.rectangle(warped, (42, 35), (630 - 38, 880 - 45), (200, 80, 20), -1)
    result = analyse_centring(warped)
    assert result["manual_review"] is False
    borders = result["borders_px"]
    assert abs(borders["left"] - 42) <= 4
    assert abs(borders["right"] - 38) <= 4
    assert abs(borders["top"] - 35) <= 4
    assert abs(borders["bottom"] - 45) <= 4


def test_analyse_centring_flags_uniform_image_for_manual_review():
    warped = np.full((880, 630, 3), 120, np.uint8)
    assert analyse_centring(warped)["manual_review"] is True
