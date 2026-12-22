import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))
from centering import centring_ratios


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
