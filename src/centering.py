"""Border measurement and centring ratios on a warped card image."""
import cv2
import numpy as np


def centring_ratios(left, right, top, bottom):
    """Return (horizontal, vertical) centring as (a, b) pairs summing to 100."""
    h = left / (left + right) * 100 if (left + right) else 50.0
    v = top / (top + bottom) * 100 if (top + bottom) else 50.0
    return (round(h, 1), round(100 - h, 1)), (round(v, 1), round(100 - v, 1))


def find_inner_boundary(warped):
    """Find the inner artwork rectangle inside the warped card, or None.

    Real cards vary in design, so this only reports a boundary when a large
    inner quadrilateral is reliably detected; otherwise the caller should
    flag the card for manual review.
    """
    h, w = warped.shape[:2]
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (0.3 * w * h < area < 0.95 * w * h):
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        # Inner boundary must be inset from every card edge.
        if x < 5 or y < 5 or x + bw > w - 5 or y + bh > h - 5:
            continue
        if best is None or area > best[0]:
            best = (area, (x, y, bw, bh))
    return best[1] if best else None


def analyse_centring(warped):
    """Measure borders and centring. Returns a dict; 'manual_review' if unsure."""
    h, w = warped.shape[:2]
    inner = find_inner_boundary(warped)
    if inner is None:
        return {"manual_review": True,
                "reason": "Inner artwork boundary not reliably detected."}
    x, y, bw, bh = inner
    left, top = x, y
    right, bottom = w - (x + bw), h - (y + bh)
    horizontal, vertical = centring_ratios(left, right, top, bottom)
    return {
        "manual_review": False,
        "borders_px": {"left": int(left), "right": int(right),
                       "top": int(top), "bottom": int(bottom)},
        "horizontal_centring": horizontal,
        "vertical_centring": vertical,
        "inner_boundary": [int(x), int(y), int(bw), int(bh)],
    }
