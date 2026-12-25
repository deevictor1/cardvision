"""Card detection and perspective correction with OpenCV.

Detection is deliberately multi-strategy. A single Canny threshold missed
real cards when the card edge fragmented against a textured background or a
transparent sleeve, so candidates are gathered from two edge maps and from
Otsu threshold masks, then scored as card-like quadrilaterals. Scoring uses
edge support along the perimeter, closeness to the 2.5 x 3.5 trading-card
aspect ratio, plausible size, near-right-angle corners and distance from the
image border. The best candidate must clear a minimum score, otherwise no
card is reported rather than guessing.
"""
import math

import cv2
import numpy as np

# A standard trading card is 2.5 x 3.5 inches.
CARD_ASPECT_RATIO = 2.5 / 3.5
MIN_CANDIDATE_SCORE = 0.50


def order_points(pts):
    pts = np.asarray(pts, dtype="float32").reshape(4, 2)
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]      # top-left
    rect[2] = pts[np.argmax(s)]      # bottom-right
    d = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(d)]      # top-right
    rect[3] = pts[np.argmax(d)]      # bottom-left
    return rect


def _edge_support(quad, dilated_edges):
    """Fraction of the quad perimeter that lies on a detected edge."""
    points = []
    for i in range(4):
        start, end = quad[i], quad[(i + 1) % 4]
        count = max(int(np.linalg.norm(end - start)), 1)
        points.append(np.linspace(start, end, count))
    points = np.vstack(points).astype(int)
    points[:, 0] = np.clip(points[:, 0], 0, dilated_edges.shape[1] - 1)
    points[:, 1] = np.clip(points[:, 1], 0, dilated_edges.shape[0] - 1)
    return float(np.mean(dilated_edges[points[:, 1], points[:, 0]] > 0))


def _score_candidate(quad, image_shape, dilated_edges):
    """Score a quadrilateral as a trading card, or return None if implausible."""
    height, width = image_shape[:2]
    area_fraction = cv2.contourArea(quad) / (height * width)
    if not 0.08 <= area_fraction <= 0.75:
        return None

    sides = [np.linalg.norm(quad[i] - quad[(i + 1) % 4]) for i in range(4)]
    if min(sides) < 80:
        return None
    ratio = (sides[0] + sides[2]) / (sides[1] + sides[3])
    ratio = min(ratio, 1 / ratio)  # allow portrait or landscape photos
    if not 0.55 <= ratio <= 0.88:
        return None
    if not cv2.isContourConvex(quad.astype(np.int32)):
        return None

    angles = []
    for i in range(4):
        a = quad[i - 1] - quad[i]
        b = quad[(i + 1) % 4] - quad[i]
        cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    angle_error = float(np.mean(np.abs(np.array(angles) - 90)))
    if angle_error > 25:
        return None

    support = _edge_support(quad, dilated_edges)
    aspect_score = 1 - abs(ratio - CARD_ASPECT_RATIO) / 0.3
    # Prefer a card that occupies a substantial part of the frame without
    # swallowing the whole scene. Log scale keeps this a soft preference.
    area_score = max(0.0, 1 - abs(math.log(area_fraction / 0.25)) / math.log(4))
    border_distance = min(quad[:, 0].min(), quad[:, 1].min(),
                          width - quad[:, 0].max(), height - quad[:, 1].max())
    border_score = min(max(border_distance, 0) / 40, 1)

    return (0.40 * support
            + 0.20 * aspect_score
            + 0.20 * area_score
            + 0.10 * (1 - angle_error / 45)
            + 0.10 * border_score)


def _candidate_quads(mask, image_shape):
    """Yield 4-point approximations from the largest contours in a mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.03 * image_shape[0] * image_shape[1]
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
        if cv2.contourArea(contour) < min_area:
            continue
        # The convex hull rescues cards whose outline approximation keeps
        # extra points at sleeve or rounded corners.
        for source in (contour, cv2.convexHull(contour)):
            perimeter = cv2.arcLength(source, True)
            for epsilon in (0.01, 0.015, 0.02, 0.025, 0.03, 0.04):
                approx = cv2.approxPolyDP(source, epsilon * perimeter, True)
                if len(approx) == 4:
                    yield order_points(approx)


def detect_card_corners(image):
    """Return the 4 ordered corners of the best card-like quadrilateral, or None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    masks = []
    for low, high in ((50, 150), (30, 90)):
        edges = cv2.Canny(blurred, low, high)
        masks.append(cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1))

    # Threshold masks help when the card is much brighter or darker than the
    # background but its edge is too fragmented for Canny alone. Both
    # polarities are tried so dark cards on light backgrounds also work.
    smooth = cv2.GaussianBlur(gray, (7, 7), 0)
    for flags in (cv2.THRESH_OTSU, cv2.THRESH_OTSU + cv2.THRESH_BINARY_INV):
        _, mask = cv2.threshold(smooth, 0, 255, flags)
        masks.append(cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                      np.ones((11, 11), np.uint8)))

    support_edges = cv2.dilate(cv2.Canny(blurred, 30, 90),
                               np.ones((5, 5), np.uint8))

    best_score = MIN_CANDIDATE_SCORE
    best_quad = None
    seen = set()
    for mask in masks:
        for quad in _candidate_quads(mask, image.shape):
            key = tuple(np.round(quad / 8).astype(int).ravel())
            if key in seen:
                continue
            seen.add(key)
            score = _score_candidate(quad, image.shape, support_edges)
            if score is not None and score > best_score:
                best_score = score
                best_quad = quad
    return best_quad


def warp_card(image, corners, width=630, height=880):
    """Perspective-warp the card to a straightened top-down view (2.5 x 3.5 ratio)."""
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
                   dtype="float32")
    matrix = cv2.getPerspectiveTransform(corners, dst)
    return cv2.warpPerspective(image, matrix, (width, height))
