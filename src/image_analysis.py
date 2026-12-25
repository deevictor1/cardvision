"""Candidate anomaly highlighting.

These are candidate regions for human inspection, not verified defects:
lighting, reflections, printing patterns and compression can all produce
false positives.

Printed design is the main false-positive source: text strokes, divider
lines and artwork outlines are dark against their neighbourhood, exactly
like a spot or scratch. Three filters separate compact spots from print:

- a stronger local-contrast threshold, so faint print texture and
  compression noise stay below it;
- a bounding-box aspect-ratio limit, which rejects long thin features
  such as divider lines and rows of text;
- a minimum extent (contour area divided by bounding-box area), which
  rejects sparse stroke clusters while keeping compact blobs.

On 100 real phone photographs these filters roughly halved candidate
regions per card (mean 16.1 to 6.8) while planted dark spots injected
into the same photographs were still found.
"""
import cv2
import numpy as np

RESIDUAL_THRESHOLD = 45
MAX_ASPECT_RATIO = 3.0
MIN_EXTENT = 0.5


def highlight_anomalies(warped, min_area=200, max_area=4000):
    """Return (annotated_image, list of candidate anomaly bounding boxes)."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # Local-contrast residual: regions much darker than their neighbourhood.
    background = cv2.medianBlur(gray, 51)
    residual = cv2.subtract(background, gray)
    _, thresh = cv2.threshold(residual, RESIDUAL_THRESHOLD, 255,
                              cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    annotated = warped.copy()
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not min_area <= area <= max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        # Reject long thin print features: divider lines, text rows.
        if not 1 / MAX_ASPECT_RATIO <= w / h <= MAX_ASPECT_RATIO:
            continue
        # Reject sparse stroke clusters; a compact spot fills its box.
        if area / (w * h) < MIN_EXTENT:
            continue
        boxes.append([int(x), int(y), int(w), int(h)])
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return annotated, boxes
