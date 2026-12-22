"""Candidate anomaly highlighting.

These are candidate regions for human inspection, not verified defects:
lighting, reflections, printing patterns and compression can all produce
false positives.
"""
import cv2
import numpy as np


def highlight_anomalies(warped, min_area=300, max_area=4000):
    """Return (annotated_image, list of candidate anomaly bounding boxes)."""
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # Local-contrast residual: regions much darker than their neighbourhood.
    background = cv2.medianBlur(gray, 51)
    residual = cv2.subtract(background, gray)
    _, thresh = cv2.threshold(residual, 30, 255, cv2.THRESH_BINARY)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN,
                              np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    annotated = warped.copy()
    boxes = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(contour)
            boxes.append([int(x), int(y), int(w), int(h)])
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return annotated, boxes
