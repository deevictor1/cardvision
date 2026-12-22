#!/usr/bin/env python3
"""CardVision CLI: analyse a trading-card photograph.

Usage:
    python app.py samples/input/card.jpg --out samples/output
Writes warped.jpg, annotated.jpg and report.json to the output directory.
"""
import argparse
import json
import pathlib
import sys

import cv2

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
from card_detection import detect_card_corners, warp_card
from centering import analyse_centring
from image_analysis import highlight_anomalies


def analyse(image_path, out_dir):
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")
    corners = detect_card_corners(image)
    if corners is None:
        return {"card_detected": False,
                "manual_review": True,
                "reason": "No card quadrilateral detected."}
    warped = warp_card(image, corners)
    centring = analyse_centring(warped)
    annotated, anomalies = highlight_anomalies(warped)
    if not centring["manual_review"]:
        x, y, w, h = centring["inner_boundary"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "warped.jpg"), warped)
    cv2.imwrite(str(out / "annotated.jpg"), annotated)
    report = {"card_detected": True, "centring": centring,
              "candidate_anomalies": anomalies,
              "note": "Candidate anomalies are for human inspection, "
                      "not verified defects."}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--out", default="samples/output")
    args = parser.parse_args()
    print(json.dumps(analyse(args.image, args.out), indent=2))
