# CardVision: Trading Card Image Analysis with OpenCV

A prototype that analyses a photograph of a trading card using traditional
computer vision. It is an independent project exploring how image processing
can support — not replace — expert human grading.

## What it does

1. **Card detection** — grayscale, Gaussian blur, Canny edges, contour
   detection and polygon approximation locate the card in the photograph.
2. **Perspective correction** — a perspective transform produces a
   straightened, top-down card image (630 x 880).
3. **Centring analysis** — the inner artwork boundary is detected, border
   widths are measured, and horizontal/vertical centring ratios are
   calculated. If the inner boundary cannot be detected reliably, the card
   is flagged for manual review instead of reporting a measurement.
4. **Candidate anomaly highlighting** — a local-contrast residual highlights
   regions much darker than their neighbourhood for human inspection.
   These are *candidate* anomalies, not verified defects: lighting,
   reflections, printing patterns and compression can cause false positives.
5. **Report** — warped image, annotated image and a JSON report.

## Usage

```bash
pip install -r requirements.txt
python app.py samples/input/synthetic_card.jpg --out samples/output
```

Example report (synthetic sample card):

```json
{
  "card_detected": true,
  "centring": {
    "manual_review": false,
    "borders_px": {"left": 42, "right": 37, "top": 35, "bottom": 44},
    "horizontal_centring": [53.2, 46.8],
    "vertical_centring": [44.3, 55.7]
  },
  "candidate_anomalies": [[287, 686, 27, 27]]
}
```

## Limitations

- Real trading cards vary in design; centring is only reported when the
  inner boundary is reliably detected, otherwise manual review is flagged.
- Anomaly highlighting is not defect classification and not automated grading.
- Tested so far on a synthetic sample; real card photographs are the next step.

## Roadmap

- Test on real card photographs under varied lighting and angles.
- Streamlit interface for upload, visualisation and report download.
- Human-in-the-loop verification: reviewer confirms or rejects each finding.
- Visual similarity search with image embeddings.

## Tech

Python, OpenCV, NumPy. No machine learning in this version by design:
traditional image processing first, ML where it earns its place.
