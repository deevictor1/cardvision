# CardVision: Trading Card Image Analysis with OpenCV

A prototype that analyses a photograph of a trading card using traditional
computer vision. It is an independent project exploring how image processing
can support — not replace — expert human grading.

## What it does

1. **Card detection** — candidate quadrilaterals are gathered from two Canny
   edge maps and Otsu threshold masks, then scored on perimeter edge support,
   trading-card aspect ratio, size, corner angles and distance from the image
   border. The best candidate must clear a minimum score.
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
- On single-card phone photographs from the
  Edobranchi/pokemon-card-phone-photos dataset (used locally, not included in
  this repo), card detection improved from 11/20 to 20/20 visually correct
  warps on the development set, and from 36/80 to 80/80 on the next 80 photos,
  which were not used to design the detector. The dataset is still one owner,
  one phone and few backgrounds, so this is not evidence of general
  real-world robustness. Centring still returned manual review on the
  development set, and anomaly highlighting produced many false positives on
  printed design.

## Roadmap

- Test on real card photographs under varied lighting and angles.
- Streamlit interface for upload, visualisation and report download.
- Human-in-the-loop verification: reviewer confirms or rejects each finding.
- Visual similarity search with image embeddings.

## Tech

Python, OpenCV, NumPy. No machine learning in this version by design:
traditional image processing first, ML where it earns its place.
