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
3. **Centring analysis** — the card's border colour is identified from the
   outer frame, and each side's border-colour profile locates where the
   border ends and the printed design begins. Border widths and
   horizontal/vertical centring ratios are reported with a confidence value.
   If any side does not show a clear border ring and drop, the card is
   flagged for manual review instead of reporting a measurement.
4. **Candidate anomaly highlighting** — a local-contrast residual highlights
   compact regions much darker than their neighbourhood for human inspection.
   Aspect-ratio and extent filters reject long thin print features (divider
   lines, text rows) and sparse stroke clusters, which are the main
   false-positive source. These are *candidate* anomalies, not verified
   defects: lighting, reflections, printing patterns and compression can
   still cause false positives.
5. **Report** — warped image, annotated image and a JSON report, with border
   widths in pixels and approximate millimetres (standard 63.5 x 88.9 mm card).
6. **Streamlit interface** — upload a card photograph, view the original and
   perspective-corrected images, centring measurements with a Matplotlib
   border chart, highlighted candidate anomalies, and download the JSON
   report and annotated image.
7. **React + TypeScript web app with a FastAPI backend** — the same pipeline
   behind an HTTP API (`POST /analyse`), with a drag-and-drop front end,
   centring table and chart, and human confirm/reject review of each
   candidate anomaly, keeping human judgement central.

## Usage

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Or run the React + FastAPI web app (two terminals):

```bash
uvicorn api.main:app --reload --port 8000
cd frontend && npm install && npm run dev
```

Then open http://localhost:5173. In production, set `VITE_API_BASE` to the
deployed API origin and `CARDVISION_CORS_ORIGINS` on the API to the front
end's origin.

Or use the command-line version:

```bash
python app.py samples/input/synthetic_card.jpg --out samples/output
```

Example report (synthetic sample card):

```json
{
  "card_detected": true,
  "centring": {
    "manual_review": false,
    "borders_px": {"left": 40, "right": 35, "top": 32, "bottom": 42},
    "borders_mm": {"left": 4.0, "right": 3.5, "top": 3.2, "bottom": 4.2},
    "horizontal_centring": [53.3, 46.7],
    "vertical_centring": [43.2, 56.8],
    "confidence": 1.0
  },
  "candidate_anomalies": [[287, 687, 27, 26]]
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
  real-world robustness. Centring now produces a measurement on 66/100 of
  those photos (15/20 development, 51/80 holdout) and flags the rest for
  manual review; those measurements have not been validated against
  ground-truth border widths, and sleeve edges included in the warp can bias
  them. Anomaly highlighting averaged 16.1 candidate regions per card on
  those 100 photos, mostly printed design; with the aspect-ratio, extent
  and stronger contrast filters it averages 6.8 (median 6), and planted
  dark spots injected into 50 of the warped photos were still found in
  47/50 cases at two spot sizes. Remaining candidates are still often
  printed symbols and artwork, so they remain prompts for human inspection,
  not defect findings.

## Roadmap

- Test on real card photographs under varied lighting and angles.
- Human-in-the-loop verification: reviewer confirms or rejects each finding.
- Visual similarity search with image embeddings.

## Tech

Python, OpenCV, NumPy, Streamlit, Matplotlib, FastAPI, React, TypeScript. No machine learning in this
version by design:
traditional image processing first, ML where it earns its place.
