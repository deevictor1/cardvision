"""CardVision HTTP API.

Wraps the existing OpenCV pipeline (src/) behind a FastAPI service so the
React front end, or any other client, can analyse a card photograph.

Candidate anomalies remain candidates for human inspection, not verified
defects, and centring is only reported when the inner boundary is reliable.
"""
import base64
import importlib.util
import os
from pathlib import Path

# Load the pipeline modules directly from ../src by file path. This avoids
# sys.path differences between pytest, uvicorn and its reload subprocess,
# and any unrelated installed package that might shadow the project layout.
_SRC = Path(__file__).resolve().parent.parent / "src"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SRC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_card_detection = _load("card_detection")
_centering = _load("centering")
_image_analysis = _load("image_analysis")
detect_card_corners = _card_detection.detect_card_corners
warp_card = _card_detection.warp_card
analyse_centring = _centering.analyse_centring
highlight_anomalies = _image_analysis.highlight_anomalies

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
NOTE = "Candidate anomalies are for human inspection, not verified defects."

app = FastAPI(title="CardVision API", version="1.0.0")

_origins = os.environ.get(
    "CARDVISION_CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _png_data_url(image) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode image.")
    return "data:image/png;base64," + base64.b64encode(buffer).decode("ascii")


@app.get("/health")
def health():
    return {"status": "ok", "service": "cardvision-api"}


@app.post("/analyse")
async def analyse(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 10 MB.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="That file could not be read as an image.")

    corners = detect_card_corners(image)
    if corners is None:
        return {
            "card_detected": False,
            "centring": {
                "manual_review": True,
                "reason": "Card boundary not reliably detected. Photograph the whole card against a contrasting background.",
            },
            "candidate_anomalies": [],
            "note": NOTE,
            "warped_image": None,
            "annotated_image": None,
        }

    warped = warp_card(image, corners)
    centring = analyse_centring(warped)
    annotated, boxes = highlight_anomalies(warped)
    for index, (x, y, w, h) in enumerate(boxes, start=1):
        label = str(index)
        (text_w, text_h), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
        )
        label_x = min(max(x, 0), annotated.shape[1] - text_w - 8)
        label_y = y - 6 if y >= text_h + 10 else y + h + text_h + 8
        cv2.rectangle(
            annotated,
            (label_x, label_y - text_h - 6),
            (label_x + text_w + 8, label_y + 4),
            (0, 0, 200),
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (label_x + 4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    if not centring["manual_review"]:
        x, y, w, h = centring["inner_boundary"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), 2)

    return {
        "card_detected": True,
        "centring": centring,
        "candidate_anomalies": boxes,
        "note": NOTE,
        "warped_image": _png_data_url(warped),
        "annotated_image": _png_data_url(annotated),
    }
