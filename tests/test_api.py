import cv2
import numpy as np
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_analyse_synthetic_sample():
    with open("samples/input/synthetic_card.jpg", "rb") as fh:
        response = client.post(
            "/analyse", files={"file": ("synthetic_card.jpg", fh, "image/jpeg")}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["card_detected"] is True
    assert body["centring"]["manual_review"] is False
    assert len(body["candidate_anomalies"]) == 1
    assert body["warped_image"].startswith("data:image/png;base64,")
    assert body["annotated_image"].startswith("data:image/png;base64,")


def test_analyse_blank_image_flags_manual_review():
    blank = np.full((600, 800, 3), 128, dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", blank)
    assert ok
    response = client.post(
        "/analyse", files={"file": ("blank.jpg", buffer.tobytes(), "image/jpeg")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["card_detected"] is False
    assert body["centring"]["manual_review"] is True


def test_analyse_rejects_non_image():
    response = client.post(
        "/analyse", files={"file": ("notes.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 400
