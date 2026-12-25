#!/usr/bin/env python3
"""CardVision Streamlit interface.

Run with:
    streamlit run streamlit_app.py

Upload a trading-card photograph to see the detected card, the perspective-
corrected image, centring measurements and candidate anomalies highlighted
for manual inspection. Candidate anomalies are not verified defects.
"""
import json
import pathlib
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
from card_detection import detect_card_corners, warp_card
from centering import analyse_centring
from image_analysis import highlight_anomalies


def analyse(image):
    """Run the CardVision pipeline on a BGR image. Returns a result dict."""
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
    return {
        "card_detected": True,
        "centring": centring,
        "candidate_anomalies": anomalies,
        "note": "Candidate anomalies are for human inspection, "
                "not verified defects.",
        "_warped": warped,
        "_annotated": annotated,
    }


def border_chart(borders_mm):
    """Matplotlib bar chart of the four border widths in millimetres."""
    fig, ax = plt.subplots(figsize=(4, 2.6))
    sides = ["Left", "Right", "Top", "Bottom"]
    values = [borders_mm[side.lower()] for side in sides]
    ax.bar(sides, values, color="#2e7d32")
    ax.set_ylabel("Border width (mm)")
    ax.set_title("Measured borders")
    for side, value in zip(sides, values):
        ax.text(side, value, f"{value:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    return fig


def main():
    st.set_page_config(page_title="CardVision", layout="centered")
    st.title("CardVision: Trading Card Image Analysis")
    st.write(
        "Upload a photograph of a trading card. CardVision detects the card, "
        "corrects perspective, estimates centring and highlights candidate "
        "anomalies for manual inspection. It supports, and does not replace, "
        "expert human grading."
    )

    uploaded = st.file_uploader("Card photograph", type=["jpg", "jpeg", "png"])
    if uploaded is None:
        st.info("Upload a card photograph to begin. A plain, contrasting "
                "background with all four corners visible works best.")
        return

    image = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8),
                         cv2.IMREAD_COLOR)
    if image is None:
        st.error("That file could not be read as an image.")
        return

    result = analyse(image)
    left_col, right_col = st.columns(2)
    with left_col:
        st.subheader("Original photograph")
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), width=320)

    if not result["card_detected"]:
        st.warning("No card was detected in this photograph, so it is "
                   "flagged for manual review. Try a plainer background, "
                   "even lighting and all four corners in frame.")
        return

    warped = result.pop("_warped")
    annotated = result.pop("_annotated")
    with right_col:
        st.subheader("Perspective-corrected card")
        st.image(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB), width=320)

    st.subheader("Centring analysis")
    centring = result["centring"]
    if centring["manual_review"]:
        st.warning("The inner boundary could not be identified reliably, "
                   "so no centring measurement is reported for this card. "
                   "Flagged for manual review.")
    else:
        borders = centring["borders_mm"]
        table = {
            "Measurement": ["Left border", "Right border", "Top border",
                            "Bottom border", "Horizontal centring",
                            "Vertical centring", "Confidence"],
            "Result": [f"{borders['left']:.1f} mm",
                       f"{borders['right']:.1f} mm",
                       f"{borders['top']:.1f} mm",
                       f"{borders['bottom']:.1f} mm",
                       f"{centring['horizontal_centring'][0]} / "
                       f"{centring['horizontal_centring'][1]}",
                       f"{centring['vertical_centring'][0]} / "
                       f"{centring['vertical_centring'][1]}",
                       f"{centring['confidence']:.2f}"],
        }
        table_col, chart_col = st.columns(2)
        with table_col:
            st.table(table)
        with chart_col:
            st.pyplot(border_chart(borders), use_container_width=False)

    st.subheader("Candidate anomalies")
    st.write(
        f"{len(result['candidate_anomalies'])} candidate region(s) highlighted "
        "in red for manual inspection. These are not verified defects: "
        "printed text, artwork, lighting and reflections can all produce "
        "false positives. The green rectangle, when shown, is the measured "
        "inner boundary."
    )
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), width=360)

    st.subheader("Report")
    st.download_button(
        "Download analysis report (JSON)",
        data=json.dumps(result, indent=2),
        file_name="cardvision-report.json",
        mime="application/json",
    )
    ok, png = cv2.imencode(".png", annotated)
    if ok:
        st.download_button(
            "Download annotated image (PNG)",
            data=png.tobytes(),
            file_name="cardvision-annotated.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
