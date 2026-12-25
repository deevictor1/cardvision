"""Border measurement and centring ratios on a warped card image.

The inner boundary is found from the card's border colour rather than from a
single closed contour: on real cards the inner frame rarely forms one clean
high-contrast outline, which is why contour-only detection returned manual
review for every real photograph in testing.

Method: candidate border colours are taken from the outer frame of the warped
card and scored by how strongly they form a ring near all four edges. For the
winning colour, each side's profile (fraction of border-coloured pixels at
each inset from the edge) should be high across the border and then drop at
the inner boundary. A measurement is only reported when all four sides show
that pattern clearly; otherwise the card is flagged for manual review.
"""
import cv2
import numpy as np

# Lab distance weights: chroma (a, b) matters more than lightness (L), which
# varies with lighting and sleeve glare across the border.
_LAB_WEIGHTS = np.array([0.5, 1.5, 1.5])
_COLOUR_DISTANCE = 24
_MIN_BORDER_FRACTION = 0.45
# Left, right, top, bottom. The top side needs a stricter drop because card
# headers often use colours close to the border colour, which otherwise puts
# the top boundary below the header instead of at the printed frame.
_BOUNDARY_DROPS = (0.5, 0.5, 0.65, 0.5)
_MIN_BORDER_PX = 15
_MAX_BORDER_PX = 75


def centring_ratios(left, right, top, bottom):
    """Return (horizontal, vertical) centring as (a, b) pairs summing to 100."""
    h = left / (left + right) * 100 if (left + right) else 50.0
    v = top / (top + bottom) * 100 if (top + bottom) else 50.0
    return (round(h, 1), round(100 - h, 1)), (round(v, 1), round(100 - v, 1))


def _side_strips(lab):
    """Border strips for each side, oriented so axis 1 is inset from the edge."""
    return [
        lab[60:-60, :130],                    # left
        lab[60:-60, -130:][:, ::-1],          # right
        lab[:130, 60:-60].transpose(1, 0, 2),   # top
        lab[-130:, 60:-60][::-1].transpose(1, 0, 2),  # bottom
    ]


def _profiles(lab, colour):
    profiles = []
    for strip in _side_strips(lab):
        distance = np.linalg.norm((strip - colour) * _LAB_WEIGHTS, axis=2)
        profiles.append((distance < _COLOUR_DISTANCE).astype(float).mean(axis=0))
    return profiles


def _candidate_colours(lab):
    """Most common colours in the outer frame band of the warped card."""
    band = np.vstack([
        lab[8:56, 56:-56].reshape(-1, 3),
        lab[-56:-8, 56:-56].reshape(-1, 3),
        lab[56:-56, 8:56].reshape(-1, 3),
        lab[56:-56, -56:-8].reshape(-1, 3),
    ])
    bins = np.floor(band / 16).astype(int)
    unique, counts = np.unique(bins, axis=0, return_counts=True)
    colours = []
    for bin_ in unique[np.argsort(counts)[-14:]]:
        colours.append(np.median(band[np.all(bins == bin_, axis=1)], axis=0))
    return colours


def _border_colour_profiles(lab):
    """Profiles for the colour that best forms a ring near all four edges."""
    best = None
    for colour in _candidate_colours(lab):
        profiles = _profiles(lab, colour)
        # A border colour should already dominate 15-35 px in from each edge;
        # inner design colours only appear further in.
        early = [profile[15:36].mean() for profile in profiles]
        score = min(early) + 0.25 * float(np.mean(early))
        if best is None or score > best[0]:
            best = (score, profiles)
    return best[1]


def _boundary_from_profile(profile, drop):
    """Inset where the border-colour fraction drops, plus the peak fraction."""
    smooth = np.convolve(profile, np.ones(5) / 5, mode="same")
    peak = int(np.argmax(smooth[8:70])) + 8
    peak_fraction = float(smooth[peak])
    if peak_fraction < _MIN_BORDER_FRACTION:
        return None, peak_fraction
    for inset in range(peak, 110):
        if np.mean(smooth[inset:inset + 6]) < drop:
            return inset, peak_fraction
    return None, peak_fraction


def find_inner_boundary(warped):
    """Find the inner boundary rectangle inside the warped card, or None.

    Returns (x, y, width, height, confidence). Real cards vary in design, so
    this only reports a boundary when the border colour forms a clear ring
    with a clear drop on all four sides; otherwise the caller should flag
    the card for manual review.
    """
    h, w = warped.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0),
                       cv2.COLOR_BGR2Lab).astype(float)
    borders = []
    peaks = []
    for profile, drop in zip(_border_colour_profiles(lab), _BOUNDARY_DROPS):
        inset, peak_fraction = _boundary_from_profile(profile, drop)
        if inset is None or not _MIN_BORDER_PX <= inset <= _MAX_BORDER_PX:
            return None
        borders.append(inset)
        peaks.append(peak_fraction)
    left, right, top, bottom = borders
    confidence = round(float(min(peaks)), 2)
    return left, top, w - left - right, h - top - bottom, confidence


def analyse_centring(warped):
    """Measure borders and centring. Returns a dict; 'manual_review' if unsure."""
    h, w = warped.shape[:2]
    inner = find_inner_boundary(warped)
    if inner is None:
        return {"manual_review": True,
                "reason": "Inner artwork boundary not reliably detected."}
    x, y, bw, bh, confidence = inner
    left, top = x, y
    right, bottom = w - (x + bw), h - (y + bh)
    horizontal, vertical = centring_ratios(left, right, top, bottom)
    # A standard trading card is 63.5 x 88.9 mm (2.5 x 3.5 inches), so the
    # warped image scale converts border pixels to approximate millimetres.
    mm_per_px_x = 63.5 / w
    mm_per_px_y = 88.9 / h
    return {
        "manual_review": False,
        "borders_px": {"left": int(left), "right": int(right),
                       "top": int(top), "bottom": int(bottom)},
        "borders_mm": {"left": round(left * mm_per_px_x, 1),
                       "right": round(right * mm_per_px_x, 1),
                       "top": round(top * mm_per_px_y, 1),
                       "bottom": round(bottom * mm_per_px_y, 1)},
        "horizontal_centring": horizontal,
        "vertical_centring": vertical,
        "inner_boundary": [int(x), int(y), int(bw), int(bh)],
        "confidence": confidence,
    }
