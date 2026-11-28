"""Quality evaluation for plate detections.

A detected rectangle is not automatically a valid plate sighting. Each
detection gets a score built from measurable factors, a quality level, and a
workflow status. A pattern mismatch alone never discards a detection: vanity,
temporary and out-of-catalog plates fall to "needs review", not the trash.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_TEXT_LEN = 4
MIN_BBOX_WIDTH = 30
MIN_OCR_CONF = 0.2

# Normalization anchors: a factor reaches 1.0 at these values.
FULL_SCORE_WIDTH_PX = 120
FULL_SCORE_SHARPNESS = 250.0
FULL_SCORE_REPEATS = 4

WEIGHTS = {
    "ocr_confidence": 0.40,
    "size": 0.15,
    "sharpness": 0.15,
    "pattern": 0.20,
    "repeats": 0.10,
}

GOOD_THRESHOLD = 0.70
CANDIDATE_THRESHOLD = 0.50
LOW_THRESHOLD = 0.30


@dataclass
class QualityResult:
    score: float
    level: str  # PlateDetection.QualityLevel value
    status: str  # PlateDetection.Status value
    factors: dict
    rejection_reason: str = ""


def sharpness_of(crop: np.ndarray | None) -> float:
    """Variance of the Laplacian; higher means sharper."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def evaluate(
    *,
    norm_text: str,
    ocr_confidence: float,
    detect_confidence: float,
    bbox_width: int,
    sharpness: float,
    jurisdiction_confidence: float | None,
    repeats: int,
) -> QualityResult:
    """Score one detection.

    repeats: number of frames in the same video set where the same
    normalized text was read (agreement across adjacent frames).
    jurisdiction_confidence: confidence of the best series match, or None
    when the text matches no known series.
    """
    factors = {
        "ocr_confidence": round(min(1.0, max(0.0, ocr_confidence)), 3),
        "detect_confidence": round(min(1.0, max(0.0, detect_confidence)), 3),
        "bbox_width_px": bbox_width,
        "size": round(min(1.0, bbox_width / FULL_SCORE_WIDTH_PX), 3),
        "sharpness_raw": round(sharpness, 1),
        "sharpness": round(min(1.0, sharpness / FULL_SCORE_SHARPNESS), 3),
        "pattern_match": jurisdiction_confidence is not None,
        "pattern": round(float(jurisdiction_confidence or 0.0), 3),
        "repeat_count": repeats,
        "repeats": round(min(1.0, max(0, repeats - 1) / FULL_SCORE_REPEATS), 3),
    }

    # Hard gates: junk that cannot identify anything.
    if len(norm_text) < MIN_TEXT_LEN:
        return QualityResult(
            0.0, "rejected", "rejected", factors,
            f"Text '{norm_text}' shorter than {MIN_TEXT_LEN} characters.",
        )
    if bbox_width < MIN_BBOX_WIDTH:
        return QualityResult(
            0.0, "rejected", "rejected", factors,
            f"Plate region {bbox_width}px wide, below {MIN_BBOX_WIDTH}px minimum.",
        )
    if ocr_confidence < MIN_OCR_CONF:
        return QualityResult(
            0.0, "rejected", "rejected", factors,
            f"OCR confidence {ocr_confidence:.2f} below {MIN_OCR_CONF}.",
        )

    score = round(
        WEIGHTS["ocr_confidence"] * factors["ocr_confidence"]
        + WEIGHTS["size"] * factors["size"]
        + WEIGHTS["sharpness"] * factors["sharpness"]
        + WEIGHTS["pattern"] * factors["pattern"]
        + WEIGHTS["repeats"] * factors["repeats"],
        3,
    )

    if score >= GOOD_THRESHOLD:
        return QualityResult(score, "good", "accepted", factors)
    if score >= CANDIDATE_THRESHOLD:
        return QualityResult(score, "candidate", "accepted", factors)
    if score >= LOW_THRESHOLD:
        return QualityResult(score, "low", "needs_review", factors)
    return QualityResult(
        score, "rejected", "rejected", factors,
        f"Quality score {score:.2f} below {LOW_THRESHOLD}.",
    )
