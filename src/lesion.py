"""Classical lesion segmentation and severity scoring.

No deep learning here: PlantVillage photos have a plain background, so a
leaf mask can be found with thresholding/GrabCut, and lesions (spots,
blight, scorch, mildew) usually differ from healthy leaf tissue in colour
(HSV / CIELAB). Severity is defined as:

    severity (%) = 100 * lesion_pixels / leaf_pixels

This is a transparent, explainable baseline. It works best on the
lab-condition PlantVillage photos; field photos with soil, other leaves, or
harsh shadows in the background will degrade the leaf mask.
"""

from __future__ import annotations

import cv2
import numpy as np


def leaf_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Binary mask of the leaf (255 = leaf) for a PlantVillage-style photo.

    Strategy: "greenness" — a pixel belongs to the leaf when green clearly
    dominates red and blue and saturation is non-trivial. This is far more
    robust than an Otsu cut on saturation, which keeps only the most
    saturated core of dark leaves (on real samples it kept as little as 6%
    of the image). Holes inside the leaf (lesions are not green) are filled
    so diseased tissue still counts as leaf area. Falls back to an Otsu
    saturation mask if almost nothing is green-dominant.
    """
    b = image_bgr[:, :, 0].astype(int)
    g = image_bgr[:, :, 1].astype(int)
    r = image_bgr[:, :, 2].astype(int)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1].astype(int)
    green = (g > r + 8) & (g > b + 5) & (s > 40)
    mask = np.where(green, 255, 0).astype(np.uint8)
    if mask.mean() / 255.0 < 0.05:
        _, mask = cv2.threshold(
            hsv[:, :, 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
    mask = _clean(mask)
    return _fill_holes(mask)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background regions (lesions) inside the leaf mask."""
    padded = np.pad(mask, 1, constant_values=0)
    flood = padded.copy()
    ffmask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, ffmask, (0, 0), 128)
    filled = padded.copy()
    filled[flood == 0] = 255
    return filled[1:-1, 1:-1]


def _clean(mask: np.ndarray) -> np.ndarray:
    """Morphological opening/closing + keep the largest connected component."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if num <= 1:
        return mask
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def lesion_mask(image_bgr: np.ndarray, leaf: np.ndarray) -> np.ndarray:
    """Binary mask of diseased tissue inside the leaf mask.

    Conservative rule, tuned on real PlantVillage samples (it correctly
    ranks healthy ~0% < apple scab ~0.2% < early blight ~1%, but it
    UNDER-detects — real lesions are larger than this reports):

    * dark + desaturated pixels (necrotic tissue), or
    * saturated yellow-brown hues (chlorotic / brown lesion rims).

    Deliberately NOT used: plain low-saturation (pale healthy leaves and
    shadows trigger it — a healthy tomato leaf scored 23% severity with
    that rule) and plain darkness (leaf shadows trigger it). A learned
    segmentation model is the proper fix; see the README roadmap.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    med_v = float(np.median(v[leaf > 0])) if np.any(leaf > 0) else 128.0

    dark_necrotic = (s < 50) & (v < 0.7 * med_v)
    yellow_brown = (h >= 10) & (h <= 30) & (s > 100)
    lesion = (dark_necrotic | yellow_brown) & (leaf > 0)

    mask = np.where(lesion, 255, 0).astype(np.uint8)
    # Small 3x3 opening: removes single-pixel noise but keeps the tiny
    # (few-pixel) spots typical of early disease at 256x256.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def severity_score(leaf: np.ndarray, lesion: np.ndarray) -> dict:
    """Severity metrics from leaf and lesion masks."""
    if leaf.shape != lesion.shape:
        raise ValueError("Leaf and lesion masks must have the same shape")
    leaf_bool = leaf > 0
    lesion_bool = lesion > 0
    leaf_px = int(np.count_nonzero(leaf_bool))
    lesion_px = int(np.count_nonzero(lesion_bool & leaf_bool))
    if leaf_px == 0:
        return {
            "leaf_pixels": 0,
            "lesion_pixels": lesion_px,
            "severity_percent": None,
            "severity_band": "Unavailable — no leaf detected",
        }
    severity = 100.0 * lesion_px / leaf_px
    return {
        "leaf_pixels": leaf_px,
        "lesion_pixels": lesion_px,
        "severity_percent": round(severity, 2),
        "severity_band": _band(severity),
    }


def _band(severity: float) -> str:
    if severity < 1:
        return "Negligible"
    if severity < 5:
        return "Mild"
    if severity < 15:
        return "Moderate"
    if severity < 30:
        return "Severe"
    return "Very severe"


def overlay(image_bgr: np.ndarray, leaf: np.ndarray, lesion: np.ndarray,
            draw_outline: bool = True) -> np.ndarray:
    """BGR image with the lesion painted translucent red over the leaf."""
    out = image_bgr.copy()
    red = np.zeros_like(out)
    red[:] = (0, 0, 255)  # BGR red
    mask = (lesion > 0) & (leaf > 0)
    blended = cv2.addWeighted(out, 0.55, red, 0.45, 0)
    out[mask] = blended[mask]
    if draw_outline:
        # Green outline around the detected leaf
        contours, _ = cv2.findContours(
            leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (0, 255, 0), 2)
    return out


def analyse(image_bgr: np.ndarray) -> dict:
    """Full pipeline: leaf mask, lesion mask, severity, overlay image."""
    leaf = leaf_mask(image_bgr)
    lesion = lesion_mask(image_bgr, leaf)
    metrics = severity_score(leaf, lesion)
    return {
        **metrics,
        "leaf_mask": leaf,
        "lesion_mask": lesion,
        "overlay_bgr": overlay(image_bgr, leaf, lesion),
    }
