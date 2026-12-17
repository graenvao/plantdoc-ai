"""Tests for the classical lesion / severity pipeline.

All images are synthetic (drawn with OpenCV) — no downloads, no model.
"""

import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import lesion as L  # noqa: E402


def make_leaf_with_lesion(size=200, leaf_radius=80, lesion_radius=20):
    """Green disc (leaf) on grey background, dark-brown disc (lesion) inside."""
    img = np.full((size, size, 3), 128, dtype=np.uint8)  # grey background (BGR)
    c = (size // 2, size // 2)
    cv2_circle = __import__("cv2").circle
    cv2_circle(img, c, leaf_radius, (0, 180, 0), -1)       # green leaf (BGR)
    cv2_circle(img, c, lesion_radius, (30, 80, 140), -1)   # dark-brown lesion (BGR)
    return img


def test_severity_score_math():
    leaf = np.zeros((10, 10), dtype=np.uint8)
    leaf[0:5, :] = 255  # 50 leaf pixels
    lesion = np.zeros((10, 10), dtype=np.uint8)
    lesion[0:1, :] = 255  # 10 lesion pixels
    out = L.severity_score(leaf, lesion)
    assert out["leaf_pixels"] == 50
    assert out["lesion_pixels"] == 10
    assert out["severity_percent"] == 20.0
    assert out["severity_band"] == "Severe"


def test_severity_score_empty_leaf():
    leaf = np.zeros((10, 10), dtype=np.uint8)
    lesion = np.zeros((10, 10), dtype=np.uint8)
    out = L.severity_score(leaf, lesion)
    assert out["severity_percent"] is None
    assert out["severity_band"].startswith("Unavailable")


def test_severity_bands():
    def band(pct):
        leaf = np.zeros((100, 100), dtype=np.uint8)
        leaf[:, :] = 255
        lesion = np.zeros((100, 100), dtype=np.uint8)
        n = int(pct / 100 * 10_000)
        lesion.flat[:n] = 255
        return L.severity_score(leaf, lesion)["severity_band"]

    assert band(0.0) == "Negligible"
    assert band(3.0) == "Mild"
    assert band(10.0) == "Moderate"
    assert band(20.0) == "Severe"
    assert band(50.0) == "Very severe"


def test_leaf_mask_finds_synthetic_leaf():
    img = make_leaf_with_lesion()
    mask = L.leaf_mask(img)
    coverage = mask.mean() / 255
    # Leaf disc radius 80 in a 200x200 image -> ~50% coverage
    assert 0.35 < coverage < 0.65
    # Centre must be leaf
    assert mask[100, 100] == 255
    # Corners must be background
    assert mask[0, 0] == 0


def test_lesion_mask_finds_brown_spot():
    img = make_leaf_with_lesion()
    leaf = L.leaf_mask(img)
    lesion = L.lesion_mask(img, leaf)
    # Brown centre must be lesion, green ring must not
    assert lesion[100, 100] == 255
    assert lesion[100, 100 + 60] == 0
    # Lesion area should be much smaller than leaf area
    assert 0 < np.count_nonzero(lesion) < np.count_nonzero(leaf) * 0.5


def test_analyse_end_to_end():
    img = make_leaf_with_lesion()
    result = L.analyse(img)
    assert result["leaf_pixels"] > 0
    assert result["lesion_pixels"] > 0
    # Brown disc r=20 vs leaf disc r=80 -> ~6% severity
    assert 3.0 < result["severity_percent"] < 12.0
    assert result["overlay_bgr"].shape == img.shape
    assert result["leaf_mask"].shape == img.shape[:2]
    assert result["lesion_mask"].shape == img.shape[:2]


def test_healthy_leaf_low_severity():
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    import cv2

    cv2.circle(img, (100, 100), 80, (0, 180, 0), -1)  # pure green leaf
    result = L.analyse(img)
    assert result["severity_percent"] < 1.0
    assert result["severity_band"] == "Negligible"
