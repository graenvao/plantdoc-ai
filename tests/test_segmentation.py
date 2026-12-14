"""Tests for learned-segmentation helpers (no checkpoint download needed)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import segmentation as S  # noqa: E402


def test_metrics_perfect_and_empty():
    m = np.zeros((10, 10), dtype=np.uint8)
    m[2:5, 2:5] = 255
    out = S.segmentation_metrics(m, m)
    assert out["dice"] == 1.0 and out["iou"] == 1.0
    assert out["precision"] == 1.0 and out["recall"] == 1.0
    empty = S.segmentation_metrics(np.zeros_like(m), np.zeros_like(m))
    assert empty["dice"] == 1.0


def test_metrics_known_overlap():
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred.flat[:40] = 255          # 40 predicted
    target = np.zeros((10, 10), dtype=np.uint8)
    target.flat[:20] = 255        # 20 true, all inside prediction
    out = S.segmentation_metrics(pred, target)
    assert out["tp"] == 20 and out["fp"] == 20 and out["fn"] == 0
    assert abs(out["dice"] - 2 * 20 / 60) < 1e-9
    assert abs(out["iou"] - 0.5) < 1e-9
    assert out["precision"] == 0.5 and out["recall"] == 1.0


def test_mask_from_probability_threshold_and_cleanup():
    prob = np.zeros((100, 100), dtype=np.float32)
    prob[10:40, 10:40] = 0.9      # real lesion blob, 900 px
    prob[80, 80] = 0.99           # single-pixel speck, must be removed
    prob[60:70, 60:70] = 0.4      # below threshold
    mask = S.mask_from_probability(prob, threshold=0.5, min_area=20)
    assert np.count_nonzero(mask) == 900
    assert mask[80, 80] == 0 and mask[65, 65] == 0


def test_clean_mask_keeps_large_components_only():
    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[5:15, 5:15] = 255        # 100 px
    mask[40:42, 40:42] = 255      # 4 px
    out = S.clean_mask(mask, min_area=20)
    assert np.count_nonzero(out) == 100


def test_unet_forward_shape():
    model = S.UNetResNet18(pretrained=False).eval()
    with torch.no_grad():
        y = model(torch.randn(1, 3, 64, 64))
    assert y.shape == (1, 1, 64, 64)


def test_load_checkpoint_missing_returns_none(tmp_path):
    assert S.load_checkpoint(tmp_path / "nope.pth") is None


def test_load_checkpoint_dict_settings(tmp_path):
    # v2 checkpoints carry inference settings; v1 plain state dicts
    # default to 128 / 0.5 / no TTA.
    model = S.UNetResNet18(pretrained=False)
    v2 = tmp_path / "v2.pth"
    torch.save({"state_dict": model.state_dict(), "image_size": 160,
                "threshold": 0.6, "tta": True}, v2)
    loaded = S.load_checkpoint(v2)
    assert loaded.image_size == 160
    assert loaded.threshold == 0.6
    assert loaded.tta is True
    v1 = tmp_path / "v1.pth"
    torch.save(model.state_dict(), v1)
    loaded = S.load_checkpoint(v1)
    assert loaded.image_size == 128
    assert loaded.threshold == 0.5
    assert loaded.tta is False


def test_severity_from_learned_mask_math():
    # Learned lesion mask covering 25% of the classical leaf area.
    from src import lesion as L

    leaf = np.full((100, 100), 255, dtype=np.uint8)
    lesion = np.zeros((100, 100), dtype=np.uint8)
    lesion[:25, :] = 255
    out = L.severity_score(leaf, lesion)
    assert out["severity_percent"] == 25.0
    assert out["severity_band"] == "Severe"
