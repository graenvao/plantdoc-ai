import numpy as np
import pytest

from src import lesion, segmentation


def test_corner_touching_leaf_is_not_filled_to_background():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5, :5] = 255
    assert np.count_nonzero(lesion._fill_holes(mask)) == 25


def test_severity_mask_values_are_boolean():
    leaf = np.full((10, 10), 2, dtype=np.uint8)
    lesion_mask = np.zeros((10, 10), dtype=np.uint8)
    lesion_mask[:5, :5] = 2
    assert lesion.severity_score(leaf, lesion_mask)["severity_percent"] == 25.0


def test_segmentation_metrics_reject_shape_mismatch_and_undefined_precision():
    with pytest.raises(ValueError):
        segmentation.segmentation_metrics(np.zeros((2, 2)), np.zeros((2, 3)))
    metrics = segmentation.segmentation_metrics(
        np.zeros((2, 2), dtype=np.uint8), np.ones((2, 2), dtype=np.uint8)
    )
    assert metrics["precision"] is None
    assert metrics["recall"] == 0.0


def test_probability_map_must_be_finite():
    with pytest.raises(ValueError):
        segmentation.mask_from_probability(np.array([[np.nan]]))
