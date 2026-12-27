import hashlib
import io
import json
import zipfile

import cv2
import numpy as np
import pytest
from PIL import Image

from src import model_store, workbench as W


def image_bytes(image, fmt="PNG"):
    b = io.BytesIO()
    image.save(b, format=fmt)
    return b.getvalue()


def test_decode_checks_size_and_format_before_cv():
    for raw in (b"", b"not an image", image_bytes(Image.new("RGB", (8, 24))),
                image_bytes(Image.new("RGB", (24, 24)), "GIF")):
        with pytest.raises(ValueError):
            W.decode_image(raw)


def test_decode_limits_large_image_and_composites_alpha():
    raw = image_bytes(Image.new("RGBA", (1800, 1400), (255, 0, 0, 0)))
    result = W.decode_image(raw)
    assert result.original_size == (1800, 1400)
    assert result.image.size == (1200, 933)
    assert result.image.mode == "RGB"
    assert result.image.getpixel((5, 5)) == (255, 255, 255)
    assert result.sha256 == hashlib.sha256(raw).hexdigest()


def test_decode_preserves_small_native_size_and_strips_metadata():
    raw = image_bytes(Image.new("RGB", (256, 256)))
    result = W.decode_image(raw)
    assert result.original_size == result.image.size == (256, 256)
    assert result.image.info == {}


def test_review_does_not_claim_confidence_or_valid_leaf():
    assert W.classify_review(None, "Other / unsure")["status"] == "Unavailable"
    top = [{"confidence": 47.0}, {"confidence": 42.0}]
    qr = W.classify_review(top, "Field photo / complex background")
    assert qr["status"] == "Review carefully"
    assert qr["margin"] == 5.0 and len(qr["flags"]) == 3
    confident = W.classify_review([{"confidence": 99.0}, {"confidence": 0.5}],
                                  "Single leaf / plain background")
    assert confident["status"] == "Candidate class — verify"
    assert confident["flags"] == []


def test_leaf_intersection_metrics_keep_raw_outside_pixels():
    leaf = np.zeros((100, 100), dtype=np.uint8)
    leaf[:50, :] = 255
    raw = np.zeros_like(leaf)
    raw[30:70, 10:40] = 255
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    result = W.result_from_masks(bgr, leaf, raw)
    assert result["leaf_pixels"] == 5000
    assert result["lesion_pixels"] == 600
    assert result["severity_percent"] == 12.0
    assert np.count_nonzero(result["clipped_lesion_mask"]) == 600
    quality = W.mask_review(leaf, raw, "Single leaf / plain background")
    assert quality["raw_lesion_pixels"] == 1200
    assert quality["lesion_pixels_outside_leaf"] == 600
    assert quality["raw_lesion_percent_of_frame"] == 12.0
    assert any("outside" in f for f in quality["flags"])
    absent = W.result_from_masks(bgr, np.zeros_like(leaf), raw)
    assert absent["severity_percent"] is None


def test_threshold_changes_measurement_without_model_inference():
    leaf = np.full((100, 100), 255, dtype=np.uint8)
    score = np.zeros_like(leaf, dtype=np.float32)
    score[5:35, 5:35] = 0.6
    score[50:75, 50:75] = 0.8
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    low = W.learned_at_threshold(bgr, leaf, score, 0.55)
    high = W.learned_at_threshold(bgr, leaf, score, 0.70)
    assert low["lesion_pixels"] == 1525
    assert high["lesion_pixels"] == 625


def test_region_inventory_and_report_zip_exact_mask_and_scores():
    raw = np.zeros((80, 100), dtype=np.uint8)
    raw[10:20, 10:20] = 255
    raw[30:50, 40:60] = 255
    leaf = np.full_like(raw, 255)
    source = Image.new("RGB", (100, 80), "green")
    result = W.result_from_masks(W.to_bgr(source), leaf, raw)
    rows, labels = W.component_inventory(result["clipped_lesion_mask"])
    assert [r["area_px"] for r in rows] == [400, 100]
    assert np.count_nonzero(labels == 1) == 400
    assert np.count_nonzero(labels == 2) == 100
    assert W.numbered_regions(result, rows).size == source.size
    probs = raw.astype(np.float32) / 255
    packet = W.report_bundle({"schema": W.REPORT_SCHEMA, "value": None}, source, result, rows, probs)
    with zipfile.ZipFile(io.BytesIO(packet)) as z:
        assert z.testzip() is None
        assert json.loads(z.read("inspection.json"))["value"] is None
        image = Image.open(io.BytesIO(z.read("lesion_mask_inside_leaf.png")))
        assert np.array_equal(np.asarray(image), raw)
        loaded = np.load(io.BytesIO(z.read("lesion_scores.npy")), allow_pickle=False)
        assert np.array_equal(loaded, probs)
        assert len(z.read("regions.csv").splitlines()) == 3
        assert set(z.namelist()) == {
            "inspection.json", "regions.csv", "input_analysis.png", "overlay.png",
            "leaf_mask.png", "lesion_mask_raw.png", "lesion_mask_inside_leaf.png",
            "lesion_scores.npy", "README.txt",
        }


def test_pinned_download_is_atomic_and_rejects_wrong_hash(monkeypatch, tmp_path):
    dest = tmp_path / "model.pth"
    dest.write_bytes(b"old")
    monkeypatch.setattr(model_store.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"new"))
    assert not model_store.fetch_verified("https://example.invalid/model", dest, "invalid")
    assert dest.read_bytes() == b"old"
    assert len(list(tmp_path.iterdir())) == 1
    expected = hashlib.sha256(b"new").hexdigest()
    assert model_store.fetch_verified("https://example.invalid/model", dest, expected)
    assert dest.read_bytes() == b"new"
    monkeypatch.setattr(model_store.urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("local cache should be reused"))
    assert model_store.fetch_verified("https://example.invalid/model", dest, expected)


def test_segmentation_cleanup_equivalent_to_reference_loop():
    from src import segmentation
    rng = np.random.default_rng(25)
    mask = (rng.random((128, 128)) > 0.4).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    expected = np.zeros_like(mask)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 20:
            expected[labels == i] = 255
    assert np.array_equal(segmentation.clean_mask(mask, min_area=20), expected)
