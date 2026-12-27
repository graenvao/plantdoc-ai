"""Streamlit entrypoint smoke tests: no network, no trained-model assumption."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def get_by_label(widgets, label):
    return next(w for w in widgets if w.label == label)


def test_studio_sample_baseline_and_change_resets_result():
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    assert not at.metric or not any(m.label == "Leaf-relative coverage" for m in at.metric)
    get_by_label(at.radio, "Analysis mode").set_value("HSV baseline only (offline)").run()
    get_by_label(at.button, "Analyze specimen").click().run()
    assert not at.exception
    assert get_by_label(at.metric, "Leaf-relative coverage").value.endswith("%")
    assert "hsv-baseline" == at.session_state["plantdoc_result"]["method"]
    assert at.session_state["plantdoc_result"]["top"] is None
    get_by_label(at.selectbox, "Displayed layer").set_value("Numbered regions").run()
    assert not at.exception
    get_by_label(at.selectbox, "Reference sample").set_value("Tomato · healthy").run()
    assert not at.exception
    assert not any(m.label == "Leaf-relative coverage" for m in at.metric)
    get_by_label(at.radio, "Image source").set_value("Upload a leaf").run()
    assert get_by_label(at.button, "Analyze specimen").disabled


def test_studio_full_mode_honestly_falls_back_when_weights_missing(monkeypatch):
    from src import model_store
    monkeypatch.setattr(model_store, "get_checkpoint", lambda *_: None)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    get_by_label(at.button, "Analyze specimen").click().run()
    assert not at.exception
    assert at.session_state["plantdoc_result"]["method"] == "hsv-baseline"
    assert at.session_state["plantdoc_result"]["top"] is None
    assert any("Classifier unavailable" in w.value for w in at.warning)
    assert any("U-Net unavailable" in w.value for w in at.warning)


def test_actual_release_inference_and_threshold_when_local_weights_are_present():
    import numpy as np
    import pytest
    from src import model_store
    model_dir = APP.parent / "models"
    for kind in ("classifier", "unet-v2"):
        release, expected = model_store.ARTIFACTS[kind]
        p = model_dir / release.split("/")[-1]
        if not p.is_file() or model_store.sha256_file(p) != expected:
            pytest.skip("Pinned local release checkpoints unavailable (no downloads in tests).")
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    get_by_label(at.button, "Analyze specimen").click().run()
    assert not at.exception
    analysis = at.session_state["plantdoc_result"]
    assert analysis["method"] == "unet-v2"
    assert analysis["top"][0]["class_name"] == "Tomato___Early_blight"
    assert abs(analysis["top"][0]["confidence"] - 80.02) < 0.1
    assert analysis["threshold"] == 0.55 and analysis["tta"] is True
    previous_scores = analysis["probability"].copy()
    default_coverage = get_by_label(at.metric, "Leaf-relative coverage").value
    get_by_label(at.slider, "U-Net lesion score threshold").set_value(.75).run()
    assert not at.exception
    assert get_by_label(at.metric, "Leaf-relative coverage").value != default_coverage
    assert np.array_equal(at.session_state["plantdoc_result"]["probability"], previous_scores)
    get_by_label(at.selectbox, "Displayed layer").set_value("U-Net pixel score map").run()
    assert not at.exception
    assert any("Dark purple" in c.value for c in at.caption)
