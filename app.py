"""PlantDoc AI — Streamlit app.

Tab 1 — Diagnose: upload a leaf photo, get the predicted disease + top-3.
Tab 2 — Lesion & Severity: classical lesion segmentation + severity score.
Tab 3 — Treatment: information for the predicted disease (incl. organic
options) with a clear disclaimer.

If no trained checkpoint exists (``models/resnet18_plantvillage_full.pth``),
Tab 1 says so honestly instead of inventing a prediction. The lesion
pipeline in Tab 2 works without any model.
"""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import classifier, dataset as ds_mod, lesion as lesion_mod  # noqa: E402
from src.treatments import DISCLAIMER, get_treatment  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT = PROJECT_ROOT / "models" / "resnet18_plantvillage_full.pth"
# The 43 MB checkpoint lives as a GitHub Release asset (it is too large for
# the repo itself — see .gitignore). On first run without a local copy
# (e.g. Streamlit Cloud), download it from the release.
RELEASE_ASSET_URL = (
    "https://github.com/graenvao/plantdoc-ai/releases/download/"
    "v1.0/resnet18_plantvillage_full.pth"
)
IMAGE_SIZE = 128


def ensure_checkpoint() -> Path:
    """Return the local checkpoint, downloading it from the release if needed."""
    if not CHECKPOINT.exists():
        CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
        import urllib.request

        urllib.request.urlretrieve(RELEASE_ASSET_URL, CHECKPOINT)
    return CHECKPOINT


@st.cache_resource
def load_model():
    return classifier.load_checkpoint(ensure_checkpoint())


def preprocess_for_model(pil_image: Image.Image):
    import torch
    from torchvision import transforms

    tfm = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return tfm(pil_image.convert("RGB"))


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


st.set_page_config(page_title="PlantDoc AI", page_icon="🌿", layout="wide")
st.title("🌿 PlantDoc AI")
st.caption(
    "Leaf disease detection + lesion segmentation + severity scoring — "
    "a portfolio project by a 2nd-year Bioengineering student at "
    "Dalian University of Technology (DUT)."
)

uploaded = st.file_uploader(
    "Upload a leaf photo (JPG/PNG)", type=["jpg", "jpeg", "png"]
)

if uploaded is None:
    st.info("Upload a leaf photo to start. PlantVillage-style photos — one leaf, "
            "plain background — work best.")
    st.stop()

pil_image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
st.image(pil_image, caption="Uploaded leaf", width=360)

model, classes = load_model()
top3 = None
predicted = None
if model is None:
    st.warning(
        "⚠️ No trained classifier checkpoint found "
        f"(`{CHECKPOINT.name}` is missing). Run `python scripts/train.py` "
        "first — see the README. Tab 1 predictions are unavailable, but the "
        "lesion analysis in Tab 2 still works."
    )
else:
    tensor = preprocess_for_model(pil_image)
    top3 = classifier.predict_topk(model, tensor, classes, k=3)
    predicted = top3[0]["class_name"]

tab1, tab2, tab3 = st.tabs([
    "🔍 Diagnose",
    "🩺 Lesion & Severity",
    "💊 Treatment",
])

with tab1:
    st.header("Diagnosis")
    if top3 is None:
        st.info("Classifier unavailable — no checkpoint. Train the model to "
                "enable disease prediction.")
    else:
        label = ds_mod.pretty_label(predicted)
        st.metric("Predicted disease", label,
                  f"{top3[0]['confidence']:.1f}% confidence")
        st.subheader("Top 3 predictions")
        for entry in top3:
            st.write(
                f"- **{ds_mod.pretty_label(entry['class_name'])}** — "
                f"{entry['confidence']:.1f}%"
            )
        st.caption(
            "The classifier was trained on PlantVillage (lab-condition photos, "
            "plain backgrounds). Field photos will perform worse — see the "
            "README limitations."
        )

with tab2:
    st.header("Lesion segmentation & severity")
    result = lesion_mod.analyse(pil_to_bgr(pil_image))
    col1, col2 = st.columns(2)
    col1.metric("Severity", f"{result['severity_percent']:.1f}%",
                result["severity_band"])
    col2.metric("Lesion area", f"{result['lesion_pixels']:,} px",
                f"of {result['leaf_pixels']:,} leaf px")
    st.image(bgr_to_pil(result["overlay_bgr"]),
             caption="Lesion overlay — red = detected lesion, green = leaf outline")
    st.caption(
        "Classical colour-threshold segmentation (HSV/Lab), not a learned "
        "model. It is a transparent baseline: lesions are detected as "
        "non-green tissue inside the leaf mask."
    )

with tab3:
    st.header("Treatment information")
    if predicted is None:
        st.info("No disease predicted (classifier unavailable), so no specific "
                "treatment info can be shown. Upload a photo after training "
                "the model, or pick a disease below.")
        disease = st.selectbox(
            "Or browse a disease:",
            ["—"] + sorted(ds_mod.load_classes()),
        )
        chosen = None if disease == "—" else disease
    else:
        chosen = predicted
        st.subheader(ds_mod.pretty_label(chosen))
    if chosen:
        info = get_treatment(chosen)
        st.write(f"**What it is:** {info['description']}")
        st.write(f"**Likely cause:** {info['cause']}")
        st.write(f"**General management:** {info['management']}")
    st.warning(DISCLAIMER)
