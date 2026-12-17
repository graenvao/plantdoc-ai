"""PlantDoc AI — Streamlit app.

Tab 1 — Diagnose: upload a leaf photo, get the predicted disease + top-3.
Tab 2 — Lesion & Severity: learned U-Net lesion segmentation (trained on
PlantSeg pixel masks) + severity score, with the classical colour rule shown
for comparison and as fallback when no segmentation checkpoint is present.
Tab 3 — Treatment: information for the predicted disease (incl. organic
options) with a clear disclaimer.

If no trained checkpoint exists (``models/resnet18_plantvillage_full.pth``),
Tab 1 says so honestly instead of inventing a prediction. The lesion
pipeline in Tab 2 works without any model.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import classifier, dataset as ds_mod, lesion as lesion_mod  # noqa: E402
from src import segmentation as seg_mod  # noqa: E402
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
CHECKPOINT_SHA256 = "271493736f31916023e6f599b79899c6d4866deef5900e96fd5a6ec6bce5cb58"
SEG_V2_SHA256 = "03564d261c089e685b21d20170af9af76838d22f5aa282a4978b891e5ef9f28a"
SEG_V1_SHA256 = "de5b4a01c18333521d725e811dfbed9af667ca68f8237fd6ecd404b1e505d4d3"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url: str, dest: Path, expected_sha256: str) -> bool:
    if dest.exists() and _sha256(dest) == expected_sha256:
        return True
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pth.part")
    try:
        urllib.request.urlretrieve(url, tmp)
        if _sha256(tmp) != expected_sha256:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def ensure_checkpoint() -> Path | None:
    """Return verified local checkpoint, or None if unavailable/corrupt."""
    if _download_verified(RELEASE_ASSET_URL, CHECKPOINT, CHECKPOINT_SHA256):
        return CHECKPOINT
    return None


@st.cache_resource
def load_model():
    path = ensure_checkpoint()
    if path is None:
        return None, None
    return classifier.load_checkpoint(path)


SEG_CHECKPOINT = PROJECT_ROOT / "models" / "unet_plantseg.pth"
# v2 (larger training run, test Dice 0.687 with TTA vs v1 0.631) is the
# preferred checkpoint, hosted as a GitHub Release asset like the
# classifier. Deployed copies download v2 first, then fall back to the
# v1 asset, then to the classical pipeline with an honest notice.
SEG_CHECKPOINT_V2 = PROJECT_ROOT / "models" / "unet_plantseg_v2.pth"
SEG_RELEASE_ASSET_URL_V2 = (
    "https://github.com/graenvao/plantdoc-ai/releases/download/"
    "v1.2/unet_plantseg_v2.pth"
)
SEG_RELEASE_ASSET_URL = (
    "https://github.com/graenvao/plantdoc-ai/releases/download/"
    "v1.1/unet_plantseg.pth"
)


def ensure_seg_checkpoint() -> Path | None:
    """Return verified v2 checkpoint, falling back to verified v1."""
    if _download_verified(SEG_RELEASE_ASSET_URL_V2, SEG_CHECKPOINT_V2, SEG_V2_SHA256):
        return SEG_CHECKPOINT_V2
    if _download_verified(SEG_RELEASE_ASSET_URL, SEG_CHECKPOINT, SEG_V1_SHA256):
        return SEG_CHECKPOINT
    return None

@st.cache_resource
def load_seg_model():
    path = ensure_seg_checkpoint()
    if path is None:
        return None
    try:
        return seg_mod.load_checkpoint(path)
    except Exception:
        return None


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


def _severity_text(result: dict) -> str:
    value = result["severity_percent"]
    return "Unavailable" if value is None else f"{value:.1f}%"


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

raw_upload = uploaded.read()
if len(raw_upload) > 15 * 1024 * 1024:
    st.error("Image is larger than 15 MB. Please upload a smaller leaf photo.")
    st.stop()
try:
    opened = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_upload)))
    opened.load()
except Exception:
    st.error("That file could not be decoded as an image.")
    st.stop()
if opened.width * opened.height > 25_000_000:
    st.error("Image dimensions are too large. Please resize it and try again.")
    st.stop()
if opened.mode in ("RGBA", "LA") or (opened.mode == "P" and "transparency" in opened.info):
    rgba = opened.convert("RGBA")
    background = Image.new("RGB", rgba.size, (255, 255, 255))
    background.paste(rgba, mask=rgba.getchannel("A"))
    pil_image = background
else:
    pil_image = opened.convert("RGB")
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
                  f"{top3[0]['confidence']:.1f}% uncalibrated model score")
        st.subheader("Top 3 predictions")
        for entry in top3:
            st.write(
                f"- **{ds_mod.pretty_label(entry['class_name'])}** — "
                f"{entry['confidence']:.1f}%"
            )
        if top3[0]["confidence"] < 50:
            st.warning("Low model score — treat this diagnosis as uncertain and confirm independently before acting.")
        st.caption(
            "Scores are uncalibrated softmax outputs over 38 supported classes; unsupported or non-leaf inputs can still receive a prediction. "
            "The classifier was trained on PlantVillage (lab-condition photos, "
            "plain backgrounds). Field photos will perform worse — see the "
            "README limitations."
        )

with tab2:
    st.header("Lesion segmentation & severity")
    bgr = pil_to_bgr(pil_image)
    classical = lesion_mod.analyse(bgr)
    seg_model = load_seg_model()
    if seg_model is not None:
        learned = seg_mod.analyse_learned(seg_model, bgr)
        col1, col2, col3 = st.columns(3)
        col1.metric("Estimated lesion coverage (U-Net)", _severity_text(learned),
                    learned["severity_band"])
        col2.metric("Lesion area", f"{learned['lesion_pixels']:,} px",
                    f"of {learned['leaf_pixels']:,} leaf px")
        col3.metric("Lesion share of image",
                    f"{learned['lesion_percent_of_image']:.1f}%")
        st.image(bgr_to_pil(learned["overlay_bgr"]),
                 caption="Learned lesion overlay — red = U-Net lesion mask, "
                         "green = leaf outline")
        st.caption(
            "U-Net (ResNet18 encoder) trained on PlantSeg in-the-wild "
            "images with manually annotated lesion masks. Leaf area still "
            "comes from the classical leaf mask, so severity is lesion "
            "pixels as a share of leaf pixels. The segmentation model was "
            "trained on field photos while the classifier uses PlantVillage "
            "lab photos — expect some domain shift."
        )
        st.subheader("Classical baseline (for comparison)")
        st.write(
            f"HSV colour rule coverage: **{_severity_text(classical)}** "
            f"({classical['severity_band']}) — it under-detects lesion area; "
            "see the README evaluation."
        )
        st.image(bgr_to_pil(classical["overlay_bgr"]),
                 caption="Classical overlay — red = colour-rule lesion")
    else:
        st.info(
            "No learned segmentation checkpoint found "
            f"(`models/{SEG_CHECKPOINT.name}`), showing the classical "
            "colour-rule baseline only. Train it with "
            "`python scripts/prepare_plantseg.py` then "
            "`python scripts/train_segmentation.py`."
        )
        col1, col2 = st.columns(2)
        col1.metric("Estimated lesion coverage", _severity_text(classical),
                    classical["severity_band"])
        col2.metric("Lesion area", f"{classical['lesion_pixels']:,} px",
                    f"of {classical['leaf_pixels']:,} leaf px")
        st.image(bgr_to_pil(classical["overlay_bgr"]),
                 caption="Lesion overlay — red = detected lesion, "
                         "green = leaf outline")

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
