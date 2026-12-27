"""PlantDoc AI: an inspectable, research-only leaf analysis workbench."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import classifier, dataset, lesion, model_store, segmentation, workbench as wb
from src.treatments import DISCLAIMER, get_treatment

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
SAMPLES = {
    "Apple · apple scab": ("Apple___Apple_scab.jpg", "Apple___Apple_scab"),
    "Tomato · early blight": ("Tomato___Early_blight.jpg", "Tomato___Early_blight"),
    "Tomato · healthy": ("Tomato___healthy.jpg", "Tomato___healthy"),
}
CAPTURES = [
    "Single leaf / plain background",
    "Field photo / complex background",
    "Other / unsure",
]

st.set_page_config(
    page_title="PlantDoc AI — Leaf inspection studio",
    page_icon="🌿",
    layout="wide",
)
# Native widgets and theme remain usable without CSS; no hidden menu or
# overridden focus outlines. Large, simple areas and clear labels at all widths.
st.markdown("""
<style>
@media (min-width: 900px) {
  .stMainBlockContainer {max-width: 1240px; padding-top: 2.6rem;}
}
.pd-hero {
  padding: 1.9rem 2rem 1.8rem;
  background: #142D23;
  border: 1px solid #345443;
  border-radius: 12px;
  color: #F8F8EC;
  margin-bottom: .65rem;
}
.pd-hero h1 {
  color: #F8F8EC !important;
  font-size: clamp(2.1rem,4.5vw,3.35rem);
  font-family: Georgia, serif;
  letter-spacing: -.05em; font-weight: 400;
  line-height: 1.04;
  padding: .18rem 0 .55rem;
}
.pd-hero p {color: #D1E2D4; max-width: 730px; font-size: 1.03rem; margin: 0}
.pd-kicker {
  color: #D2E4A9; font: 700 .73rem/1.25 monospace;
  letter-spacing: .13em; text-transform: uppercase; margin-bottom: .35rem;
}
.pd-hero .pd-sub {
  border-top: 1px solid #466454; padding-top: .9rem; margin-top: 1.3rem;
  display: flex; gap: .65rem 2rem; flex-wrap: wrap;
  color:#E4EADA; font: .75rem/1.5 monospace;
}
.pd-step {font-size: .72rem; letter-spacing: .1em; text-transform: uppercase;
  font-weight: 700; color: #48694F; margin-bottom: -.1rem;}
[data-testid="stMetric"] {background:#F0F3E9; border:1px solid #D7DFD2;
  border-radius:8px; padding:.7rem .8rem;}
[data-testid="stMetricValue"] {font-family: Georgia, serif; letter-spacing:-.03em;}
[data-testid="stImage"] img {border-radius:7px;}
[data-testid="stCaptionContainer"] {line-height:1.5;}
@media (max-width: 640px) {
  .stMainBlockContainer {padding-top: 3.8rem;}
  .pd-hero {padding:1.05rem;}
  .pd-hero .pd-sub {gap:.25rem .9rem;font-size:.68rem;padding-top:.65rem;margin-top:.8rem;}
  .pd-second {display:block;}
  .pd-hero p {font-size:.94rem}
}
</style>
<header class="pd-hero">
<div class="pd-kicker">PlantDoc AI / research workbench • v2</div>
<h1>Read the leaf. <span class="pd-second">Inspect the evidence.</span></h1>
<p>Identify candidate classes, trace detected regions and examine how estimated lesion coverage changes with the model threshold. See exactly what the model does — and what it cannot establish.</p>
<div class="pd-sub"><span>01 CLASSIFICATION / ResNet18</span>
<span>02 REGION ANALYSIS / U-Net + HSV</span>
<span>03 REPRODUCIBLE EXPORT / PNG + CSV + JSON</span></div>
</header>
""", unsafe_allow_html=True)
st.caption("Created by Revo • Bioengineering, Dalian University of Technology • Research demonstration, not a confirmed diagnosis.")


@st.cache_resource(show_spinner=False)
def load_classifier():
    path = model_store.get_checkpoint("classifier", MODELS)
    if path is None:
        raise RuntimeError("Verified classifier checkpoint unavailable.")
    model, classes = classifier.load_checkpoint(path)
    if model is None or classes != dataset.load_classes():
        raise RuntimeError("Classifier checkpoint or class list is incompatible.")
    return model, classes


@st.cache_resource(show_spinner=False)
def load_segmenter():
    # Fall back only to a successfully loaded, hash-verified known artifact.
    for kind in ("unet-v2", "unet-v1"):
        path = model_store.get_checkpoint(kind, MODELS)
        if path is not None:
            try:
                model = segmentation.load_checkpoint(path)
                if model is not None:
                    return model, kind
            except Exception:
                continue
    raise RuntimeError("Verified U-Net checkpoints unavailable.")


def preprocess(image):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])(image)


def analyse(input_image: wb.InputImage, full: bool) -> dict:
    """Keep only this session's result; cache resources, never uploaded bytes."""
    image = input_image.image
    bgr = wb.to_bgr(image)
    classical = lesion.analyse(bgr)
    result = {
        "classical": classical, "top": None, "probability": None,
        "method": "hsv-baseline", "threshold": None, "input_size": None,
        "tta": False, "messages": [],
    }
    if full:
        with st.spinner("Loading verified ResNet18 and running inference…"):
            try:
                model, classes = load_classifier()
                result["top"] = classifier.predict_topk(model, preprocess(image), classes, k=3)
            except Exception:
                result["messages"].append("Classifier unavailable: checkpoint or inference failed. No scores shown.")
        with st.spinner("Loading verified U-Net and generating the pixel score map…"):
            try:
                model, kind = load_segmenter()
                prob = segmentation.predict_probability(model, image)
                if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
                    raise ValueError("Invalid pixel scores")
                result.update(
                    probability=prob, method=kind,
                    threshold=float(model.threshold), tta=bool(model.tta),
                    input_size=int(model.image_size),
                )
            except Exception:
                result["messages"].append("U-Net unavailable: showing the classical HSV fallback only.")
    return result


def estimate_text(result: dict) -> str:
    value = result["severity_percent"]
    return "Unavailable" if value is None else f"{value:.2f}%"


def evidence_view():
    st.subheader("Evaluation, not marketing")
    classifier_log = json.loads((ROOT / "logs/full_eval_2026-12-08.json").read_text())
    old = json.loads((ROOT / "logs/segmentation_eval.json").read_text())
    new = json.loads((ROOT / "logs/segmentation_eval_v2.json").read_text())
    m1, m2, m3 = st.columns(3)
    m1.metric("Classifier accuracy", f"{classifier_log['test_accuracy']:.2f}%", help="Internal full test pool; subset monitored during training")
    m2.metric("U-Net v2 Dice", f"{new['test_at_chosen_tta']['dice_micro']:.3f}", help="PlantSeg-derived benchmark, threshold 0.55 + flip TTA")
    m3.metric("HSV baseline Dice", f"{old['test_classical_hsv']['dice_micro']:.3f}", help="Same 400-image benchmark")
    st.caption(
        f"Classifier: {classifier_log['correct']:,} correct out of {classifier_log['test_images']:,} "
        "PlantVillage images. A capped subset of 760 images from this pool was monitored during training; "
        "this is not an untouched independent estimate. Field-photo accuracy has not been established."
    )
    st.markdown("#### Segmentation comparison on the same 400-image PlantSeg-derived test set")
    entries = [
        ("Classical HSV", old["test_classical_hsv"]),
        ("U-Net v1 · threshold 0.50", old["test_learned_unet"]),
        ("U-Net v2 · threshold 0.55 + flip TTA", new["test_at_chosen_tta"]),
    ]
    frame = pd.DataFrame([
        {"Method": name, "Dice (micro)": score["dice_micro"], "IoU": score["iou_micro"],
         "Precision": score["precision"], "Recall": score["recall"], "Dice (macro)": score["dice_macro"]}
        for name, score in entries
    ])
    st.dataframe(frame.style.format(precision=3), hide_index=True, width="stretch")
    st.warning(
        "Known overlap: 5 test images also occur in the v1 training split and 1 in validation. "
        "The 400-image result may therefore be optimistic and is not independent external validation. "
        "The classical leaf denominator and disease severity estimates have not been externally benchmarked."
    )
    st.markdown("#### Provenance and reproducibility")
    st.table(pd.DataFrame([
        {"Stage": "Image classification", "Source / settings": "PlantVillage · 38 classes · 128 × 128 · ResNet18 (v1.0)"},
        {"Stage": "Pixel scoring", "Source / settings": "PlantSeg · U-Net / ResNet18 · 160 × 160 · v1.2 release; flip TTA"},
        {"Stage": "Leaf-area estimate", "Source / settings": "Classical green/HSV mask · morphological cleanup · largest component"},
        {"Stage": "Fallback", "Source / settings": "Verified U-Net v1 (v1.1), then classical HSV; labeled explicitly"},
    ]))
    st.markdown(
        "[Source code and run logs](https://github.com/graenvao/plantdoc-ai) · "
        "[PlantVillage study](https://doi.org/10.3389/fpls.2016.01419) · "
        "[PlantSeg dataset](https://doi.org/10.5281/zenodo.13293891)"
    )
    st.download_button("Download existing classifier evaluation JSON", data=json.dumps(classifier_log, indent=2),
                       file_name="classifier-evaluation.json", mime="application/json")
    st.download_button("Download existing segmentation evaluation JSON", data=json.dumps(new, indent=2),
                       file_name="segmentation-v2-evaluation.json", mime="application/json")
    with st.expander("What the scores cannot establish"):
        st.write(
            "A classifier softmax score or pixel-map score is not a calibrated probability of disease. "
            "The model only predicts one of its 38 supported labels and can assign a score to unrelated inputs. "
            "Lesion coverage is a pixel-area ratio, not a physical measurement, crop-loss forecast, "
            "severity grade from a validated clinical/agronomic scale, or a diagnosis."
        )


def reference_view(top=None):
    st.subheader("Class reference library")
    st.caption("Learn what a supported candidate class describes. This content is not a treatment recommendation.")
    classes = sorted(dataset.load_classes())
    default = classes.index(top[0]["class_name"]) if top and top[0]["class_name"] in classes else 0
    if top:
        st.caption("Current model candidate: " + dataset.pretty_label(top[0]["class_name"]))
    reference_key = "reference_" + (top[0]["class_name"] if top else "all")
    chosen = st.selectbox("Browse all 38 supported classes", classes, index=default,
                          format_func=dataset.pretty_label, key=reference_key)
    info = get_treatment(chosen)
    st.markdown(f"#### {dataset.pretty_label(chosen)}")
    st.write("**Typical presentation:**", info["description"])
    st.write("**Known cause of this class:**", info["cause"])
    with st.expander("General horticultural management information (not personalized)"):
        st.write(info["management"])
        st.caption("These original reference notes have not been independently reviewed or adapted to a location. "
                   "Do not use a model prediction as grounds for chemical, biological, or removal decisions.")
    st.warning(DISCLAIMER)


work, evidence, reference = st.tabs(["01  Inspection studio", "02  Model evidence", "03  Class reference"])
top = None
with work:
    left, right = st.columns([0.90, 1.60], gap="large")
    input_image = None
    sample_label = None
    source_name = None
    with left:
        st.markdown('<p class="pd-step">01 / Capture</p>', unsafe_allow_html=True)
        st.subheader("Select a specimen")
        source = st.radio("Image source", ["Explore a sample", "Upload a leaf"], horizontal=True)
        if source == "Explore a sample":
            sample = st.selectbox("Reference sample", list(SAMPLES), index=1)
            filename, sample_label = SAMPLES[sample]
            try:
                raw = (ROOT / "data/samples" / filename).read_bytes()
                input_image = wb.decode_image(raw)
                source_name = "Bundled PlantVillage sample: " + sample
                st.caption(f"Dataset class: {dataset.pretty_label(sample_label)}. Three existing repository samples, not an independent test set.")
            except (OSError, ValueError) as exc:
                st.error(f"Sample could not be loaded: {exc}")
            capture = CAPTURES[0]
        else:
            uploaded = st.file_uploader("JPEG or PNG • maximum 15 MB", type=["jpg", "jpeg", "png"])
            capture = st.selectbox("Capture conditions", CAPTURES, index=2)
            if uploaded is not None:
                try:
                    input_image = wb.decode_image(uploaded.getvalue())
                    source_name = "User-uploaded image"
                except ValueError as exc:
                    st.error(str(exc))
        st.markdown('<p class="pd-step">02 / Analysis method</p>', unsafe_allow_html=True)
        mode = st.radio("Analysis mode", ["Full models + HSV comparison", "HSV baseline only (offline)"])
        st.caption("Full analysis downloads existing verified weights on first use. HSV-only mode needs no model download.")
        signature = (input_image.sha256, capture, mode, sample_label) if input_image else None
        if st.session_state.get("plantdoc_signature") != signature:
            st.session_state.pop("plantdoc_result", None)
            st.session_state.pop("plantdoc_threshold", None)
            st.session_state["plantdoc_signature"] = signature
        if st.button("Analyze specimen", type="primary", width="stretch", disabled=input_image is None):
            st.session_state["plantdoc_result"] = analyse(input_image, mode.startswith("Full"))
            st.session_state.pop("plantdoc_threshold", None)
        analyzed = st.session_state.get("plantdoc_result")
        if analyzed and analyzed["messages"]:
            for message in analyzed["messages"]:
                st.warning(message)
        if input_image:
            if analyzed is not None:
                st.image(input_image.image, caption="Analysis input", width="stretch")
            ow, oh = input_image.original_size
            aw, ah = input_image.image.size
            st.caption(f"Original: {ow} × {oh} px  ·  Analysis: {aw} × {ah} px")
            if input_image.original_size != input_image.image.size:
                st.info("Large image downsampled for bounded processing. Pixel areas refer to analysis resolution.")
        with st.expander("Capture checklist"):
            st.markdown("- One intact leaf against a plain background.\n"
                        "- Even lighting with no strong shadows or glare.\n"
                        "- Image focused on the symptoms; avoid hands, soil and overlapping leaves.\n"
                        "- For field images, inspect the mask rather than trusting its area ratio.")

    with right:
        st.markdown('<p class="pd-step">03 / Inspect</p>', unsafe_allow_html=True)
        st.subheader("Specimen findings")
        if analyzed is None:
            st.info("Choose Analyze specimen to produce fresh results. No model prediction or severity is shown before analysis.")
            with st.container(border=True):
                st.markdown("#### What you will inspect")
                if input_image is not None:
                    preview, guide = st.columns([1.0, 1.2])
                    preview.image(input_image.image, caption="Specimen ready for analysis", width="stretch")
                else:
                    guide = st.container()
                with guide:
                    st.markdown("**Class candidates** — top scores and margin, with explicit uncertainty.")
                    st.markdown("**Pixel evidence** — inspect binary masks, annotated regions and model score map.")
                    st.markdown("**Measurement** — leaf-relative estimate and whole-frame lesion share.")
                    st.markdown("**Export** — exact masks and connected-region inventory.")
        else:
            top = analyzed["top"]
            triage = wb.classify_review(top, capture)
            with st.container(border=True):
                st.markdown("#### Class candidates")
                if top:
                    leader = dataset.class_info(top[0]["class_name"])
                    st.caption(f"{triage['status']}  •  {leader['host']}")
                    st.markdown("### " + leader["disease"].replace("_", " "))
                    for entry in top:
                        st.progress(min(1.0, max(0.0, entry["confidence"] / 100)),
                                    text=f"{dataset.pretty_label(entry['class_name'])} · {entry['confidence']:.2f}%")
                    st.caption(
                        f"Top-two margin: {triage['margin']:.2f} percentage points. "
                        "Softmax scores are uncalibrated over 38 classes, not probabilities of actual disease."
                    )
                    if sample_label is not None:
                        comparison = "matches" if top[0]["class_name"] == sample_label else "does NOT match"
                        st.write(f"Sample check: leading model class **{comparison}** the bundled dataset label.")
                else:
                    st.write("No classifier prediction. Baseline analysis or unavailable model.")
                for flag in triage["flags"]:
                    st.warning(flag)

            classical = analyzed["classical"]
            probability = analyzed["probability"]
            bgr = wb.to_bgr(input_image.image)
            threshold = None
            method = analyzed["method"]
            if probability is not None:
                threshold = st.slider(
                    "U-Net lesion score threshold",
                    min_value=0.20, max_value=0.85, value=analyzed["threshold"],
                    step=0.05, key="plantdoc_threshold",
                    help="Sensitivity control for the displayed mask, not a calibrated disease score.",
                )
                result = wb.learned_at_threshold(bgr, classical["leaf_mask"], probability, threshold)
                label = "U-Net v2" if method == "unet-v2" else "U-Net v1 (verified fallback)"
                st.caption(
                    f"{label} · {analyzed['input_size']} px model input"
                    f" · {'flip TTA' if analyzed['tta'] else 'no TTA'}"
                    f" · checkpoint default {analyzed['threshold']:.2f}"
                    + (" · exploratory threshold in use" if abs(threshold - analyzed["threshold"]) > 1e-6 else " · default threshold")
                )
            else:
                result = wb.result_from_masks(bgr, classical["leaf_mask"], classical["lesion_mask"])
                st.caption("Classical HSV baseline · conservative color rule · not learned lesion segmentation")
            review = wb.mask_review(result["leaf_mask"], result["raw_lesion_mask"], capture)
            rows, _ = wb.component_inventory(result["clipped_lesion_mask"])
            a, b, c = st.columns(3)
            a.metric("Leaf-relative coverage", estimate_text(result), help="Detected pixels intersecting the estimated leaf, divided by estimated leaf pixels")
            b.metric("Frame lesion share", f"{review['raw_lesion_percent_of_frame']:.2f}%", help="Detected pixels before leaf intersection / all analysis pixels")
            c.metric("Leaf mask share", f"{review['leaf_percent_of_frame']:.2f}%", help="Classical estimated leaf pixels / all analysis pixels")
            st.caption(
                f"{result['lesion_pixels']:,} detected pixels inside {result['leaf_pixels']:,} estimated leaf pixels"
                f" · {review['lesion_pixels_outside_leaf']:,} detected pixels outside leaf"
                f" · {len(rows):,} connected mask regions. "
                "A pixel-area estimate, not expert-scored severity."
            )
            for flag in review["flags"]:
                st.warning(flag)
            if not review["flags"]:
                st.caption("No heuristic mask warning triggered; visually verify the denominator.")

            st.markdown("#### Inspect layers")
            layer_choices = ["Annotated overlay", "Numbered regions", "Leaf mask", "Lesion mask inside leaf", "Raw lesion mask"]
            if probability is not None:
                layer_choices += ["U-Net pixel score map", "HSV baseline overlay"]
            view = st.selectbox("Displayed layer", layer_choices)
            visual = {
                "Annotated overlay": lambda: wb.to_pil(result["overlay_bgr"]),
                "Numbered regions": lambda: wb.numbered_regions(result, rows),
                "Leaf mask": lambda: Image.fromarray(result["leaf_mask"]),
                "Lesion mask inside leaf": lambda: Image.fromarray(result["clipped_lesion_mask"]),
                "Raw lesion mask": lambda: Image.fromarray(result["raw_lesion_mask"]),
                "U-Net pixel score map": lambda: wb.probability_view(probability),
                "HSV baseline overlay": lambda: wb.to_pil(classical["overlay_bgr"]),
            }[view]()
            p1, p2 = st.columns(2)
            p1.image(input_image.image, caption="Input / same analysis resolution", width="stretch")
            p2.image(visual, caption=view, width="stretch")
            if view == "U-Net pixel score map":
                st.caption("Dark purple → green → yellow: lower to higher raw pixel model scores. Not calibrated disease probabilities.")
            elif view in ["Annotated overlay", "HSV baseline overlay", "Numbered regions"]:
                st.caption("Red = detected lesion pixels inside estimated leaf. Green = leaf outline when below 92% frame coverage. Numbered view marks the 20 largest connected regions.")
            else:
                st.caption("White = mask-positive pixels; black = background.")

            with st.expander("Region inventory · inspect connected mask components", expanded=True):
                if rows:
                    st.dataframe(
                        pd.DataFrame(rows[:100])[["region", "area_px", "share_of_detected_area_percent",
                                                "centroid_x_px", "centroid_y_px"]],
                        hide_index=True, width="stretch",
                    )
                    st.caption("Largest 100 regions shown; complete region list in export. Connected components may merge or divide real lesions; coordinates are analysis pixels.")
                else:
                    st.info("No positive connected regions inside the estimated leaf.")
            if probability is not None:
                with st.expander("Threshold sensitivity and HSV comparison"):
                    st.caption("Checkpoint inference remains fixed. These alternate thresholds are exploratory; model benchmark uses its stored default.")
                    sweep = []
                    for t in sorted(set([0.40, 0.50, 0.55, 0.60, 0.70, round(threshold, 2)])):
                        mask = segmentation.mask_from_probability(probability, threshold=t)
                        candidate = lesion.severity_score(classical["leaf_mask"], mask)
                        sweep.append({
                            "Threshold": t,
                            "Leaf-relative coverage (%)": candidate["severity_percent"],
                            "Frame lesion share (%)": 100 * np.count_nonzero(mask) / mask.size,
                        })
                    st.line_chart(pd.DataFrame(sweep), x="Threshold",
                                  y=["Leaf-relative coverage (%)", "Frame lesion share (%)"])
                    st.write("HSV baseline leaf-relative coverage:", estimate_text(classical))
                    st.caption("Disagreement is informative, not evidence that one estimated percentage is correct.")

            st.markdown("#### Save the inspection")
            artifact_hashes = {}
            if top:
                artifact_hashes["classifier"] = model_store.ARTIFACTS["classifier"][1]
            if method in model_store.ARTIFACTS:
                artifact_hashes[method] = model_store.ARTIFACTS[method][1]
            report = {
                "schema": wb.REPORT_SCHEMA,
                "purpose": "Research demonstration; not an independently confirmed diagnosis.",
                "input": {
                    "name": source_name, "sha256_original_bytes": input_image.sha256,
                    "original_size_px": list(input_image.original_size),
                    "analysis_size_px": list(input_image.image.size),
                    "capture_conditions": capture, "sample_dataset_class": sample_label,
                },
                "classifier": {"candidates": top, "score_type": "uncalibrated softmax percentage", "review": triage},
                "segmentation": {
                    "method": method, "review": review, "threshold": threshold,
                    "checkpoint_default_threshold": analyzed["threshold"], "flip_tta": analyzed["tta"],
                    "model_input_px": analyzed["input_size"], "leaf_mask_method": "classical green/HSV",
                    "leaf_pixels": result["leaf_pixels"], "lesion_pixels_inside_leaf": result["lesion_pixels"],
                    "leaf_relative_coverage_percent": result["severity_percent"],
                    "connected_mask_regions": len(rows),
                    "hsv_baseline_coverage_percent": classical["severity_percent"],
                },
                "checkpoint_sha256": artifact_hashes,
                "limitations": [
                    "Closed 38-class vocabulary; unrelated inputs can receive high scores.",
                    "Classifier test-pool subset was monitored during training.",
                    "PlantSeg-derived test set has known duplicate overlap.",
                    "Leaf denominator and severity are not externally validated.",
                    "Connected regions are not confirmed lesions or physical area.",
                ],
            }
            st.download_button(
                "Download inspection bundle (.zip)",
                data=wb.report_bundle(report, input_image.image, result, rows, probability),
                file_name="plantdoc-inspection.zip", mime="application/zip",
                type="primary", width="stretch",
            )
            st.caption(
                "Includes analysis input, raw and leaf-intersected masks, overlay, per-region CSV, JSON provenance"
                + (", and lossless pixel score array" if probability is not None else "")
                + ". No automated transmission to a third party."
            )

with evidence:
    evidence_view()
with reference:
    reference_view(top)
