"""Inspectable, session-local analysis and portable evidence exports.

The training and inference methods live in classifier/segmentation/lesion.
This module does not calibrate scores, retrain models, or identify a disease.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src import lesion, segmentation

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_INPUT_PIXELS = 25_000_000
MAX_WORKING_EDGE = 1200
REPORT_SCHEMA = "plantdoc-inspection/1"


@dataclass
class InputImage:
    image: Image.Image
    original_size: tuple[int, int]
    sha256: str
    format: str


def decode_image(raw: bytes) -> InputImage:
    """Bound decoding and CV memory; preserve sample/native small image sizes."""
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Select a non-empty image smaller than 15 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as source:
            fmt = source.format
            if fmt not in {"JPEG", "PNG"}:
                raise ValueError("Only actual JPEG and PNG images are supported.")
            if source.width * source.height > MAX_INPUT_PIXELS:
                raise ValueError("Image exceeds 25 million pixels. Resize and try again.")
            if source.width < 16 or source.height < 16:
                raise ValueError("Image must be at least 16 × 16 pixels.")
            image = ImageOps.exif_transpose(source)
            original_size = image.size
            image.load()
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                base = Image.new("RGB", rgba.size, (255, 255, 255))
                base.paste(rgba, mask=rgba.getchannel("A"))
                image = base
            else:
                image = image.convert("RGB")
            image.thumbnail((MAX_WORKING_EDGE, MAX_WORKING_EDGE), Image.Resampling.LANCZOS)
            if min(image.size) < 16:
                raise ValueError("Image aspect ratio is too extreme for analysis.")
            # Build a fresh pixel buffer, without EXIF/ICC or other original metadata.
            clean = Image.fromarray(np.asarray(image).copy())
            return InputImage(clean, original_size, hashlib.sha256(raw).hexdigest(), fmt)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ValueError("The image could not be decoded. Try another JPEG or PNG.") from exc


def to_bgr(image: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def classify_review(top_scores: Sequence[dict] | None, capture: str) -> dict:
    """Heuristics for communicating uncertainty, not a calibrated rejection model."""
    flags = []
    if not top_scores:
        return {"status": "Unavailable", "score": None, "margin": None,
                "flags": ["No classifier result. No disease inference is available."]}
    score = float(top_scores[0]["confidence"])
    margin = score - float(top_scores[1]["confidence"]) if len(top_scores) > 1 else None
    if score < 50:
        flags.append("Top score is below 50%.")
    if margin is not None and margin < 15:
        flags.append("The leading two classes differ by less than 15 percentage points.")
    if capture != "Single leaf / plain background":
        flags.append("Capture is outside or uncertain relative to PlantVillage lab conditions.")
    return {
        "status": "Review carefully" if flags else "Candidate class — verify",
        "score": round(score, 2),
        "margin": round(margin, 2) if margin is not None else None,
        "flags": flags,
    }


def mask_review(leaf: np.ndarray, raw_lesion: np.ndarray, capture: str) -> dict:
    """Show how much the classical denominator influences the lesion estimate."""
    if leaf.shape != raw_lesion.shape:
        raise ValueError("Leaf and lesion masks must share dimensions.")
    leaf_bool, raw_bool = leaf > 0, raw_lesion > 0
    total = leaf_bool.size
    leaf_px = int(leaf_bool.sum())
    raw_px = int(raw_bool.sum())
    inside_px = int((leaf_bool & raw_bool).sum())
    leaf_pct = 100 * leaf_px / total
    flags = []
    if leaf_px == 0:
        flags.append("No leaf mask detected; relative coverage is unavailable.")
    elif leaf_pct < 5:
        flags.append("Leaf mask occupies under 5% of the frame; denominator may be incomplete.")
    elif leaf_pct >= 92:
        flags.append("Leaf mask occupies at least 92% of the frame; background may be included.")
    outside_px = raw_px - inside_px
    if raw_px and outside_px / raw_px > 0.15:
        flags.append("Over 15% of detected lesion pixels lie outside the leaf mask.")
    if capture != "Single leaf / plain background":
        flags.append("Leaf-area method is not validated for this capture type.")
    return {
        "leaf_percent_of_frame": round(leaf_pct, 2),
        "raw_lesion_pixels": raw_px,
        "lesion_pixels_outside_leaf": outside_px,
        "raw_lesion_percent_of_frame": round(100 * raw_px / total, 2),
        "flags": flags,
    }


def learned_at_threshold(bgr: np.ndarray, leaf_mask: np.ndarray,
                         probability: np.ndarray, threshold: float) -> dict:
    """Rebuild only the binary mask; do not recompute model inference."""
    if probability.shape != leaf_mask.shape:
        raise ValueError("Probability and leaf mask dimensions differ.")
    raw = segmentation.mask_from_probability(probability, threshold=threshold)
    return result_from_masks(bgr, leaf_mask, raw)


def result_from_masks(bgr: np.ndarray, leaf_mask: np.ndarray, raw: np.ndarray) -> dict:
    metrics = lesion.severity_score(leaf_mask, raw)
    clipped = np.where((leaf_mask > 0) & (raw > 0), 255, 0).astype(np.uint8)
    return {
        **metrics,
        "leaf_mask": leaf_mask,
        "raw_lesion_mask": raw,
        "clipped_lesion_mask": clipped,
        "overlay_bgr": lesion.overlay(
            bgr, leaf_mask, raw, draw_outline=bool((leaf_mask > 0).mean() < 0.92)
        ),
    }


def component_inventory(mask: np.ndarray) -> tuple[list[dict], np.ndarray]:
    """Connected regions (not true lesion counts), sorted by analysis pixel area."""
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8
    )
    areas = stats[1:, cv2.CC_STAT_AREA]
    total = int(areas.sum())
    rows = []
    indexed = np.zeros(count, dtype=np.int32)
    # Sort descending with a stable label tie-break.
    order = sorted(range(1, count), key=lambda lab: (-int(stats[lab, cv2.CC_STAT_AREA]), lab))
    for rank, lab in enumerate(order, start=1):
        x, y, w, h, area = (int(v) for v in stats[lab])
        cx, cy = (round(float(v), 1) for v in centroids[lab])
        indexed[lab] = rank
        rows.append({
            "region": rank, "area_px": area,
            "share_of_detected_area_percent": round(100 * area / total, 2) if total else 0,
            "left_px": x, "top_px": y, "width_px": w, "height_px": h,
            "centroid_x_px": cx, "centroid_y_px": cy,
        })
    return rows, indexed[labels]


def numbered_regions(result: dict, rows: list[dict]) -> Image.Image:
    """Show the largest twenty detected connected regions on the existing overlay."""
    image = result["overlay_bgr"].copy()
    h, w = image.shape[:2]
    scale = max(0.45, min(h, w) / 550)
    radius = max(9, round(12 * scale))
    for row in rows[:20]:
        x, y = round(row["centroid_x_px"]), round(row["centroid_y_px"])
        x, y = max(radius, min(w - radius - 1, x)), max(radius, min(h - radius - 1, y))
        cv2.circle(image, (x, y), radius, (24, 37, 20), -1, cv2.LINE_AA)
        cv2.circle(image, (x, y), radius, (255, 255, 255), 1, cv2.LINE_AA)
        text = str(row["region"])
        font = cv2.FONT_HERSHEY_SIMPLEX
        ts, _ = cv2.getTextSize(text, font, scale, 1)
        cv2.putText(image, text, (x - ts[0] // 2, y + ts[1] // 2),
                    font, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return to_pil(image)


def probability_view(probability: np.ndarray) -> Image.Image:
    scores = np.clip(probability, 0, 1)
    coloured = cv2.applyColorMap(np.round(scores * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    return to_pil(coloured)


def png_bytes(image: Image.Image | np.ndarray) -> bytes:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def report_bundle(summary: dict, input_image: Image.Image, result: dict,
                  rows: list[dict], probability: np.ndarray | None = None) -> bytes:
    """Zip fixed filenames, exact analysis masks/parameters, and a human-readable guide."""
    regions = io.StringIO()
    fields = [
        "region", "area_px", "share_of_detected_area_percent",
        "left_px", "top_px", "width_px", "height_px", "centroid_x_px", "centroid_y_px"
    ]
    writer = csv.DictWriter(regions, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("inspection.json", json.dumps(summary, indent=2, allow_nan=False))
        bundle.writestr("regions.csv", regions.getvalue())
        bundle.writestr("input_analysis.png", png_bytes(input_image))
        bundle.writestr("overlay.png", png_bytes(to_pil(result["overlay_bgr"])))
        for key, filename in [
            ("leaf_mask", "leaf_mask.png"),
            ("raw_lesion_mask", "lesion_mask_raw.png"),
            ("clipped_lesion_mask", "lesion_mask_inside_leaf.png"),
        ]:
            bundle.writestr(filename, png_bytes(result[key]))
        if probability is not None:
            # Lossless float values, rather than pretending a visual heatmap is raw data.
            buf = io.BytesIO()
            np.save(buf, probability, allow_pickle=False)
            bundle.writestr("lesion_scores.npy", buf.getvalue())
        bundle.writestr("README.txt",
            "PlantDoc AI inspection export (research demonstration only).\n"
            "Masks use 0 = background, 255 = detected pixel. Regions are connected "
            "components of the mask inside the estimated leaf. Coordinates and areas "
            "refer to input_analysis.png, not physical units or the original resolution.\n"
            "The input digest identifies the original uploaded/sample bytes. "
            "Original metadata is not included. Softmax and per-pixel model scores "
            "are uncalibrated, not disease probabilities. Leaf area is a classical "
            "estimate, not validated on field images. Confirm findings independently.\n")
    return out.getvalue()
