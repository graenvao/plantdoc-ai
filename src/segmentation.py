"""Learned lesion segmentation: U-Net with a ResNet18 encoder.

Trained on PlantSeg (in-the-wild plant disease images with manually
annotated pixel-level disease masks; see scripts/prepare_plantseg.py).
This replaces the classical colour rule in ``src/lesion.py`` as the primary
severity source when a checkpoint is present; the classical pipeline stays
as a comparison and as the leaf-area denominator / fallback.

Severity definition is unchanged:
    severity (%) = 100 * lesion_pixels / leaf_pixels
where lesion_pixels now comes from the learned mask (intersected with the
leaf mask) instead of an HSV threshold.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

from src import lesion as lesion_mod

# v1 trains/infers at 128x128, v2 at 160x160 (stored in its checkpoint);
# the probability map is upscaled back to the uploaded image size.
IMAGE_SIZE = 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class _DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                          align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNetResNet18(nn.Module):
    """U-Net decoder on a (optionally ImageNet-pretrained) ResNet18 encoder."""

    def __init__(self, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        enc = models.resnet18(weights=weights)
        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)   # /2, 64ch
        self.pool = enc.maxpool                                   # /4
        self.layer1 = enc.layer1                                  # /4, 64
        self.layer2 = enc.layer2                                  # /8, 128
        self.layer3 = enc.layer3                                  # /16, 256
        self.layer4 = enc.layer4                                  # /32, 512
        self.dec4 = _DecoderBlock(512, 256, 256)
        self.dec3 = _DecoderBlock(256, 128, 128)
        self.dec2 = _DecoderBlock(128, 64, 64)
        self.dec1 = _DecoderBlock(64, 64, 64)
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        d = self.dec4(s4, s3)
        d = self.dec3(d, s2)
        d = self.dec2(d, s1)
        d = self.dec1(d, s0)
        logits = self.head(d)
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear",
                             align_corners=False)


def load_checkpoint(path: str | Path) -> nn.Module | None:
    """Load the segmentation checkpoint, or None if it does not exist.

    Plain state-dict checkpoints (v1) default to 128x128 / threshold 0.5 /
    no TTA; dict checkpoints (v2) carry their own inference settings,
    exposed as ``model.image_size`` / ``model.threshold`` / ``model.tta``.
    """
    path = Path(path)
    if not path.exists():
        return None
    model = UNetResNet18(pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.image_size = IMAGE_SIZE
    model.threshold = 0.5
    model.tta = False
    if isinstance(state, dict) and "state_dict" in state:
        model.image_size = int(state.get("image_size", IMAGE_SIZE))
        model.threshold = float(state.get("threshold", 0.5))
        model.tta = bool(state.get("tta", False))
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


def preprocess(pil_image: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    arr = np.asarray(
        pil_image.convert("RGB").resize((size, size), Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)


@torch.no_grad()
def predict_probability(model: nn.Module, pil_image: Image.Image) -> np.ndarray:
    """Lesion probability map at the original image resolution (float 0-1)."""
    x = preprocess(pil_image, size=getattr(model, "image_size", IMAGE_SIZE))
    prob = torch.sigmoid(model(x))
    if getattr(model, "tta", False):  # flip test-time augmentation
        prob = (prob
                + torch.flip(torch.sigmoid(model(torch.flip(x, [3]))), [3])
                + torch.flip(torch.sigmoid(model(torch.flip(x, [2]))), [2])
                ) / 3.0
    prob = prob[0, 0].numpy()
    w, h = pil_image.size
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def clean_mask(mask: np.ndarray, min_area: int = 20) -> np.ndarray:
    """Drop tiny specks (< min_area px) from a binary 0/255 mask."""
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), 8
    )
    # Index once by component label; avoids scanning the whole image for
    # every small speck in noisy, high-resolution inputs.
    keep = (stats[:, cv2.CC_STAT_AREA] >= min_area).astype(np.uint8) * 255
    keep[0] = 0
    return keep[labels].astype(mask.dtype, copy=False)


def mask_from_probability(
    prob: np.ndarray, threshold: float = 0.5, min_area: int = 20
) -> np.ndarray:
    if not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Probability map must contain finite values in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    return clean_mask(np.where(prob >= threshold, 255, 0).astype(np.uint8),
                      min_area=min_area)


def segmentation_metrics(pred: np.ndarray, target: np.ndarray) -> dict:
    """Dice / IoU / precision / recall for binary 0/255 (or bool) masks."""
    if pred.shape != target.shape:
        raise ValueError("Prediction and target masks must have the same shape")
    p, t = pred > 0, target > 0
    tp = int(np.count_nonzero(p & t))
    fp = int(np.count_nonzero(p & ~t))
    fn = int(np.count_nonzero(~p & t))
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
        "tp": tp, "fp": fp, "fn": fn,
    }


def analyse_learned(model: nn.Module, image_bgr: np.ndarray,
                    threshold: float | None = None) -> dict:
    """Learned lesion mask + severity for one BGR image.

    Leaf area still comes from the classical leaf mask (PlantVillage-style
    photos); the lesion area comes from the U-Net. Also reports the lesion
    share of the whole image, which needs no leaf mask.
    """
    if threshold is None:  # checkpoint's val-tuned threshold (v2) or 0.5
        threshold = getattr(model, "threshold", 0.5)
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    prob = predict_probability(model, pil)
    lesion = mask_from_probability(prob, threshold=threshold)
    leaf = lesion_mod.leaf_mask(image_bgr)
    metrics = lesion_mod.severity_score(leaf, lesion)
    # On field photos the classical leaf mask often covers the whole frame;
    # drawing that as an "outline" is just a border, so skip it then.
    draw_outline = (leaf > 0).mean() < 0.92
    return {
        **metrics,
        "lesion_percent_of_image": round(
            100.0 * np.count_nonzero(lesion) / lesion.size, 2
        ),
        "probability": prob,
        "leaf_mask": leaf,
        "lesion_mask": lesion,
        "overlay_bgr": lesion_mod.overlay(
            image_bgr, leaf, lesion, draw_outline=draw_outline),
    }
