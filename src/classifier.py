"""ResNet18 transfer-learning classifier for the 38 PlantVillage classes.

Design: torchvision ResNet18 pretrained on ImageNet, final layer replaced
with a 38-way head. Training freezes the backbone at first and fine-tunes
only the head (fast on CPU); ``unfreeze`` optionally trains the whole net.

A checkpoint is a plain state-dict saved with ``torch.save`` plus the class
list it was trained on. The app loads it with :func:`load_model` and returns
an honest ``None`` when no checkpoint exists — predictions are never faked.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 38
DEFAULT_IMAGE_SIZE = 128


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """ResNet18 with a fresh classification head."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Freeze everything except the final fully-connected head."""
    for name, param in model.named_parameters():
        param.requires_grad = "fc" in name
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def unfreeze_all(model: nn.Module) -> None:
    """Make all parameters trainable."""
    for param in model.parameters():
        param.requires_grad = True


def trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def predict_topk(
    model: nn.Module,
    image_tensor: torch.Tensor,
    classes: list[str],
    k: int = 3,
    device: str = "cpu",
) -> list[dict]:
    """Top-k predictions for a single pre-processed image tensor (C,H,W)."""
    model.eval()
    model.to(device)
    logits = model(image_tensor.unsqueeze(0).to(device))
    if not torch.isfinite(logits).all():
        raise ValueError("Classifier produced non-finite logits")
    probs = torch.softmax(logits, dim=1)[0]
    top_probs, top_idx = torch.topk(probs, min(k, len(classes)))
    return [
        {
            "class_name": classes[int(i)],
            "confidence": round(float(p) * 100, 2),
        }
        for p, i in zip(top_probs, top_idx)
    ]


def save_checkpoint(model: nn.Module, classes: list[str], path: Path | str) -> Path:
    """Save model weights + class list."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "classes": list(classes)},
        path,
    )
    return path


def load_checkpoint(path: Path | str, device: str = "cpu"):
    """Load a checkpoint; returns ``(model, classes)`` or ``(None, None)``.

    Returns ``(None, None)`` when the file is missing or unreadable — the
    caller must handle that gracefully instead of inventing predictions.
    """
    path = Path(path)
    if not path.exists():
        return None, None
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
        classes = list(ckpt["classes"])
        model = build_model(num_classes=len(classes), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model, classes
    except Exception:
        return None, None
