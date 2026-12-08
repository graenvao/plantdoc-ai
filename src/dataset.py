"""Dataset helpers for PlantDoc AI.

Primary source: PlantVillage on HuggingFace, ``geraldmc/plantvillage-full``
(54,304 images, 38 classes, 256x256, leaf-grouped train/test split).
Development/debug source: ``geraldmc/plantvillage-tiny`` (small subset).

The exact class list is verified from the dataset itself and stored in
``data/classes.json`` — never hard-code it here.
"""

from __future__ import annotations

import json
from pathlib import Path

FULL_DATASET = "geraldmc/plantvillage-full"
TINY_DATASET = "geraldmc/plantvillage-tiny"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES_PATH = PROJECT_ROOT / "data" / "classes.json"


def load_classes(path: Path = CLASSES_PATH) -> list[str]:
    """Return the verified 38 PlantVillage class names (host + disease)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return list(data["classes"])


def class_info(class_name: str) -> dict[str, str]:
    """Split a PlantVillage class name into host plant and disease.

    Class names look like ``Tomato___Early_blight`` or ``Apple___healthy``.
    """
    if "___" in class_name:
        host, disease = class_name.split("___", 1)
    else:
        host, disease = class_name, ""
    return {
        "host": host.replace("_", " ").strip(),
        "disease": disease.replace("_", " ").strip(),
    }


def pretty_label(class_name: str) -> str:
    """Human-readable label, e.g. ``Tomato — Early blight``."""
    info = class_info(class_name)
    if info["disease"] in ("healthy", ""):
        return f"{info['host']} — healthy"
    return f"{info['host']} — {info['disease']}"


def load_dataset(split: str = "train", tiny: bool = False, **kwargs):
    """Load PlantVillage from HuggingFace (downloads on first use).

    ``tiny=True`` loads the small debug subset instead of the full 54k images.

    Note: both the full and tiny datasets expose a single ``"train"`` split;
    the leaf-grouped train/test assignment lives in the ``"split"`` column
    (``"train"`` / ``"test"``). Use :func:`split_by_column` to separate them.
    Labels are in the ``"class_idx"`` column (0-37, sorted class order) and
    ``"class_label"`` holds the class name string.
    """
    from datasets import load_dataset

    name = TINY_DATASET if tiny else FULL_DATASET
    return load_dataset(name, split=split, **kwargs)


def split_by_column(hf_ds):
    """Split a PlantVillage dataset by its ``"split"`` column.

    Returns ``(train_ds, test_ds)`` using the leaf-grouped assignment, so no
    leaf appears in both sets.
    """
    train = hf_ds.filter(lambda ex: ex["split"] == "train")
    test = hf_ds.filter(lambda ex: ex["split"] == "test")
    return train, test


def train_val_split(dataset, val_fraction: float = 0.15, seed: int = 42):
    """Random stratified train/val split on ``class_idx`` (fallback helper).

    Prefer :func:`split_by_column` for PlantVillage — it respects the
    leaf-grouped assignment. This is only for datasets without that column.
    """
    split = dataset.train_test_split(
        test_size=val_fraction, seed=seed, stratify_by_column="class_idx"
    )
    return split["train"], split["test"]


def save_classes(classes: list[str], path: Path = CLASSES_PATH) -> Path:
    """Write a verified class list to ``data/classes.json``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": FULL_DATASET,
        "num_classes": len(classes),
        "classes": sorted(classes),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
