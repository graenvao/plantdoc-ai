"""Download a PlantSeg subset (real pixel lesion masks) for segmentation training.

Source: PlantSeg (Wei et al.), in-the-wild plant disease images with manually
annotated pixel-level disease masks, via the Hugging Face mirror
``LFTTim/plantseg_disease_segmentation`` of the Zenodo release
(doi:10.5281/zenodo.13293891, CC BY-NC-ND 4.0). Two of the four parquet
shards are downloaded (~860 MB) and examples are sampled per the dataset's
own ``split`` column. The two downloaded shards contain only train and
validation rows (4,951 / 778), so the held-out test set is carved disjointly
from the PlantSeg train rows that are not used for training, and validation
(model selection) stays the dataset's own validation split. No image appears
in more than one of our train/val/test folders.

Images/masks are resized to 256x256 (aspect ratio not preserved; noted in
the README) and saved under data/cache/plantseg/ (gitignored).
"""

from __future__ import annotations

import csv
import io
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "cache" / "plantseg"
SHARDS = ["train-00000-of-00004.parquet", "train-00002-of-00004.parquet"]
BASE = ("https://huggingface.co/datasets/LFTTim/"
        "plantseg_disease_segmentation/resolve/main/data/")
QUOTAS = {"train": 1600, "validation": 300, "test": 400}
SIZE = 256


def download_shards() -> list[Path]:
    paths = []
    for name in SHARDS:
        dest = OUT / name
        if not dest.exists() or dest.stat().st_size < 100_000_000:
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {name}", flush=True)
            subprocess.run(
                ["curl", "-sL", "-o", str(dest), BASE + name], check=True
            )
        print(name, dest.stat().st_size, flush=True)
        paths.append(dest)
    return paths


def main() -> int:
    rows_by_split: dict[str, list[dict]] = {k: [] for k in QUOTAS}
    for path in download_shards():
        table = pq.read_table(
            path, columns=["image", "mask", "plant", "disease", "split"]
        )
        for row in table.to_pylist():
            if row["split"] in rows_by_split:
                rows_by_split[row["split"]].append(row)
    print({k: len(v) for k, v in rows_by_split.items()}, flush=True)

    rng = random.Random(42)
    # Disjoint test carve-out from unused PlantSeg train rows (see docstring).
    train_rows = rows_by_split["train"]
    rng.shuffle(train_rows)
    rows_by_split["test"] = train_rows[QUOTAS["train"] + 800:]
    rows_by_split["train"] = train_rows[:QUOTAS["train"] + 800]
    meta = []
    for split, quota in QUOTAS.items():
        rows = rows_by_split[split]
        if split != "train":
            rng.shuffle(rows)
        saved = 0
        for row in rows:
            if saved >= quota:
                break
            mask = np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
            ratio = float((mask > 0).mean())
            if not (0.001 <= ratio <= 0.60):
                continue
            img_dir = OUT / split / "images"
            mask_dir = OUT / split / "masks"
            img_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)
            name = f"{saved:05d}"
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB") \
                .resize((SIZE, SIZE), Image.BILINEAR) \
                .save(img_dir / f"{name}.jpg", quality=90)
            Image.fromarray(((mask > 0) * 255).astype(np.uint8)) \
                .resize((SIZE, SIZE), Image.NEAREST) \
                .save(mask_dir / f"{name}.png")
            meta.append({"split": split, "file": name,
                         "plant": row["plant"], "disease": row["disease"],
                         "mask_ratio": round(ratio, 4)})
            saved += 1
        print(split, saved, flush=True)

    with open(OUT / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
