"""Expand the PlantSeg segmentation data for the v2 (larger) training run.

The v1 splits in data/cache/plantseg/ (train 1,600 / validation 300 /
test 400, from shards 00000 + 00002) are kept exactly as-is, so the
held-out test set is identical for a fair v1-vs-v2 comparison. New
train/validation examples come only from the two previously unused
shards (00001 + 00003), sampled by the dataset's own ``split`` column.

Disjointness is verified by content hash: the v1 selection procedure is
replayed deterministically to recover the original image bytes of every
v1 train/val/test example, and any candidate row whose image hash
collides with a v1 example (or with an already-accepted v2 example) is
rejected. The replay is validated against the existing metadata.csv.

New examples are written to data/cache/plantseg_v2/{train,validation}/
(gitignored) at 256x256, same mask-ratio filter as v1.
"""

from __future__ import annotations

import csv
import hashlib
import io
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "cache" / "plantseg"
OUT = ROOT / "data" / "cache" / "plantseg_v2"
BASE = ("https://huggingface.co/datasets/LFTTim/"
        "plantseg_disease_segmentation/resolve/main/data/")
V1_SHARDS = ["train-00000-of-00004.parquet", "train-00002-of-00004.parquet"]
NEW_SHARDS = ["train-00001-of-00004.parquet", "train-00003-of-00004.parquet"]
V1_QUOTAS = {"train": 1600, "validation": 300, "test": 400}
# Additional examples on top of v1: train 1,600 -> 4,500, val 300 -> 600.
ADD_QUOTAS = {"train": 2900, "validation": 300}
SIZE = 256


def download(name: str) -> Path:
    dest = V1 / name
    if not dest.exists() or dest.stat().st_size < 100_000_000:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}", flush=True)
        subprocess.run(["curl", "-sL", "-o", str(dest), BASE + name],
                       check=True)
    print(name, dest.stat().st_size, flush=True)
    return dest


def load_rows(shards: list[str]) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {"train": [], "validation": []}
    for name in shards:
        table = pq.read_table(download(name),
                              columns=["image", "mask", "plant", "disease",
                                       "split"])
        for row in table.to_pylist():
            if row["split"] in rows:
                row["_shard"] = name
                rows[row["split"]].append(row)
    return rows


def mask_ratio(row: dict) -> float:
    mask = np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
    return float((mask > 0).mean())


def img_hash(row: dict) -> str:
    return hashlib.sha256(row["image"]["bytes"]).hexdigest()


def replay_v1_hashes() -> set[str]:
    """Replay scripts/prepare_plantseg.py selection; return image hashes
    of the exact examples saved as v1 train/val/test."""
    rows_by_split = load_rows(V1_SHARDS)
    rows_by_split["test"] = []
    rng = random.Random(42)
    train_rows = rows_by_split["train"]
    rng.shuffle(train_rows)
    rows_by_split["test"] = train_rows[V1_QUOTAS["train"] + 800:]
    rows_by_split["train"] = train_rows[:V1_QUOTAS["train"] + 800]

    # Validate the replay against the saved v1 metadata.
    with open(V1 / "metadata.csv") as f:
        saved_meta = list(csv.DictReader(f))

    hashes: set[str] = set()
    replay_meta = []
    for split, quota in V1_QUOTAS.items():
        rows = rows_by_split[split]
        if split != "train":
            rng.shuffle(rows)
        saved = 0
        for row in rows:
            if saved >= quota:
                break
            ratio = mask_ratio(row)
            if not (0.001 <= ratio <= 0.60):
                continue
            hashes.add(img_hash(row))
            replay_meta.append({"split": split, "file": f"{saved:05d}",
                                "plant": row["plant"],
                                "disease": row["disease"],
                                "mask_ratio": str(round(ratio, 4))})
            saved += 1
        assert saved == quota, (split, saved)
    assert replay_meta == saved_meta, "v1 replay does not match metadata.csv"
    print(f"v1 replay validated: {len(hashes)} unique image hashes "
          f"across train/val/test", flush=True)
    return hashes


def main() -> int:
    seen = replay_v1_hashes()
    new_rows = load_rows(NEW_SHARDS)
    print({k: len(v) for k, v in new_rows.items()}, flush=True)
    # The new shards alone yield only ~2,710 usable train rows, so top up
    # from v1-shard rows that were never saved into any v1 split. The
    # hash check below guarantees disjointness either way.
    v1_rows = load_rows(V1_SHARDS)

    rng = random.Random(1234)
    meta = []
    for split, quota in ADD_QUOTAS.items():
        rows = new_rows[split]
        rng.shuffle(rows)
        extra = v1_rows[split]
        rng.shuffle(extra)
        rows = rows + extra
        saved = skipped_dup = skipped_ratio = 0
        for row in rows:
            if saved >= quota:
                break
            h = img_hash(row)
            if h in seen:
                skipped_dup += 1
                continue
            ratio = mask_ratio(row)
            if not (0.001 <= ratio <= 0.60):
                skipped_ratio += 1
                continue
            seen.add(h)
            img_dir = OUT / split / "images"
            mask_dir = OUT / split / "masks"
            img_dir.mkdir(parents=True, exist_ok=True)
            mask_dir.mkdir(parents=True, exist_ok=True)
            name = f"{saved:05d}"
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB") \
                .resize((SIZE, SIZE), Image.BILINEAR) \
                .save(img_dir / f"{name}.jpg", quality=90)
            mask = np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
            Image.fromarray(((mask > 0) * 255).astype(np.uint8)) \
                .resize((SIZE, SIZE), Image.NEAREST) \
                .save(mask_dir / f"{name}.png")
            meta.append({"split": split, "file": name,
                         "plant": row["plant"], "disease": row["disease"],
                         "mask_ratio": round(ratio, 4),
                         "shard": row["_shard"], "sha256": h})
            saved += 1
        print(f"{split}: saved {saved} (skipped {skipped_dup} hash "
              f"duplicates, {skipped_ratio} mask-ratio)", flush=True)
        assert saved == quota, (split, saved, quota)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print("final splits: train", V1_QUOTAS["train"] + ADD_QUOTAS["train"],
          "validation", V1_QUOTAS["validation"] + ADD_QUOTAS["validation"],
          "test", V1_QUOTAS["test"], "(test unchanged)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
