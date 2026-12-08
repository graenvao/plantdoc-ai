"""Full-test evaluation of a PlantDoc AI checkpoint.

Evaluates on ALL 10,948 leaf-grouped test images (not the 760-image
capped subset used per-epoch in train.py), so the reported accuracy
replaces the honest caveat in README.md / LINKEDIN_POST.md.

Usage:
    .venv/bin/python scripts/evaluate_full.py \
        --checkpoint models/resnet18_plantvillage_full.pth \
        --image-size 128 --batch-size 32
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train import evaluate, make_loader  # noqa: E402
from src import classifier, dataset as ds_mod  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Full-test evaluation")
    p.add_argument("--checkpoint", type=str,
                   default="models/resnet18_plantvillage_full.pth")
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", type=str,
                   default="logs/full_eval_2026-12-08.json")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    print(f"Loading checkpoint {args.checkpoint} ...", flush=True)
    model, classes = classifier.load_checkpoint(args.checkpoint)
    assert model is not None, f"could not load {args.checkpoint}"
    print(f"Checkpoint loaded: {len(classes)} classes", flush=True)

    print("Loading PlantVillage (full) ...", flush=True)
    hf_all = ds_mod.load_dataset(split="train", tiny=False)
    _, hf_test = ds_mod.split_by_column(hf_all)
    print(f"Test: {len(hf_test)} images", flush=True)

    loader = make_loader(hf_test, list(range(len(hf_test))), classes,
                         args.image_size, args.batch_size, False, 0)
    loss, acc = evaluate(model, loader, "cpu")
    elapsed = time.time() - t0
    result = {
        "checkpoint": args.checkpoint,
        "test_images": len(hf_test),
        "test_loss": round(loss, 4),
        "test_accuracy": round(acc * 100, 2),
        "correct": int(round(acc * len(hf_test))),
        "elapsed_seconds": round(elapsed, 1),
    }
    print(f"FULL TEST: loss={loss:.4f}  acc={acc * 100:.2f}%  "
          f"({result['correct']}/{len(hf_test)})  ({elapsed:.0f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
