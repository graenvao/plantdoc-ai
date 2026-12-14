"""Train the U-Net lesion segmentation model on the PlantSeg subset.

Data: data/cache/plantseg/{train,validation,test} from
scripts/prepare_plantseg.py (dataset's own split column, no leakage).
Loss: BCE (pos_weight for class imbalance) + soft Dice. Best checkpoint by
validation Dice is saved to models/unet_plantseg.pth; the held-out test
split is then evaluated once, including the classical HSV baseline on the
same images. Results are written to logs/segmentation_eval.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import lesion as lesion_mod  # noqa: E402
from src import segmentation as seg  # noqa: E402

DATA = ROOT / "data" / "cache" / "plantseg"


class PlantSegDataset(Dataset):
    def __init__(self, split: str, augment: bool = False):
        self.images = sorted((DATA / split / "images").glob("*.jpg"))
        self.split = split
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img = np.asarray(Image.open(self.images[i]).convert("RGB"))
        mask = np.asarray(
            Image.open(DATA / self.split / "masks" /
                       (self.images[i].stem + ".png"))
        )
        mask = (mask > 0).astype(np.float32)
        img = cv2.resize(img, (seg.IMAGE_SIZE, seg.IMAGE_SIZE),
                         interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (seg.IMAGE_SIZE, seg.IMAGE_SIZE),
                          interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = random.randrange(4)
            if k:
                img, mask = np.rot90(img, k), np.rot90(mask, k)
            if random.random() < 0.5:  # mild brightness/contrast jitter
                a = random.uniform(0.85, 1.15)
                b = random.uniform(-12, 12)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255)
        img = (img.astype(np.float32) / 255.0 - seg.MEAN) / seg.STD
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0))


def dice_loss(logits, target):
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1 - (2 * inter + 1) / (denom + 1)).mean()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    agg = {"tp": 0, "fp": 0, "fn": 0}
    per_image_dice = []
    for x, y in loader:
        pred = (torch.sigmoid(model(x)) >= 0.5).numpy()
        tgt = y.numpy() > 0.5
        for p, t in zip(pred, tgt):
            m = seg.segmentation_metrics(p[0], t[0])
            per_image_dice.append(m["dice"])
            for k in agg:
                agg[k] += m[k]
    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    return {
        "dice_micro": 2 * tp / (2 * tp + fp + fn),
        "dice_macro": float(np.mean(per_image_dice)),
        "iou_micro": tp / (tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def classical_baseline(split: str) -> dict:
    """Classical HSV lesion rule vs the same ground-truth masks."""
    agg = {"tp": 0, "fp": 0, "fn": 0}
    per_image_dice = []
    for img_path in sorted((DATA / split / "images").glob("*.jpg")):
        bgr = cv2.imread(str(img_path))
        gt = cv2.imread(str(DATA / split / "masks" /
                            (img_path.stem + ".png")), cv2.IMREAD_GRAYSCALE)
        leaf = lesion_mod.leaf_mask(bgr)
        pred = lesion_mod.lesion_mask(bgr, leaf)
        m = seg.segmentation_metrics(pred, gt)
        per_image_dice.append(m["dice"])
        for k in agg:
            agg[k] += m[k]
    tp, fp, fn = agg["tp"], agg["fp"], agg["fn"]
    return {
        "dice_micro": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0,
        "dice_macro": float(np.mean(per_image_dice)),
        "iou_micro": tp / (tp + fp + fn) if (tp + fp + fn) else 0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--out", default="models/unet_plantseg.pth")
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)

    train_ds = PlantSegDataset("train", augment=True)
    val_ds = PlantSegDataset("validation")
    test_ds = PlantSegDataset("test")
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}",
          flush=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size)

    model = seg.UNetResNet18(pretrained=True)
    # Freeze the early encoder (stem + layer1 + layer2): ImageNet features
    # transfer well and this keeps CPU training feasible. Layer3/4 and the
    # decoder still train.
    for module in (model.stem, model.layer1, model.layer2):
        for p in module.parameters():
            p.requires_grad = False
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs)
    pos_weight = torch.tensor(4.0)

    best_val, history = -1.0, []
    out_path = ROOT / args.out
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        for module in (model.stem, model.layer1, model.layer2):
            module.eval()  # frozen encoder: keep BN statistics fixed
        total = 0.0
        for x, y in train_dl:
            opt.zero_grad()
            logits = model(x)
            loss = (F.binary_cross_entropy_with_logits(
                        logits, y, pos_weight=pos_weight)
                    + dice_loss(logits, y))
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        sched.step()
        val = evaluate(model, val_dl)
        history.append({"epoch": epoch, "train_loss": total / len(train_ds),
                        **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch} loss={total/len(train_ds):.4f} "
              f"val_dice_micro={val['dice_micro']:.4f} "
              f"val_dice_macro={val['dice_macro']:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if val["dice_micro"] > best_val:
            best_val = val["dice_micro"]
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), out_path)
            print(f"  saved best checkpoint -> {out_path}", flush=True)

    best = seg.load_checkpoint(out_path)
    test = evaluate(best, test_dl)
    classical = classical_baseline("test")
    result = {
        "dataset": "PlantSeg subset via HF LFTTim/plantseg_disease_segmentation",
        "split_sizes": {"train": len(train_ds), "validation": len(val_ds),
                        "test": len(test_ds)},
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "best_val_dice_micro": best_val,
        "test_learned_unet": test,
        "test_classical_hsv": classical,
        "history": history,
    }
    log = ROOT / "logs" / "segmentation_eval.json"
    log.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("best_val_dice_micro", "test_learned_unet",
                       "test_classical_hsv")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
