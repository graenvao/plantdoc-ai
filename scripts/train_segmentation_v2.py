"""Train the larger (v2) U-Net lesion segmentation model on PlantSeg.

Scale-up vs v1 (scripts/train_segmentation.py), within CPU reality
(benchmarked on this VM: 128px/stem+layer1+layer2-frozen = 2.48 s per
batch of 16; 160px/stem-only-frozen = 3.61 s/batch, so 192px or
5,000 images x 14 epochs would exceed a ~2-3 h budget):

- Data: train 4,500 / validation 600 / test 400. The test set is the
  exact v1 held-out set (data/cache/plantseg/test); new train/val
  examples come from previously unused shards, hash-verified disjoint
  (scripts/prepare_plantseg_v2.py).
- 160x160 input (v1: 128), only the stem frozen (v1: stem+layer1+layer2),
  encoder LR 1.5e-4 / decoder LR 6e-4, AdamW + cosine, batch 16,
  max 12 epochs, early stopping (patience 4) on validation Dice.
- Loss: BCE (pos_weight 2) + Tversky (alpha 0.6 FP / beta 0.4 FN) to
  counter v1's over-segmentation (precision 0.533, recall 0.772).
- Augmentation: flips, 90-degree rotations, random scale/crop,
  colour jitter (brightness/contrast/HSV).
- Decision threshold tuned on validation only; test reported at 0.5 and
  at the val-tuned threshold, with and without flip TTA.

Best checkpoint -> models/unet_plantseg_v2.pth (v1 checkpoint untouched).
Results -> logs/segmentation_eval_v2.json.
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

from src import segmentation as seg  # noqa: E402

V1 = ROOT / "data" / "cache" / "plantseg"
V2 = ROOT / "data" / "cache" / "plantseg_v2"
IMAGE_SIZE = 160


def split_dirs(split: str) -> list[Path]:
    dirs = [V1 / split]
    if split != "test":
        dirs.append(V2 / split)
    return dirs


class PlantSegDataset(Dataset):
    """Preloaded (RAM) images/masks resized to IMAGE_SIZE."""

    def __init__(self, split: str, augment: bool = False):
        self.augment = augment
        self.images: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        for d in split_dirs(split):
            for img_path in sorted((d / "images").glob("*.jpg")):
                img = np.asarray(Image.open(img_path).convert("RGB"))
                mask = np.asarray(Image.open(
                    d / "masks" / (img_path.stem + ".png")))
                self.images.append(cv2.resize(
                    img, (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=cv2.INTER_AREA))
                self.masks.append(cv2.resize(
                    (mask > 0).astype(np.uint8), (IMAGE_SIZE, IMAGE_SIZE),
                    interpolation=cv2.INTER_NEAREST))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        img, mask = self.images[i], self.masks[i]
        if self.augment:
            if random.random() < 0.5:  # random scale/crop
                s = random.uniform(0.75, 1.0)
                c = int(IMAGE_SIZE * s)
                y = random.randrange(IMAGE_SIZE - c + 1)
                x = random.randrange(IMAGE_SIZE - c + 1)
                img = cv2.resize(img[y:y + c, x:x + c],
                                 (IMAGE_SIZE, IMAGE_SIZE),
                                 interpolation=cv2.INTER_LINEAR)
                mask = cv2.resize(mask[y:y + c, x:x + c],
                                  (IMAGE_SIZE, IMAGE_SIZE),
                                  interpolation=cv2.INTER_NEAREST)
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = random.randrange(4)
            if k:
                img, mask = np.rot90(img, k), np.rot90(mask, k)
            if random.random() < 0.8:  # colour jitter
                a = random.uniform(0.8, 1.25)
                b = random.uniform(-18, 18)
                img = np.clip(img.astype(np.float32) * a + b, 0, 255)
                hsv = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2HSV)
                hsv = hsv.astype(np.float32)
                hsv[..., 0] = (hsv[..., 0] + random.uniform(-8, 8)) % 180
                hsv[..., 1] = np.clip(
                    hsv[..., 1] * random.uniform(0.8, 1.25), 0, 255)
                hsv[..., 2] = np.clip(
                    hsv[..., 2] * random.uniform(0.85, 1.15), 0, 255)
                img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        img = (img.astype(np.float32) / 255.0 - seg.MEAN) / seg.STD
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(
                    np.ascontiguousarray(mask.astype(np.float32))
                ).unsqueeze(0))


def tversky_loss(logits, target, alpha=0.6, beta=0.4):
    prob = torch.sigmoid(logits)
    dims = (1, 2, 3)
    tp = (prob * target).sum(dims)
    fp = (prob * (1 - target)).sum(dims)
    fn = ((1 - prob) * target).sum(dims)
    return (1 - (tp + 1) / (tp + alpha * fp + beta * fn + 1)).mean()


@torch.no_grad()
def predict_probs(model, loader, tta: bool = False) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, targets = [], []
    for x, y in loader:
        p = torch.sigmoid(model(x))
        if tta:
            p = (p + torch.flip(torch.sigmoid(model(torch.flip(x, [3]))), [3])
                 + torch.flip(torch.sigmoid(model(torch.flip(x, [2]))), [2])
                 ) / 3.0
        probs.append(p[:, 0].numpy())
        targets.append(y[:, 0].numpy())
    return np.concatenate(probs), np.concatenate(targets)


def metrics_at(probs: np.ndarray, targets: np.ndarray,
               threshold: float) -> dict:
    pred = probs >= threshold
    tgt = targets > 0.5
    tp = int(np.count_nonzero(pred & tgt))
    fp = int(np.count_nonzero(pred & ~tgt))
    fn = int(np.count_nonzero(~pred & tgt))
    per_image = []
    for p, t in zip(pred, tgt):
        per_image.append(seg.segmentation_metrics(p, t)["dice"])
    return {
        "threshold": threshold,
        "dice_micro": 2 * tp / (2 * tp + fp + fn),
        "dice_macro": float(np.mean(per_image)),
        "iou_micro": tp / (tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default="models/unet_plantseg_v2.pth")
    ap.add_argument("--resume", default=None,
                    help="checkpoint to resume weights from (e.g. after a "
                         "runtime restart killed training mid-run)")
    ap.add_argument("--start-epoch", type=int, default=1)
    ap.add_argument("--best-val", type=float, default=-1.0,
                    help="best val Dice so far when resuming")
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training; threshold/TTA/test from --out")
    args = ap.parse_args()

    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.set_num_threads(4)

    t0 = time.time()
    train_ds = PlantSegDataset("train", augment=True)
    val_ds = PlantSegDataset("validation")
    test_ds = PlantSegDataset("test")
    print(f"train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
          f"(preload {time.time() - t0:.0f}s)", flush=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size)

    model = seg.UNetResNet18(pretrained=True)
    if args.resume:
        ckpt = torch.load(ROOT / args.resume, map_location="cpu",
                          weights_only=True)
        model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt
                              else ckpt)
        print(f"resumed weights from {args.resume} at epoch "
              f"{args.start_epoch}", flush=True)
    for p in model.stem.parameters():  # only the stem stays frozen
        p.requires_grad = False
    encoder = [p for m in (model.layer1, model.layer2, model.layer3,
                           model.layer4) for p in m.parameters()]
    decoder = [p for m in (model.dec4, model.dec3, model.dec2, model.dec1,
                           model.head) for p in m.parameters()]
    opt = torch.optim.AdamW(
        [{"params": encoder, "lr": 1.5e-4},
         {"params": decoder, "lr": 6e-4}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for _ in range(args.start_epoch - 1):  # fast-forward cosine schedule
        sched.step()
    pos_weight = torch.tensor(2.0)

    out_path = ROOT / args.out
    best_val = args.best_val
    best_epoch = args.start_epoch - 1 if args.resume else 0
    stale, history = 0, []
    epoch_range = [] if args.eval_only else range(args.start_epoch,
                                                  args.epochs + 1)
    for epoch in epoch_range:
        t0 = time.time()
        model.train()
        model.stem.eval()  # frozen stem: keep BN statistics fixed
        total = 0.0
        for x, y in train_dl:
            opt.zero_grad()
            logits = model(x)
            loss = (F.binary_cross_entropy_with_logits(
                        logits, y, pos_weight=pos_weight)
                    + tversky_loss(logits, y))
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        sched.step()
        val_probs, val_targets = predict_probs(model, val_dl)
        val = metrics_at(val_probs, val_targets, 0.5)
        history.append({"epoch": epoch, "train_loss": total / len(train_ds),
                        "seconds": round(time.time() - t0, 1),
                        **{f"val_{k}": v for k, v in val.items()}})
        print(f"epoch {epoch} loss={total / len(train_ds):.4f} "
              f"val_dice_micro={val['dice_micro']:.4f} "
              f"val_dice_macro={val['dice_macro']:.4f} "
              f"val_P={val['precision']:.3f} val_R={val['recall']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if val["dice_micro"] > best_val:
            best_val, best_epoch, stale = val["dice_micro"], epoch, 0
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(),
                        "image_size": IMAGE_SIZE, "threshold": 0.5,
                        "version": "v2"}, out_path)
            print(f"  saved best checkpoint -> {out_path}", flush=True)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"early stop: no val improvement for {stale} epochs",
                      flush=True)
                break

    # Threshold + TTA selection on validation only.
    best = seg.load_checkpoint(out_path)
    val_probs, val_targets = predict_probs(best, val_dl)
    val_probs_tta, _ = predict_probs(best, val_dl, tta=True)
    thresholds = [round(0.30 + 0.05 * i, 2) for i in range(9)]
    sweep = {str(t): metrics_at(val_probs, val_targets, t)["dice_micro"]
             for t in thresholds}
    sweep_tta = {str(t): metrics_at(val_probs_tta, val_targets, t)["dice_micro"]
                 for t in thresholds}
    tuned = max(sweep, key=sweep.get)
    tuned_tta = max(sweep_tta, key=sweep_tta.get)
    use_tta = sweep_tta[tuned_tta] > sweep[tuned]
    chosen_threshold = float(tuned_tta if use_tta else tuned)
    print(f"val threshold sweep {sweep}\nval TTA sweep {sweep_tta}\n"
          f"chosen threshold={chosen_threshold} use_tta={use_tta}",
          flush=True)

    # Persist chosen inference settings in the checkpoint.
    ckpt = torch.load(out_path, map_location="cpu", weights_only=True)
    ckpt["threshold"] = chosen_threshold
    ckpt["tta"] = bool(use_tta)
    torch.save(ckpt, out_path)

    test_probs, test_targets = predict_probs(best, test_dl)
    test_probs_tta, _ = predict_probs(best, test_dl, tta=True)
    result = {
        "dataset": "PlantSeg via HF LFTTim/plantseg_disease_segmentation; "
                   "test set identical to v1, train/val expanded from "
                   "unused shards (hash-verified disjoint)",
        "split_sizes": {"train": len(train_ds), "validation": len(val_ds),
                        "test": len(test_ds)},
        "config": {"image_size": IMAGE_SIZE, "batch_size": args.batch_size,
                   "max_epochs": args.epochs, "best_epoch": best_epoch,
                   "frozen": "stem only", "encoder_lr": 1.5e-4,
                   "decoder_lr": 6e-4,
                   "loss": "BCE pos_weight 2 + Tversky alpha0.6/beta0.4",
                   "resumed_from_epoch": args.start_epoch
                   if args.resume else None,
                   "note": "runtime restart killed epoch 8; resumed from "
                           "epoch-7 best checkpoint with fresh optimizer "
                           "and fast-forwarded cosine LR" if args.resume
                   else None},
        "best_val_dice_micro_at_0.5": best_val,
        "val_threshold_sweep_dice": sweep,
        "val_threshold_sweep_dice_tta": sweep_tta,
        "chosen_threshold": chosen_threshold,
        "use_tta": bool(use_tta),
        "val_at_0.5": metrics_at(val_probs, val_targets, 0.5),
        "val_at_chosen": metrics_at(
            val_probs_tta if use_tta else val_probs, val_targets,
            chosen_threshold),
        "test_at_0.5_no_tta": metrics_at(test_probs, test_targets, 0.5),
        "test_at_0.5_tta": metrics_at(test_probs_tta, test_targets, 0.5),
        "test_at_chosen_no_tta": metrics_at(test_probs, test_targets,
                                            chosen_threshold),
        "test_at_chosen_tta": metrics_at(test_probs_tta, test_targets,
                                         chosen_threshold),
        "v1_baseline_test_at_0.5": {
            "dice_micro": 0.6309, "iou_micro": 0.4608,
            "precision": 0.5332, "recall": 0.7724},
        "history": history,
    }
    log = ROOT / "logs" / "segmentation_eval_v2.json"
    log.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in (
        "best_val_dice_micro_at_0.5", "chosen_threshold", "use_tta",
        "test_at_0.5_no_tta", "test_at_0.5_tta", "test_at_chosen_no_tta",
        "test_at_chosen_tta")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
