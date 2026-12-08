"""Train the PlantDoc AI ResNet18 classifier (head-only fine-tuning).

Usage (CPU baseline, small subset — the honest starting point)::

    python scripts/train.py --tiny --max-per-class 30 --epochs 2 --image-size 128

Full training (54k images) is possible with ``--full`` but needs a GPU or a
lot of patience; see README.md. The script prints train/val loss and
validation accuracy every epoch and saves the checkpoint to ``models/``.

The tiny subset (``geraldmc/plantvillage-tiny``) is the default debug source
so a first run never downloads the full dataset.
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import classifier, dataset as ds_mod  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PlantDoc AI classifier")
    p.add_argument("--tiny", action="store_true", default=True,
                   help="use the tiny debug subset (default)")
    p.add_argument("--full", action="store_true",
                   help="use the full 54k-image dataset instead of tiny")
    p.add_argument("--max-per-class", type=int, default=30,
                   help="cap training images per class (default: 30)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="models/resnet18_plantvillage.pth")
    p.add_argument("--num-workers", type=int, default=0)
    return p.parse_args()


def subsample_per_class(hf_ds, max_per_class: int, seed: int) -> list[int]:
    """Indices with at most ``max_per_class`` examples of each label."""
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = {}
    for i, label in enumerate(hf_ds["class_idx"]):
        by_label.setdefault(int(label), []).append(i)
    picked: list[int] = []
    for label, idxs in sorted(by_label.items()):
        rng.shuffle(idxs)
        picked.extend(idxs[:max_per_class])
    rng.shuffle(picked)
    return picked


def make_loader(hf_ds, indices, classes, image_size, batch_size, shuffle, num_workers):
    tfm = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    def collate(batch):
        imgs = torch.stack([tfm(item["image"].convert("RGB")) for item in batch])
        labels = torch.tensor([int(item["class_idx"]) for item in batch])
        return imgs, labels

    subset = Subset(hf_ds, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, num_workers=num_workers)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        loss_sum += criterion(out, labels).item() * len(labels)
        correct += int((out.argmax(1) == labels).sum())
        total += len(labels)
    return loss_sum / max(total, 1), correct / max(total, 1)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = "cpu"

    tiny = not args.full
    print(f"Loading PlantVillage ({'tiny' if tiny else 'full'}) ...")
    hf_all = ds_mod.load_dataset(split="train", tiny=tiny)
    hf_train, hf_test = ds_mod.split_by_column(hf_all)
    classes = ds_mod.load_classes()
    print(f"Train: {len(hf_train)} images, test: {len(hf_test)} images, "
          f"classes: {len(classes)}")

    train_idx = subsample_per_class(hf_train, args.max_per_class, args.seed)
    print(f"Subsampled {len(train_idx)} training images "
          f"(max {args.max_per_class}/class)")

    train_loader = make_loader(hf_train, train_idx, classes, args.image_size,
                               args.batch_size, True, args.num_workers)
    # Validation: cap at 20 images/class for speed.
    val_idx = subsample_per_class(hf_test, 20, args.seed + 1)
    val_loader = make_loader(hf_test, val_idx, classes, args.image_size,
                             args.batch_size, False, args.num_workers)

    model = classifier.build_model(num_classes=len(classes), pretrained=True)
    classifier.freeze_backbone(model)
    print(f"Trainable params: {classifier.trainable_params(model):,} "
          f"(head only, backbone frozen)")

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    model.to(device)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, loss_sum, total = time.time(), 0.0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(labels)
            total += len(labels)
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch}/{args.epochs}  "
              f"train_loss={loss_sum / max(total, 1):.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc * 100:.2f}%  "
              f"({time.time() - t0:.0f}s)")

    out_path = classifier.save_checkpoint(model, classes, args.out)
    print(f"Checkpoint saved to {out_path}")


if __name__ == "__main__":
    main()
