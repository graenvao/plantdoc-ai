# PlantDoc AI 🌿

**Plant leaf disease detection + lesion segmentation + severity scoring**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://graenvao-plantdoc-ai.streamlit.app/)

## Live Demo

Try it here: **https://graenvao-plantdoc-ai.streamlit.app/**

Upload a photo of a leaf and PlantDoc AI predicts the disease (38 PlantVillage
classes), segments the diseased lesion area, scores severity as a percentage
of leaf area, and shows general management information — including organic /
low-input options.

> Built as a portfolio project by a 2nd-year Bioengineering student at
> Dalian University of Technology (DUT). A level-up from single-task
> segmentation projects: this one is **multi-task** — classification **and**
> segmentation — with quantitative severity scoring.

---

## Leaf Inspection Studio

The live application is an interactive research workbench rather than an
automatic diagnosis: select a bundled PlantVillage example or upload your own
JPEG/PNG, state the image capture conditions, and choose **Analyze specimen**.
The classifier and U-Net use the existing checksum-verified release checkpoints;
this interface revision does not retrain either model or claim improved model
accuracy.

- **Class candidates:** top-three scores, top-two margin, sample-label
  comparison, and transparent heuristic warnings. Softmax scores are not
  calibrated probabilities and the vocabulary is closed to 38 classes.
- **Pixel evidence:** matching input and selected image layer, raw predicted
  mask, leaf-intersected mask, estimated leaf mask, numbered connected regions,
  and, when a U-Net is available, the lossless-source pixel score map. Move the
  threshold to rebuild the binary mask without rerunning model inference.
- **Separate denominators:** estimated leaf-relative lesion coverage, raw
  lesion share of the entire frame, leaf-mask coverage, and detected pixels
  rejected by the leaf mask. Capture type and mask geometry trigger heuristic
  warnings; a warning-free result is not a validated diagnosis.
- **Region inventory:** connected mask components sorted by area; positions and
  areas are in analysis pixels, not physical units or a count of true lesions.
- **Portable inspection bundle:** exact binary masks, RGB input used for analysis,
  overlay, connected-component CSV, JSON parameters, original input SHA-256,
  checkpoint SHA-256, and a lossless NPY score array when available.
- **Evidence and reference tabs:** original evaluation logs and explicit
  disclosure of validation-pool exposure, duplicate overlap, and domain shift.
  These are existing benchmark results, not newly measured accuracy.
- **Offline mode:** choose HSV baseline only to skip model retrieval and
  classification. In full mode the app falls back honestly to verified v1
  U-Net or classical HSV if a checkpoint cannot be loaded.

Uploads are limited to 15 MB and 25 million decoded pixels; analysis inputs
above 1,200 pixels on their longest edge are downsampled. Both image dimensions
are shown and exports refer to the analysis dimensions. The upload buffer and
inference results stay in the active Streamlit session, rather than a shared
data cache; no external inference service is used. A hosted Streamlit server
still receives uploads as part of normal application operation. Do not upload
sensitive photos to the public research demo.

## What it does

### 1. 🔍 Disease classification
A ResNet18 transfer-learning classifier (torchvision, pretrained on ImageNet)
predicts one of **38 PlantVillage classes** (host plant + disease, e.g.
`Tomato___Early_blight`) and shows the top-3 predictions with confidence.

### 2. 🩺 Lesion segmentation & severity
A **learned U-Net** (ResNet18 encoder, ImageNet-pretrained) trained on
[PlantSeg](https://doi.org/10.5281/zenodo.13293891) in-the-wild images with
manually annotated pixel-level disease masks predicts the lesion mask.
Severity is reported as

> **severity (%) = 100 × lesion pixels / leaf pixels**

with an overlay image (red = lesion, green = leaf outline) and a severity
band: Negligible / Mild / Moderate / Severe / Very severe. Leaf area still
comes from the classical leaf mask, and the old HSV colour-rule result is
shown underneath for comparison (and used alone if the segmentation
checkpoint `models/unet_plantseg.pth` is missing).

### 3. 💊 Treatment information
For the predicted disease: a short description, likely cause, and general
management notes, including organic / low-input options where applicable.
**Informational only — not agronomic advice.** Confirm any diagnosis with a
local agricultural extension service or plant clinic.

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/abdallahalzubaidi/plantvillage-dataset)
(Mohanty, Hughes & Salathé, 2016), via HuggingFace
[`geraldmc/plantvillage-full`](https://huggingface.co/datasets/geraldmc/plantvillage-full):
**54,304 images, 38 classes, 256×256**, with a leaf-grouped train/test split.
Development uses the small debug subset
[`geraldmc/plantvillage-tiny`](https://huggingface.co/datasets/geraldmc/plantvillage-tiny)
so a first run never downloads the full dataset. The exact class list is
verified from the dataset and stored in `data/classes.json`.

> Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning
> for Image-Based Plant Disease Detection.* Frontiers in Plant Science, 7, 1419.

Verified from the dataset itself (2026-12-08): the tiny subset holds
1,900 images covering all **38 classes** (train 1,524 / test 376 by the
leaf-grouped `split` column); the full dataset confirms **54,304 rows**
via streaming metadata, same schema, 256×256 RGB images. Class names are
stored in `data/classes.json`.

## Verified baseline results

Lesion pipeline measured on three real PlantVillage samples (256×256):

| Sample | Leaf area | Lesion area | Severity | Band |
| --- | --- | --- | --- | --- |
| Tomato, healthy | 19,178 px (29.3%) | 0 px | 0.00% | Negligible |
| Apple, apple scab | 25,242 px (38.5%) | 16 px | 0.06% | Negligible |
| Tomato, early blight | 23,023 px (35.1%) | 168 px | 0.73% | Negligible |

The ranking is correct (healthy 0 < scab < early blight), but the absolute
numbers **under-detect**: the visible lesion area is larger than the
classical colour rule reports. That gap is what the learned model below
closes.

### Classifier baseline (trained 2026-12-08, CPU-only VM)

Quick baseline on the tiny subset — ResNet18, head-only fine-tuning
(19,494 trainable params), 128×128, 2 epochs, max 30 images/class
(1,140 train images), validated on the 376-image leaf-grouped test set:

| Epoch | Train loss | Val loss | Val accuracy |
| --- | --- | --- | --- |
| 1 | 2.9060 | 1.9113 | 55.85% |
| 2 | 1.4710 | 1.3135 | **70.21%** |

Checkpoint: `models/resnet18_plantvillage.pth` (43 MB). Random guessing would
be ~2.6% (38 classes), so 70% after 2 epochs is a working baseline — but it
is still weak: on the three sample photos the top-1 prediction was right for
healthy tomato (68.8%) and apple scab (17.6%, low confidence), and wrong for
early blight (predicted Target Spot 11.2%, true class 3rd at 10.0%). Full
training on all 54,304 images is the real model; see `scripts/train.py --help`.

### Full training (2026-12-08, CPU-only VM)

True full training — ResNet18, head-only fine-tuning (19,494 trainable
params), 128×128, 3 epochs, batch 32, lr 1e-3, no per-class cap
(`--full --max-per-class 100000`):

```bash
python scripts/train.py --full --max-per-class 100000 --epochs 3 \
  --image-size 128 --batch-size 32 --lr 1e-3 \
  --out models/resnet18_plantvillage_full.pth
```

Train pool **43,356** images, test pool **10,948** images (leaf-grouped
split), 38 classes. Note: per-epoch validation is evaluated on a capped
subset of the test pool — max 20 images/class, i.e. **760 images** — as
coded in `scripts/train.py`, not on all 10,948 test images.

| Epoch | Train loss | Val loss | Val accuracy |
| --- | --- | --- | --- |
| 1 | 0.6140 | 0.4202 | 87.11% |
| 2 | 0.2921 | 0.3535 | 89.61% |
| 3 | 0.2522 | 0.3200 | **89.87%** |

Checkpoint: `models/resnet18_plantvillage_full.pth` (43 MB). Epoch times
~1,292 s / 1,193 s / 1,203 s on this 4-CPU VM. Sample predictions with the
full model (same 3 photos, same preprocessing as the app):

| Sample | True label | Top-1 | Confidence | Top-3 |
| --- | --- | --- | --- | --- |
| Tomato, healthy | Tomato healthy | Tomato healthy ✓ | 99.93% | Target Spot 0.06%, Spider mites 0.01% |
| Apple, apple scab | Apple scab | Apple scab ✓ | 53.38% | Bacterial spot 20.92%, Black rot 13.52% |
| Tomato, early blight | Early blight | Early blight ✓ | 80.02% | Target Spot 7.11%, Spider mites 5.50% |

All three samples are now correct (the tiny baseline got 2/3, missing early
blight). The full checkpoint is **wired into the app** — `app.py` loads
`models/resnet18_plantvillage_full.pth` (switched 2026-12-08; the baseline
checkpoint `models/resnet18_plantvillage.pth` is kept untouched).
Full run log: `logs/full_training_2026-12-08.log` (the first attempt was
killed mid-epoch-2 by a service restart and re-run from scratch with the
same command; epoch 1 reproduced identically at 87.11%).

### Full-test evaluation (2026-12-08)

The 89.87% above was measured on a capped per-epoch validation subset
(760 images). A full evaluation of the same checkpoint on **all 10,948
leaf-grouped test images** (`scripts/evaluate_full.py`, 595 s on CPU)
gives **92.14% accuracy (10,087 / 10,948 correct), test loss 0.2438** —
so the headline number is a full-test-pool result, not a subset estimate. Important qualification: a capped 760-image subset of this same test pool was monitored every training epoch, so 92.14% is an internal benchmark with prior test exposure, not an untouched independent-generalisation estimate. Field-photo performance has not been established.
Result saved in `logs/full_eval_2026-12-08.json`.

### Learned lesion segmentation (U-Net on PlantSeg, 2026-12-14)

PlantVillage has no lesion masks, so the segmentation model is trained on
**PlantSeg** (Wei et al., *PlantSeg: A Large-Scale In-the-wild Dataset for
Plant Disease Segmentation*, arXiv:2409.04038; Zenodo
doi:10.5281/zenodo.13293891, CC BY-NC-ND 4.0) via the Hugging Face mirror
`LFTTim/plantseg_disease_segmentation`. Two parquet shards were downloaded
and sampled by the dataset's own split column: **train 1,600 / validation
300**. Those shards contain no test rows, so the held-out test set (**400**
images) was carved from unused PlantSeg train rows. Later duplicate checking found known duplicate-image overlap between splits (see v2 note), so this is not a fully image-disjoint test set. Images/masks are stored at 256×256 and the
model trains/infers at 128×128 (CPU-feasible; probability map upscaled for
the overlay).

Model: U-Net decoder on an ImageNet-pretrained ResNet18 encoder (stem +
layer1 + layer2 frozen), BCE (pos_weight 4) + soft-Dice loss, AdamW
lr 5e-4 cosine, batch 16, 10 epochs, flip/rotate/brightness augmentation.
Best checkpoint by validation Dice (micro **0.618**, macro 0.549):
`models/unet_plantseg.pth` (55 MB, gitignored like the classifier). The app
is the v1 fallback checkpoint, hosted as the `v1.1` GitHub Release asset
(`unet_plantseg.pth`); the app now downloads the v2 asset first (below)
and only uses v1 if that fails.

Held-out test results (400 images, threshold 0.5, micro-averaged pixels):

| Method | Dice | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| **U-Net v1 (learned)** | **0.631** | **0.461** | 0.533 | **0.772** |
| Classical HSV rule | 0.159 | 0.086 | 0.306 | 0.107 |

Per-image (macro) Dice: U-Net 0.557 vs classical 0.124. The classical rule
misses ~89% of lesion pixels (recall 0.107) — exactly the under-detection
seen in the baseline table above. The v1 U-Net over-segments somewhat
(precision 0.533), so severity from it is best read as an upper-ish
estimate. Full log: `logs/segmentation_eval.json`; overlay QA panels in
`logs/qa_overlays/`.

### Larger training run (v2, 2026-12-14)

Train/validation were expanded from the two previously unused PlantSeg
shards (plus never-saved rows from the v1 shards), with content-hash
verification that no new image duplicates any v1 train/val/test image:
**train 4,500 / validation 600 / test 400 — the test set is identical to
v1**, so the comparison below is on the same held-out images. (Honest
note: PlantSeg contains duplicate rows; 5 of the 400 test images also
appear in the v1 train split and 1 in validation. The effect on v1 and v2 need not be equal and its magnitude is unknown; absolute numbers may be optimistic.)

Config, chosen from measured epoch times on this CPU VM (128px v1-style
= 2.48 s/batch of 16; 160px with only the stem frozen = 3.61 s/batch;
192px would not fit a ~2–3 h budget): 160×160 input, only the stem
frozen, encoder LR 1.5e-4 / decoder LR 6e-4, BCE (pos_weight 2) +
Tversky (α 0.6 FP / β 0.4 FN) against v1's over-segmentation, stronger
augmentation (scale/crop, colour jitter), batch 16, max 12 epochs with
early stopping. Runtime restarts killed training during epoch 8 and
again during epoch 9 (after a resume); the run was finalised on the
epoch-7 best checkpoint (validation Dice had plateaued at 0.687–0.692
over epochs 5–8, ~990 s/epoch). Decision threshold and flip-TTA were
selected on validation only (best: threshold 0.55 + TTA, val Dice
0.707 vs 0.692 at 0.5 without TTA) and are stored in the checkpoint
`models/unet_plantseg_v2.pth`, hosted as the `v1.2` GitHub Release
asset. The app downloads v2 on first run, falls back to the v1 (`v1.1`)
asset, then to the classical pipeline with an honest notice.

Same 400-image held-out test set, micro-averaged pixels:

| Method | Dice | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| U-Net v1 (thr 0.5) | 0.631 | 0.461 | 0.533 | 0.772 |
| **U-Net v2 (thr 0.5)** | **0.678** | **0.512** | **0.638** | 0.723 |
| U-Net v2 (thr 0.55, val-tuned) | 0.679 | 0.514 | 0.661 | 0.698 |
| **U-Net v2 (thr 0.55 + flip TTA, app default)** | **0.687** | **0.523** | **0.680** | 0.694 |
| Classical HSV rule | 0.159 | 0.086 | 0.306 | 0.107 |

Per-image (macro) Dice for the app configuration (thr 0.55 + TTA) is 0.598 vs v1 0.557. Precision improved markedly (0.533 → 0.680 for the app configuration) at some recall cost. Aggregate predicted lesion area is close to reference area, but per-image severity/coverage has not been independently validated because the leaf-area denominator is classical and unbenchmarked. Full log:
`logs/segmentation_eval_v2.json`; overlay QA panels in
`logs/qa_overlays_v2/`. Remaining limits: 160px input, 8 of 12 planned
epochs, CPU-only training; a GPU run at 256px on the full PlantSeg set
would likely push Dice higher.

Reproduce:

```bash
python scripts/prepare_plantseg.py       # v1 subset (test set source)
python scripts/train_segmentation.py     # v1 train + evaluate
python scripts/prepare_plantseg_v2.py    # expand train/val, hash-verified
python scripts/train_segmentation_v2.py  # v2 train + threshold/TTA + test
```

Domain shift, honestly: the classifier is trained on PlantVillage lab
photos, the segmentation model on PlantSeg field photos. On a PlantVillage
upload the U-Net still finds lesion-like regions, but its Dice was measured
on PlantSeg-style images, not PlantVillage. The leaf-area denominator also
still comes from the classical leaf mask, which is unreliable on field
photos; the app therefore also shows lesion share of the whole image.

## Project structure

```text
plantdoc-ai/
├── app.py                    # Inspectable Streamlit workbench
├── requirements.txt
├── README.md
├── data/
│   └── classes.json          # verified 38 class names
├── models/
│   └── resnet18_plantvillage.pth   # trained checkpoint (after training)
├── src/
│   ├── __init__.py
│   ├── dataset.py            # HF loading, class list, split helpers
│   ├── classifier.py         # ResNet18 transfer learning, predict/load
│   ├── lesion.py             # leaf + lesion masks, severity, overlay
│   ├── segmentation.py       # U-Net lesion segmentation (PlantSeg)
│   ├── workbench.py          # bounded inputs, mask audit, region and evidence export
│   ├── model_store.py        # bounded, hash-verified release retrieval
│   └── treatments.py         # disease info incl. organic options
├── scripts/
│   ├── train.py              # classifier CPU training (head-only fine-tune)
│   ├── prepare_plantseg.py   # download/sample PlantSeg mask subset
│   ├── train_segmentation.py # U-Net v1 training + held-out evaluation
│   ├── prepare_plantseg_v2.py # expand train/val (hash-verified disjoint)
│   └── train_segmentation_v2.py # U-Net v2 larger run + threshold/TTA
└── tests/
    ├── test_lesion.py        # pytest: severity math + masks (synthetic images)
    └── test_segmentation.py  # pytest: metrics, mask cleanup, U-Net shape
```

## Setup & running locally

### Prerequisites
- Python 3.10+
- `pip`

### 1. Clone and install

```bash
git clone https://github.com/graenvao/plantdoc-ai.git
cd plantdoc-ai
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. (Optional) Train the classifier

```bash
# Quick CPU baseline on the tiny subset (a few minutes)
python scripts/train.py --tiny --max-per-class 30 --epochs 2 --image-size 128

# Full training on all 54,304 images (~1 hour on this CPU VM)
python scripts/train.py --full --max-per-class 100000 --epochs 3 \
  --image-size 128 --batch-size 32 --lr 1e-3 \
  --out models/resnet18_plantvillage_full.pth
```

This saves `models/resnet18_plantvillage.pth`. Without a verified checkpoint, the app still runs: classifier scores remain
unavailable and the HSV baseline works without either trained model. See `scripts/train.py --help` for
full-training options.

### 3. Run the app

```bash
streamlit run app.py
```

Open the local URL (usually `http://localhost:8501`), choose a bundled
example or upload a leaf photo, and analyze it. Use the inspection, evidence,
and class reference tabs.

### 4. Run the tests

```bash
pytest
```

## Honest limitations

- **Lab-condition photos.** PlantVillage images are single leaves on plain
  backgrounds, photographed in controlled conditions. Field photos — soil,
  other leaves, shadows, mixed lighting — will perform worse, especially the
  leaf mask and the classifier.
- **Baseline accuracy.** The quick CPU baseline is trained on a small subset
  (tens of images per class, 128×128, head-only fine-tuning). Expect modest
  accuracy; the full 54k-image training is the real model — it now exists
  (`models/resnet18_plantvillage_full.pth`, **92.14% on the full 10,948-image
  test set**, 3/3 sample photos correct) and is the checkpoint the app loads.
- **Lesion segmentation is a learned U-Net** (v1 test Dice 0.631 / v2 benchmark Dice 0.687 on PlantSeg-derived data),
  but it over-segments (precision 0.533) and was trained on field photos,
  while the classifier uses lab photos — domain shift cuts both ways. The
  classical HSV rule remains only as a comparison/fallback. Leaf area still
  comes from the classical leaf mask, so severity on field photos is
  approximate; lesion share of image is shown as a denominator-free check.
- **Treatment info is general horticultural knowledge**, not a diagnosis.
  Always confirm with local experts before acting.

## Tech stack

- **Language:** Python 3.10+
- **Model:** PyTorch / torchvision (ResNet18 transfer learning)
- **Data:** HuggingFace `datasets` (PlantVillage)
- **Vision:** OpenCV (leaf/lesion masks), scikit-image
- **UI:** Streamlit
- **Testing:** pytest

## Roadmap

- [x] Full training on all 54,304 images — done 2026-12-08 on CPU, 3 epochs, val accuracy 89.87% (see "Full training" above)
- [x] Learned lesion segmentation (U-Net on PlantSeg) — done 2026-12-14, test Dice 0.631 vs 0.159 classical (see above); app downloads the v2 checkpoint from the v1.2 Release asset, falling back to v1 (v1.1) then classical
- [ ] Severity calibration against expert-scored images
- [ ] More crops / field-photo robustness (background removal)
- [ ] Deploy on Streamlit Community Cloud

## Author

**Muhammad Revo Akbar Alrasyid (Revo)** — 2nd-year Bioengineering student,
Dalian University of Technology (DUT), Dalian, China.

GitHub: [github.com/graenvao](https://github.com/graenvao)

## License

MIT — see `LICENSE` if present in the repository.
