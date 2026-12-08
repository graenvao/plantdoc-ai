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

## What it does

### 1. 🔍 Disease classification
A ResNet18 transfer-learning classifier (torchvision, pretrained on ImageNet)
predicts one of **38 PlantVillage classes** (host plant + disease, e.g.
`Tomato___Early_blight`) and shows the top-3 predictions with confidence.

### 2. 🩺 Lesion segmentation & severity
A classical, explainable pipeline (no black box): the leaf is masked by
saturation thresholding / GrabCut, lesions are found by HSV colour
thresholding (non-green tissue inside the leaf), and severity is reported as

> **severity (%) = 100 × lesion pixels / leaf pixels**

with an overlay image (red = lesion, green = leaf outline) and a severity
band: Negligible / Mild / Moderate / Severe / Very severe.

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
classical colour rule reports. Treat severity as a relative indicator, not
a measurement, until the learned segmentation model lands (see Roadmap).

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
so the headline number is now a full-test result, not a subset estimate.
Result saved in `logs/full_eval_2026-12-08.json`.

## Project structure

```text
plantdoc-ai/
├── app.py                    # Streamlit app — 3 tabs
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
│   └── treatments.py         # disease info incl. organic options
├── scripts/
│   └── train.py              # CPU training script (head-only fine-tune)
└── tests/
    └── test_lesion.py        # pytest: severity math + masks (synthetic images)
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

This saves `models/resnet18_plantvillage.pth`. Without a checkpoint, the app
still runs: Tab 1 explains honestly that no model is available, and Tab 2
(lesion analysis) works without any model. See `scripts/train.py --help` for
full-training options.

### 3. Run the app

```bash
streamlit run app.py
```

Open the local URL (usually `http://localhost:8501`), upload a leaf photo,
and check the three tabs.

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
- **Lesion segmentation is classical colour thresholding**, not a learned
  model. It detects "non-green tissue", which correlates with lesions but
  also catches variegation, glare, and shadows.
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
- [ ] Learned lesion segmentation (U-Net) to replace colour thresholding
- [ ] Severity calibration against expert-scored images
- [ ] More crops / field-photo robustness (background removal)
- [ ] Deploy on Streamlit Community Cloud

## Author

**Muhammad Revo Akbar Alrasyid (Revo)** — 2nd-year Bioengineering student,
Dalian University of Technology (DUT), Dalian, China.

GitHub: [github.com/graenvao](https://github.com/graenvao)

## License

MIT — see `LICENSE` if present in the repository.
