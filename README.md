# R-CNN Family: Object Detection & Instance Segmentation

This repository implements the four landmark papers in the R-CNN lineage from scratch in PyTorch.  
Each script is self-contained and closely follows the original paper's architecture and training procedure.

---

## What is Object Detection?

A classifier answers *"what is in this image?"*  
An object detector answers *"what is in this image, and where is each object?"*

The output is a set of **bounding boxes** (rectangles around objects) plus a **class label** and **confidence score** for each box.  
Mask R-CNN goes one step further and also outputs a pixel-level **segmentation mask** for each detected object (instance segmentation).

---

## The Family at a Glance

| Model | Year | Proposals | Feature Extraction | Classifier | Speed (VGG16) | VOC07 mAP |
|---|---|---|---|---|---|---|
| **R-CNN** | 2014 | Selective Search (~2000) | CNN per proposal (2000 forward passes) | Linear SVM | ~47 s/img | 66.0% |
| **Fast R-CNN** | 2015 | Selective Search (~2000) | One shared forward pass + RoI Pooling | Softmax (end-to-end) | ~0.32 s/img | 70.0% |
| **Faster R-CNN** | 2015 | RPN (learned, ~300 at test) | Shared conv + RoI Pooling | Softmax (end-to-end) | ~0.2 s/img | 73.2% |
| **Mask R-CNN** | 2017 | RPN (learned) | Shared conv + **RoIAlign** | Softmax + mask FCN | ~0.2 s/img | 37.1 AP (COCO) |

> mAP = mean Average Precision, the standard detection metric.  
> COCO AP uses IoU thresholds 0.5–0.95; VOC mAP uses IoU 0.5 only — not directly comparable.

---

## Key Concepts (Glossary)

**Region proposal** — a candidate bounding box that *might* contain an object.  
**IoU (Intersection over Union)** — how much two boxes overlap: `area(A∩B) / area(A∪B)`. 1.0 = perfect overlap, 0 = no overlap.  
**Anchor** — a fixed-size reference box placed at every location on the feature map. The network predicts *offsets* from anchors, not absolute coordinates.  
**Feature map** — the output of a convolutional layer: a spatial grid of learned features.  
**RoI (Region of Interest)** — a region proposal projected onto the feature map.  
**NMS (Non-Maximum Suppression)** — removes duplicate detections by keeping only the highest-scoring box when two boxes overlap too much.  
**mAP** — average precision averaged over all object classes.

---

## R-CNN (`rcnn.py`)

### The Big Idea

Before R-CNN (2014), the best detectors used hand-crafted features (HOG, SIFT). R-CNN showed that a pre-trained CNN could extract dramatically better features, even for detection — you just needed a way to apply it to candidate regions.

### Pipeline (3 separate stages)

```
Image
  │
  ▼
Selective Search ──► ~2000 region proposals (bounding boxes)
  │
  ▼  (for each proposal independently)
Warp to 227×227 ──► CNN (AlexNet) ──► 4096-d feature vector
  │
  ▼
Linear SVM (one per class) ──► class scores
  │
  ▼
Bounding-box regressor (one per class) ──► refined box
  │
  ▼
NMS per class ──► final detections
```

### Selective Search

Selective Search is a classical (non-learned) algorithm that groups image pixels into regions based on colour, texture, size, and shape similarity, then merges them bottom-up to produce multi-scale candidate boxes. It runs in ~1–2 seconds per image and produces ~2000 proposals with ~98% recall on PASCAL VOC (meaning almost every object is covered by at least one proposal).

### CNN Feature Extraction

Each proposal is **warped** (resized with distortion) to exactly 227×227 pixels, with 16 pixels of context padding around the tight box. This fixed-size image is passed through AlexNet (5 conv layers + 2 FC layers), producing a **4096-dimensional feature vector** from the fc7 layer.

This is the bottleneck: 2000 proposals × one full forward pass each = ~47 seconds per image on a GPU.

### SVM Classifier

One **linear SVM** is trained per class (binary: "is this class X or not?").  
- **Positives**: only the ground-truth boxes.  
- **Negatives**: proposals with IoU < 0.3 with all ground-truth boxes.  
- **Hard negative mining**: iteratively find the hardest negatives (highest-scoring wrong predictions) and add them to training.

Why SVM instead of softmax? The paper found SVMs outperformed the CNN's own softmax by ~4 mAP points, because SVMs benefit from hard negative mining and stricter positive/negative definitions.

### Bounding-Box Regression

The SVM gives a class score but the proposal box is often slightly off. A **linear regressor** (one per class) refines the box using pool5 features.

The regressor predicts four offsets `(dx, dy, dw, dh)` that transform the proposal `P` into a better box `G`:

```
Ĝx = Pw·dx + Px        (shift centre x)
Ĝy = Ph·dy + Py        (shift centre y)
Ĝw = Pw·exp(dw)        (scale width)
Ĝh = Ph·exp(dh)        (scale height)
```

Trained with ridge regression (L2-regularised least squares) on proposals with IoU ≥ 0.6 with a ground-truth box.

### Training Procedure

1. **Pre-train** CNN on ImageNet (1.2M images, image classification).
2. **Fine-tune** CNN on detection data: replace the 1000-way ImageNet classifier with an (N+1)-way classifier (N classes + background). Mini-batch: 32 positives + 96 negatives. LR = 0.001.
3. **Train SVMs** on extracted features (hard negative mining).
4. **Train regressors** on pool5 features of proposals with IoU ≥ 0.6.

### Key Hyperparameters

| Parameter | Value |
|---|---|
| Proposals per image | ~2000 |
| CNN input size | 227×227 |
| Context padding | 16 px |
| Feature vector size | 4096-d |
| Fine-tune LR | 0.001 |
| Fine-tune mini-batch | 32 pos + 96 neg |
| SVM negative IoU threshold | < 0.3 |
| Regressor IoU threshold | ≥ 0.6 |
| Regressor regularisation λ | 1000 |

### Main Gains

- First to show deep CNN features dramatically outperform hand-crafted features for detection.
- 66.0% mAP on VOC 2007 vs. 35.1% for the previous best (DPM).

### Main Weakness

Extremely slow: 2000 independent CNN forward passes per image. Features cannot be shared across proposals.

---

## Fast R-CNN (`fast_rcnn.py`)

### The Big Idea

R-CNN's fatal flaw is running the CNN 2000 times per image. Fast R-CNN fixes this by running the CNN **once** on the whole image, then extracting features for each proposal from the resulting shared feature map using a new layer called **RoI Pooling**.

### Pipeline (single end-to-end stage)

```
Image
  │
  ▼
CNN backbone (VGG16) ──► shared feature map  (one forward pass)
  │
  ├── Selective Search proposals (projected onto feature map)
  │
  ▼
RoI Pooling ──► fixed 7×7 feature per proposal
  │
  ▼
FC6 → FC7 (4096-d each)
  │
  ├──► Softmax classifier  ──► class probabilities
  └──► Bbox regressor      ──► box offsets (one set per class)
  │
  ▼
NMS ──► final detections
```

### RoI Pooling

RoI Pooling is the key innovation. Given the shared feature map and a proposal box, it:

1. Projects the proposal coordinates onto the feature map (divides by the stride, e.g. 16 for VGG16).
2. Divides the projected region into a fixed H×W grid (7×7).
3. Max-pools each grid cell independently.

Result: every proposal produces a fixed-size 7×7×512 feature tensor, regardless of the proposal's original shape or size. This is then flattened and fed to the FC layers.

### Multi-Task Loss

Fast R-CNN trains the classifier and regressor **jointly** in one loss:

```
L = L_cls + λ · L_loc

L_cls = -log(p_u)                          (cross-entropy for true class u)

L_loc = Σ smooth_L1(t^u_i - v_i)          (only for foreground RoIs)

smooth_L1(x) = 0.5·x²     if |x| < 1
             = |x| - 0.5  otherwise
```

`smooth_L1` is used instead of L2 because it is less sensitive to outliers (large regression errors don't explode the gradient).

The bbox regression loss is only applied to **foreground** RoIs (those assigned to an actual object class, not background).

### Mini-Batch Sampling

- 2 images per mini-batch.
- 64 RoIs per image (128 total).
- **25% foreground**: proposals with IoU ≥ 0.5 with a GT box.
- **75% background**: proposals with IoU in [0.1, 0.5). The 0.1 lower bound acts as implicit hard negative mining.

### Key Hyperparameters

| Parameter | Value |
|---|---|
| RoI pooling output | 7×7 |
| Mini-batch images | 2 |
| RoIs per image | 64 |
| Foreground IoU threshold | ≥ 0.5 |
| Background IoU range | [0.1, 0.5) |
| Loss balance λ | 1 |
| Learning rate | 0.001 → 0.0001 |
| Momentum | 0.9 |
| Weight decay | 0.0005 |

### Main Gains over R-CNN

- **146× faster** at test time (VGG16): one CNN forward pass instead of 2000.
- End-to-end training: no separate SVM or regressor training.
- Higher accuracy: 70.0% mAP on VOC 2007 (vs. 66.0% for R-CNN).

### Remaining Weakness

Selective Search still runs on the CPU and takes ~2 seconds per image. It is the new bottleneck.

---

## Faster R-CNN (`faster_rcnn.py`)

### The Big Idea

Selective Search is slow because it doesn't use the CNN features at all — it's a separate CPU algorithm. Faster R-CNN replaces it with a **Region Proposal Network (RPN)**: a tiny network that runs on top of the shared feature map and proposes boxes in ~10ms instead of ~2s.

### Pipeline

```
Image
  │
  ▼
CNN backbone (VGG16) ──► shared feature map
  │
  ├──► RPN ──► ~300 proposals (at test time)
  │
  ▼
RoI Pooling ──► 7×7 features per proposal
  │
  ▼
FC6 → FC7
  │
  ├──► Softmax classifier
  └──► Bbox regressor
  │
  ▼
NMS ──► final detections
```

### Region Proposal Network (RPN)

The RPN slides a small 3×3 convolutional window over the shared feature map. At **each location** it simultaneously predicts:

- **k=9 objectness scores** (object vs. background), one per anchor.
- **k=9 bounding-box offsets** (dx, dy, dw, dh), one per anchor.

**Anchors** are 9 reference boxes of different scales and aspect ratios centred at each feature-map location:

| Scales | Aspect Ratios | Total anchors per location |
|---|---|---|
| 128², 256², 512² px | 1:1, 1:2, 2:1 | 9 |

For a 600×1000 image with stride 16, the feature map is ~40×60, giving ~20,000 anchors total. Cross-boundary anchors are ignored during training.

**Anchor labelling:**
- Positive (IoU > 0.7 with any GT box, or highest-IoU anchor for each GT).
- Negative (IoU < 0.3 with all GT boxes).
- Ignored otherwise.

**RPN loss:**
```
L_rpn = (1/N_cls) Σ L_cls(p_i, p_i*)
      + λ(1/N_reg) Σ p_i* · smooth_L1(t_i, t_i*)
```
Only positive anchors contribute to the regression loss.

### Shared Convolutional Features

Both the RPN and the detection head use the **same backbone feature map**. This is what makes proposals nearly free — the backbone only runs once.

### 4-Step Alternating Training

Because the RPN and detection head share layers, they can't be trained simultaneously from scratch. The paper uses:

1. Train RPN from ImageNet weights.
2. Train Fast R-CNN detector using Step-1 proposals (separate network, no sharing yet).
3. Re-initialise RPN from Step-2 weights; **freeze shared conv layers**; fine-tune only RPN-specific layers.
4. Keep shared conv layers frozen; fine-tune only detection-head-specific layers.

After this, the two networks share the same conv layers and are effectively one unified model.

### Key Hyperparameters

| Parameter | Value |
|---|---|
| Anchor scales | 128², 256², 512² |
| Anchor ratios | 0.5, 1.0, 2.0 |
| Anchors per location | 9 |
| RPN mini-batch anchors | 256 (up to 128 positive) |
| Positive anchor IoU | > 0.7 |
| Negative anchor IoU | < 0.3 |
| Proposals after NMS (train) | 2000 |
| Proposals after NMS (test) | 300 |
| NMS IoU threshold | 0.7 |
| λ (RPN loss balance) | 10 |
| Learning rate | 0.001 (60k) → 0.0001 (20k) |

### Main Gains over Fast R-CNN

- Proposals are now learned and nearly free (~10ms vs. ~2s for Selective Search).
- 73.2% mAP on VOC 2007 — first near-real-time accurate detector.
- Fully end-to-end trainable (with the 4-step procedure).

### Remaining Weakness

RoI Pooling quantizes the RoI coordinates to integer feature-map cells, introducing a small spatial misalignment. This is tolerable for bounding boxes but harmful for pixel-level tasks like segmentation.

---

## Mask R-CNN (`mask_rcnn.py`)

### The Big Idea

Faster R-CNN detects objects but only draws boxes. Mask R-CNN adds a third output branch — a small fully convolutional network (FCN) — that predicts a pixel-level binary mask for each detected object. The key enabler is **RoIAlign**, which fixes a subtle but important flaw in RoI Pooling.

### Pipeline

```
Image
  │
  ▼
ResNet-50 + FPN ──► multi-scale feature maps (P2–P5)
  │
  ▼
RPN ──► ~300 proposals
  │
  ▼
RoIAlign (7×7 for box head, 14×14 for mask head)
  │
  ├──► FC → FC → Softmax classifier
  ├──► FC → FC → Bbox regressor
  └──► 4×Conv → Deconv → K binary masks (28×28)
  │
  ▼
NMS + mask resize ──► final detections + masks
```

### RoIAlign vs RoI Pooling

RoI Pooling has a subtle problem: it **quantizes** (rounds to integers) the RoI coordinates twice — once when projecting to the feature map, and once when dividing into grid cells. This introduces a misalignment of up to ~1 pixel, which is fine for bounding boxes but ruins pixel-accurate masks.

**RoIAlign** fixes this by:
1. Never rounding any coordinates — using exact floating-point values throughout.
2. Sampling 4 points per grid cell using **bilinear interpolation** from the 4 nearest feature-map pixels.
3. Averaging the 4 sampled values per cell.

The result is a spatially precise feature extraction that improves mask AP by **+3 AP** (and **+5 AP** at the strict IoU=0.75 threshold).

```
RoI Pooling:   quantize → quantize → max pool   (misaligned)
RoIAlign:      exact coords → bilinear sample → average   (aligned)
```

### Mask Branch

A small FCN is added in parallel with the classification and regression heads:

```
RoIAlign (14×14×256)
  → Conv 3×3 × 4   (256 channels each, ReLU)
  → Deconv 2×2 stride 2   (upsample to 28×28)
  → Conv 1×1   (K output channels, one per class)
  → sigmoid   (K independent binary masks)
```

At inference, only the mask for the **predicted class** is used. The mask is resized to the RoI's bounding box size and binarized at 0.5.

**Why sigmoid (not softmax)?** Softmax forces competition between classes — if one class is active, others are suppressed. Sigmoid treats each class independently, which is better because a pixel can only belong to one class anyway (the predicted one). Using softmax drops mask AP by 5.5 points.

### Multi-Task Loss

```
L = L_cls + L_box + L_mask

L_cls  = cross-entropy (same as Fast R-CNN)
L_box  = smooth L1    (same as Fast R-CNN)
L_mask = average binary cross-entropy over the k-th mask
         (only computed for foreground RoIs)
```

The three losses are simply summed with equal weight. The mask loss does not interfere with the classification loss because the mask branch only sees the ground-truth class — it doesn't need to decide *which* class, only *where* the object is.

### Feature Pyramid Network (FPN)

Instead of a single feature map, FPN builds a **pyramid** of feature maps at multiple scales:

```
ResNet stages → C2 (stride 4), C3 (stride 8), C4 (stride 16), C5 (stride 32)
                                                                      │
                                                              top-down pathway
                                                           (upsample + add laterals)
                                                                      │
                              P2 (stride 4), P3 (stride 8), P4 (stride 16), P5 (stride 32)
                              all 256 channels
```

Small objects are detected on P2 (high resolution), large objects on P5 (low resolution). RoIs are assigned to the appropriate level based on their size. This dramatically improves detection of small objects.

### Key Hyperparameters

| Parameter | Value |
|---|---|
| Backbone | ResNet-50-FPN |
| RoIAlign output (box head) | 7×7 |
| RoIAlign output (mask head) | 14×14 |
| Mask output resolution | 28×28 |
| Sampling points per bin | 4 (2×2 grid) |
| RoIs per image | 512 (FPN) |
| Foreground IoU threshold | ≥ 0.5 |
| Positive:negative ratio | 1:3 |
| Mask binarization threshold | 0.5 |
| Learning rate | 0.02 |
| LR decay | ÷10 at 120k iterations |
| Weight decay | 0.0001 |
| Momentum | 0.9 |
| Training iterations | 160k |

### Main Gains over Faster R-CNN

- Adds instance segmentation (pixel-level masks) with minimal overhead.
- RoIAlign improves box detection accuracy too (+3–4% AP).
- FPN backbone improves small-object detection significantly.
- 37.1 AP on COCO (box + mask), vs. ~36 AP for Faster R-CNN boxes alone.

---

## How Each Paper Builds on the Previous

```
R-CNN (2014)
  Problem: CNN features >> hand-crafted features for detection
  Solution: Run CNN on each of ~2000 Selective Search proposals
  Cost: 2000 forward passes per image (~47s)

      ↓  "What if we share the CNN computation?"

Fast R-CNN (2015)
  Problem: R-CNN runs CNN 2000× per image
  Solution: One CNN pass → shared feature map → RoI Pooling per proposal
  Cost: Selective Search still takes ~2s on CPU

      ↓  "What if proposals were also learned from CNN features?"

Faster R-CNN (2015)
  Problem: Selective Search is a slow, separate CPU algorithm
  Solution: Region Proposal Network (RPN) shares the backbone → ~10ms proposals
  Cost: RoI Pooling quantizes coordinates → pixel misalignment

      ↓  "What if we also predicted pixel-level masks?"

Mask R-CNN (2017)
  Problem: RoI Pooling misalignment hurts masks; no segmentation output
  Solution: RoIAlign (bilinear interpolation, no quantization) + mask FCN branch
  Result: Instance segmentation with near-zero overhead over Faster R-CNN
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the demos

The scripts live in the `implementations/` subfolder. Each one downloads a sample COCO image and runs a forward pass to verify the pipeline works end-to-end.

```bash
python implementations/rcnn.py          # R-CNN: selective search + feature extraction
python implementations/fast_rcnn.py     # Fast R-CNN: one training step + detection
python implementations/faster_rcnn.py   # Faster R-CNN: RPN + detection
python implementations/mask_rcnn.py     # Mask R-CNN: full pipeline with masks
```

> **Note:** The demos use dummy ground-truth boxes. To train properly, provide a labelled dataset (e.g. PASCAL VOC or COCO) and iterate `train_step` over your data loader.
