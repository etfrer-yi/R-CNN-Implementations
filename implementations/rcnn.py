"""
R-CNN: Rich Feature Hierarchies for Accurate Object Detection and Semantic Segmentation
Girshick et al., 2014 — https://arxiv.org/abs/1311.2524

Pipeline:
  1. Selective Search generates ~2000 region proposals per image.
  2. Each proposal is warped to 227×227 and passed through a CNN (AlexNet backbone)
     to extract a 4096-d feature vector.
  3. Per-class linear SVMs classify the features.
  4. Per-class linear regressors refine bounding boxes using pool5 features.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
from PIL import Image
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
import selectivesearch  # pip install selectivesearch


# ---------------------------------------------------------------------------
# CNN backbone (AlexNet) — feature extractor
# ---------------------------------------------------------------------------

class RCNNFeatureExtractor(nn.Module):
    """AlexNet up to fc7, outputs 4096-d feature vectors."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        alexnet = models.alexnet(weights=models.AlexNet_Weights.DEFAULT if pretrained else None)
        # conv layers + adaptive pool
        self.features = alexnet.features
        self.avgpool = alexnet.avgpool
        # fc6 + fc7 (drop the final 1000-way classifier)
        self.fc = nn.Sequential(
            alexnet.classifier[0],  # Dropout
            alexnet.classifier[1],  # fc6: 9216 → 4096
            alexnet.classifier[2],  # ReLU
            alexnet.classifier[3],  # Dropout
            alexnet.classifier[4],  # fc7: 4096 → 4096
            alexnet.classifier[5],  # ReLU
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)  # (N, 4096)


# ---------------------------------------------------------------------------
# Bounding-box regressor (one per class, linear)
# ---------------------------------------------------------------------------

class BBoxRegressor:
    """
    Linear ridge regressor that maps pool5 features to (dx, dy, dw, dh).
    Targets are parameterised as in the paper:
        tx = (Gx - Px) / Pw,  ty = (Gy - Py) / Ph
        tw = log(Gw / Pw),    th = log(Gh / Ph)
    """

    def __init__(self, lam: float = 1000.0):
        self.lam = lam
        self.W = None  # (4, D) weight matrix

    def _targets(self, proposals: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
        """proposals / gt_boxes: (N, 4) in [x, y, w, h] format."""
        px, py, pw, ph = proposals[:, 0], proposals[:, 1], proposals[:, 2], proposals[:, 3]
        gx, gy, gw, gh = gt_boxes[:, 0], gt_boxes[:, 1], gt_boxes[:, 2], gt_boxes[:, 3]
        tx = (gx - px) / pw
        ty = (gy - py) / ph
        tw = np.log(gw / pw)
        th = np.log(gh / ph)
        return np.stack([tx, ty, tw, th], axis=1)  # (N, 4)

    def fit(self, features: np.ndarray, proposals: np.ndarray, gt_boxes: np.ndarray):
        """Ridge regression solved in closed form: W = (XᵀX + λI)⁻¹ Xᵀ T."""
        T_mat = self._targets(proposals, gt_boxes)  # (N, 4)
        X = features  # (N, D)
        A = X.T @ X + self.lam * np.eye(X.shape[1])
        self.W = np.linalg.solve(A, X.T @ T_mat).T  # (4, D)

    def predict(self, features: np.ndarray, proposals: np.ndarray) -> np.ndarray:
        """Returns refined boxes in [x, y, w, h] format."""
        assert self.W is not None, "Call fit() first."
        d = features @ self.W.T  # (N, 4)
        px, py, pw, ph = proposals[:, 0], proposals[:, 1], proposals[:, 2], proposals[:, 3]
        gx = pw * d[:, 0] + px
        gy = ph * d[:, 1] + py
        gw = pw * np.exp(d[:, 2])
        gh = ph * np.exp(d[:, 3])
        return np.stack([gx, gy, gw, gh], axis=1)


# ---------------------------------------------------------------------------
# R-CNN detector
# ---------------------------------------------------------------------------

class RCNN:
    """
    Full R-CNN pipeline.

    Usage (training):
        rcnn = RCNN(num_classes=20)
        rcnn.extract_features(images, proposals_list)   # cache features
        rcnn.train_svms(features, labels)
        rcnn.train_regressors(features, proposals, gt_boxes, labels)

    Usage (inference):
        boxes, scores, class_ids = rcnn.detect(image)
    """

    # Image normalisation matching ImageNet pre-training
    TRANSFORM = T.Compose([
        T.Resize((227, 227)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, num_classes: int = 20, context_pad: int = 16, device: str = "cpu"):
        self.num_classes = num_classes
        self.context_pad = context_pad
        self.device = torch.device(device)

        self.cnn = RCNNFeatureExtractor(pretrained=True).to(self.device).eval()
        self.svms: list[LinearSVC] = [LinearSVC(C=1.0, dual='auto', max_iter=10000) for _ in range(num_classes)]
        self.scalers: list[StandardScaler] = [StandardScaler() for _ in range(num_classes)]
        self.regressors: list[BBoxRegressor] = [BBoxRegressor() for _ in range(num_classes)]

    # ------------------------------------------------------------------
    # Region proposals via Selective Search
    # ------------------------------------------------------------------

    @staticmethod
    def selective_search(image: np.ndarray, max_proposals: int = 2000) -> np.ndarray:
        """
        Run Selective Search (fast mode) and return up to max_proposals boxes
        as (x, y, w, h) numpy array.
        """
        _, regions = selectivesearch.selective_search(image, scale=500, sigma=0.9, min_size=10)
        boxes = np.array([r["rect"] for r in regions])  # (x, y, w, h)
        # deduplicate
        boxes = np.unique(boxes, axis=0)
        return boxes[:max_proposals]

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _warp_proposal(self, image: np.ndarray, box: np.ndarray) -> torch.Tensor:
        """
        Crop the proposal from the image with context padding p, then warp to 227×227.
        Missing border pixels are filled with the image mean.
        """
        H, W = image.shape[:2]
        x, y, w, h = box
        p = self.context_pad
        x1, y1 = max(0, x - p), max(0, y - p)
        x2, y2 = min(W, x + w + p), min(H, y + h + p)
        crop = image[y1:y2, x1:x2]
        pil = Image.fromarray(crop.astype(np.uint8))
        return self.TRANSFORM(pil)

    @torch.no_grad()
    def extract_features(self, image: np.ndarray, proposals: np.ndarray,
                         batch_size: int = 64) -> np.ndarray:
        """
        Extract 4096-d fc7 features for all proposals.
        Returns (N, 4096) float32 array.
        """
        tensors = [self._warp_proposal(image, b) for b in proposals]
        feats = []
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i:i + batch_size]).to(self.device)
            feats.append(self.cnn(batch).cpu().numpy())
        return np.concatenate(feats, axis=0)

    # ------------------------------------------------------------------
    # SVM training
    # ------------------------------------------------------------------

    def train_svms(self, features: np.ndarray, labels: np.ndarray):
        """
        Train one LinearSVC per class.
        labels: (N,) int array where 0 = background, 1..K = class ids.
        Positives for class k: labels == k.
        Negatives: labels == 0 (background).
        """
        for k in range(self.num_classes):
            pos_mask = labels == (k + 1)
            neg_mask = labels == 0
            mask = pos_mask | neg_mask
            X = features[mask]
            y = pos_mask[mask].astype(int)
            if y.sum() == 0:  # no positives for this class — skip
                continue
            X_scaled = self.scalers[k].fit_transform(X)
            self.svms[k].fit(X_scaled, y)

    # ------------------------------------------------------------------
    # Bounding-box regressor training
    # ------------------------------------------------------------------

    def train_regressors(self, features: np.ndarray, proposals: np.ndarray,
                         gt_boxes: np.ndarray, labels: np.ndarray):
        """
        Train one BBoxRegressor per class on proposals with IoU ≥ 0.6 with GT.
        proposals / gt_boxes: (N, 4) in [x, y, w, h].
        """
        for k in range(self.num_classes):
            mask = labels == (k + 1)
            if mask.sum() < 2:
                continue
            self.regressors[k].fit(features[mask], proposals[mask], gt_boxes[mask])

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def detect(self, image: np.ndarray, nms_thresh: float = 0.3,
               score_thresh: float = 0.5):
        """
        Full detection pipeline on a single image.
        Returns (boxes, scores, class_ids) — all numpy arrays.
        """
        proposals = self.selective_search(image)
        features = self.extract_features(image, proposals)

        all_boxes, all_scores, all_cls = [], [], []

        for k in range(self.num_classes):
            if not hasattr(self.svms[k], 'coef_'):  # not fitted
                continue
            X_scaled = self.scalers[k].transform(features)
            scores = self.svms[k].decision_function(X_scaled)
            keep = scores > score_thresh
            if keep.sum() == 0:
                continue

            boxes_k = self.regressors[k].predict(features[keep], proposals[keep]) \
                if self.regressors[k].W is not None else proposals[keep]
            scores_k = scores[keep]

            # NMS
            keep_nms = _nms(boxes_k, scores_k, nms_thresh)
            all_boxes.append(boxes_k[keep_nms])
            all_scores.append(scores_k[keep_nms])
            all_cls.append(np.full(keep_nms.sum(), k + 1))

        if not all_boxes:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)

        return (np.concatenate(all_boxes),
                np.concatenate(all_scores),
                np.concatenate(all_cls))


# ---------------------------------------------------------------------------
# Utility: Non-Maximum Suppression
# ---------------------------------------------------------------------------

def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Greedy NMS. boxes in [x, y, w, h]. Returns indices to keep."""
    if len(boxes) == 0:
        return np.array([], dtype=int)
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = x1 + boxes[:, 2], y1 + boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou <= iou_thresh]
    return np.array(keep)


# ---------------------------------------------------------------------------
# IoU helper (used for labelling proposals during training)
# ---------------------------------------------------------------------------

def compute_iou(box: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """box: (4,) [x,y,w,h]; gt_boxes: (M, 4). Returns (M,) IoU array."""
    bx1, by1 = box[0], box[1]
    bx2, by2 = box[0] + box[2], box[1] + box[3]
    gx1, gy1 = gt_boxes[:, 0], gt_boxes[:, 1]
    gx2, gy2 = gx1 + gt_boxes[:, 2], gy1 + gt_boxes[:, 3]
    ix1 = np.maximum(bx1, gx1)
    iy1 = np.maximum(by1, gy1)
    ix2 = np.minimum(bx2, gx2)
    iy2 = np.minimum(by2, gy2)
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_b = (bx2 - bx1) * (by2 - by1)
    area_g = (gx2 - gx1) * (gy2 - gy1)
    return inter / (area_b + area_g - inter)


# ---------------------------------------------------------------------------
# VOC 2007 helpers
# ---------------------------------------------------------------------------

VOC_CLASSES = ['aeroplane','bicycle','bird','boat','bottle','bus','car','cat',
               'chair','cow','diningtable','dog','horse','motorbike','person',
               'pottedplant','sheep','sofa','train','tvmonitor']

def load_voc_sample(voc_item):
    """Parse a VOCDetection item into (np_image, gt_boxes [x1y1x2y2], gt_labels)."""
    img, ann = voc_item
    img = np.array(img.convert("RGB"))
    objs = ann['annotation']['object']
    if not isinstance(objs, list):
        objs = [objs]
    boxes, labels = [], []
    for o in objs:
        if o.get('difficult', '0') == '1':
            continue
        bb = o['bndbox']
        boxes.append([int(bb['xmin']), int(bb['ymin']), int(bb['xmax']), int(bb['ymax'])])
        labels.append(VOC_CLASSES.index(o['name']) + 1)  # 1-indexed; 0 = background
    if not boxes:
        return None
    # Convert to [x, y, w, h] for R-CNN
    boxes = np.array(boxes, dtype=np.float32)
    boxes_xywh = np.stack([boxes[:,0], boxes[:,1],
                            boxes[:,2]-boxes[:,0], boxes[:,3]-boxes[:,1]], axis=1)
    return img, boxes_xywh, np.array(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import torchvision.datasets as D

    DATA_ROOT = "./data"
    DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_EPOCHS = 1

    dataset = D.VOCDetection(DATA_ROOT, year='2007', image_set='trainval', download=True)

    # ---- Limit to 1000 examples ----------------------------------------
    # To train on the full dataset, comment out the next line.
    dataset = torch.utils.data.Subset(dataset, range(1000))
    # --------------------------------------------------------------------

    rcnn = RCNN(num_classes=20, device=DEVICE)

    # --- Stage 1: collect features + labels for SVM training ---
    all_feats, all_labels, all_props, all_gt = [], [], [], []
    print(f"Extracting features from {len(dataset)} images...")
    for i, item in enumerate(dataset):
        parsed = load_voc_sample(item)
        if parsed is None:
            continue
        img, gt_boxes_xywh, gt_labels = parsed
        proposals = RCNN.selective_search(img)
        if len(proposals) == 0:
            continue
        feats = rcnn.extract_features(img, proposals)

        # Label each proposal: IoU >= 0.5 with a GT → that class; IoU < 0.3 → background
        for pi, prop in enumerate(proposals):
            ious = compute_iou(prop, gt_boxes_xywh)
            best = ious.argmax()
            if ious[best] >= 0.5:
                all_labels.append(gt_labels[best])
                all_gt.append(gt_boxes_xywh[best])
            elif ious[best] < 0.3:
                all_labels.append(0)
                all_gt.append(prop)
            else:
                continue
            all_feats.append(feats[pi])
            all_props.append(prop)

        if (i + 1) % 50 == 0:
            print(f"  [{i+1}/{len(dataset)}] proposals collected: {len(all_feats)}")

    all_feats  = np.array(all_feats,  dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    all_props  = np.array(all_props,  dtype=np.float32)
    all_gt     = np.array(all_gt,     dtype=np.float32)

    # --- Stage 2: train SVMs ---
    print("Training SVMs...")
    rcnn.train_svms(all_feats, all_labels)

    # --- Stage 3: train bbox regressors ---
    print("Training bbox regressors...")
    rcnn.train_regressors(all_feats, all_props, all_gt, all_labels)

    print("Training complete.")

    # --- Quick detection on first image ---
    parsed = load_voc_sample(dataset[0])
    if parsed:
        img, _, _ = parsed
        boxes, scores, cls_ids = rcnn.detect(img)
        print(f"Detections on first image: {len(boxes)}")
        for b, s, c in zip(boxes[:5], scores[:5], cls_ids[:5]):
            print(f"  {VOC_CLASSES[c-1]}: score={s:.2f} box={b.astype(int)}")
