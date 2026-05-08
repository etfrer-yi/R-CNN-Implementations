"""
Fast R-CNN
Girshick, 2015 — https://arxiv.org/abs/1504.08083

Key improvements over R-CNN:
  - One shared forward pass over the whole image (not one per proposal).
  - RoI Pooling extracts fixed-size features from the shared feature map.
  - End-to-end multi-task training: classification + bbox regression jointly.
  - No SVM or separate regressor training stages.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
from PIL import Image
import selectivesearch  # pip install selectivesearch


# ---------------------------------------------------------------------------
# RoI Pooling
# ---------------------------------------------------------------------------

class RoIPool(nn.Module):
    """
    RoI Pooling layer (Section 2.1 of the paper).

    For each RoI, divides the h×w region on the feature map into an
    output_size × output_size grid and max-pools each cell.

    Args:
        output_size: (H, W) of the pooled output (7×7 for VGG16).
        spatial_scale: ratio of feature-map size to input image size (1/16 for VGG16).
    """

    def __init__(self, output_size: tuple[int, int] = (7, 7), spatial_scale: float = 1 / 16):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, feature_map: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map: (1, C, H, W) — single image feature map.
            rois: (N, 5) — [batch_idx, x1, y1, x2, y2] in image pixel coordinates.
        Returns:
            (N, C, output_H, output_W)
        """
        out_h, out_w = self.output_size
        N = rois.shape[0]
        C, H, W = feature_map.shape[1:]
        output = torch.zeros(N, C, out_h, out_w, device=feature_map.device)

        for i, roi in enumerate(rois):
            # Map RoI to feature-map coordinates
            x1 = int(roi[1].item() * self.spatial_scale)
            y1 = int(roi[2].item() * self.spatial_scale)
            x2 = max(int(roi[3].item() * self.spatial_scale), x1 + 1)
            y2 = max(int(roi[4].item() * self.spatial_scale), y1 + 1)

            roi_h = y2 - y1
            roi_w = x2 - x1

            # Divide into out_h × out_w bins and max-pool each
            for ph in range(out_h):
                for pw in range(out_w):
                    h_start = y1 + int(ph * roi_h / out_h)
                    h_end   = y1 + int((ph + 1) * roi_h / out_h)
                    w_start = x1 + int(pw * roi_w / out_w)
                    w_end   = x1 + int((pw + 1) * roi_w / out_w)

                    h_start = min(max(h_start, 0), H)
                    h_end   = min(max(h_end,   1), H)
                    w_start = min(max(w_start, 0), W)
                    w_end   = min(max(w_end,   1), W)

                    cell = feature_map[0, :, h_start:h_end, w_start:w_end]
                    if cell.numel() > 0:
                        output[i, :, ph, pw] = cell.flatten(1).max(dim=1).values

        return output


# ---------------------------------------------------------------------------
# Fast R-CNN network
# ---------------------------------------------------------------------------

class FastRCNN(nn.Module):
    """
    Fast R-CNN built on a VGG16 backbone.

    Architecture:
        conv1–conv5 (shared)  →  RoI Pooling (7×7)
        → FC6 (4096) → ReLU → Dropout
        → FC7 (4096) → ReLU → Dropout
        → [cls head: K+1 softmax]  +  [reg head: 4K bbox offsets]
    """

    def __init__(self, num_classes: int = 21, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes

        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)

        # Shared conv layers (all 13 conv layers of VGG16, no final pool)
        self.features = vgg.features[:-1]  # drop the last MaxPool; RoI Pooling replaces it

        self.roi_pool = RoIPool(output_size=(7, 7), spatial_scale=1 / 16)

        # FC layers (fc6, fc7) — 7*7*512 = 25088 input
        self.fc = nn.Sequential(
            nn.Linear(25088, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

        # Sibling output layers
        self.cls_head = nn.Linear(4096, num_classes)          # K+1 classes
        self.reg_head = nn.Linear(4096, num_classes * 4)      # 4 offsets per class

        # Initialise new layers (Gaussian as in paper)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.normal_(self.reg_head.weight, std=0.001)
        nn.init.constant_(self.cls_head.bias, 0)
        nn.init.constant_(self.reg_head.bias, 0)

    def forward(self, image: torch.Tensor, rois: torch.Tensor):
        """
        Args:
            image: (1, 3, H, W)
            rois:  (N, 5) — [batch_idx, x1, y1, x2, y2]
        Returns:
            cls_logits: (N, K+1)
            bbox_pred:  (N, K*4)
        """
        feat = self.features(image)           # (1, 512, H/16, W/16)
        pooled = self.roi_pool(feat, rois)    # (N, 512, 7, 7)
        x = pooled.flatten(1)                 # (N, 25088)
        x = self.fc(x)                        # (N, 4096)
        return self.cls_head(x), self.reg_head(x)


# ---------------------------------------------------------------------------
# Multi-task loss (Section 2.2)
# ---------------------------------------------------------------------------

def smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Element-wise smooth L1: 0.5x² if |x|<1, else |x|-0.5."""
    diff = torch.abs(pred - target)
    return torch.where(diff < 1, 0.5 * diff ** 2, diff - 0.5)


def fast_rcnn_loss(cls_logits: torch.Tensor, bbox_pred: torch.Tensor,
                   labels: torch.Tensor, bbox_targets: torch.Tensor,
                   lam: float = 1.0) -> torch.Tensor:
    """
    Multi-task loss: L = L_cls + λ * L_loc

    L_cls: cross-entropy over K+1 classes.
    L_loc: smooth L1 only for foreground RoIs (label > 0), applied to the
           4 offsets corresponding to the ground-truth class.

    Args:
        cls_logits:   (N, K+1)
        bbox_pred:    (N, K*4)
        labels:       (N,) int — 0 = background
        bbox_targets: (N, 4)   — regression targets (normalised)
    """
    N = labels.shape[0]
    L_cls = F.cross_entropy(cls_logits, labels)

    # Select bbox predictions for the ground-truth class of each RoI
    fg_mask = labels > 0
    if fg_mask.sum() == 0:
        return L_cls

    fg_labels = labels[fg_mask]                          # (M,)
    # Indices into the (K*4) vector: class k → offsets [4k, 4k+1, 4k+2, 4k+3]
    idx = torch.stack([4 * fg_labels + i for i in range(4)], dim=1)  # (M, 4)
    pred_fg = bbox_pred[fg_mask].gather(1, idx)          # (M, 4)
    target_fg = bbox_targets[fg_mask]                    # (M, 4)

    L_loc = smooth_l1_loss(pred_fg, target_fg).mean()
    return L_cls + lam * L_loc


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------

def encode_boxes(proposals: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    """
    Encode GT boxes as regression targets relative to proposals.
    Both in [x1, y1, x2, y2] format.
    """
    pw = proposals[:, 2] - proposals[:, 0]
    ph = proposals[:, 3] - proposals[:, 1]
    px = proposals[:, 0] + 0.5 * pw
    py = proposals[:, 1] + 0.5 * ph
    gw = gt_boxes[:, 2] - gt_boxes[:, 0]
    gh = gt_boxes[:, 3] - gt_boxes[:, 1]
    gx = gt_boxes[:, 0] + 0.5 * gw
    gy = gt_boxes[:, 1] + 0.5 * gh
    tx = (gx - px) / pw
    ty = (gy - py) / ph
    tw = np.log(gw / pw)
    th = np.log(gh / ph)
    return np.stack([tx, ty, tw, th], axis=1)


def decode_boxes(proposals: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    """Decode predicted deltas back to [x1, y1, x2, y2] boxes."""
    pw = proposals[:, 2] - proposals[:, 0]
    ph = proposals[:, 3] - proposals[:, 1]
    px = proposals[:, 0] + 0.5 * pw
    py = proposals[:, 1] + 0.5 * ph
    gx = deltas[:, 0] * pw + px
    gy = deltas[:, 1] * ph + py
    gw = torch.exp(deltas[:, 2]) * pw
    gh = torch.exp(deltas[:, 3]) * ph
    return torch.stack([gx - 0.5 * gw, gy - 0.5 * gh,
                        gx + 0.5 * gw, gy + 0.5 * gh], dim=1)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class FastRCNNTrainer:
    """
    Wraps FastRCNN with the hierarchical mini-batch sampling strategy from the paper:
      - N=2 images per mini-batch
      - R/N=64 RoIs per image  (25% fg IoU≥0.5, 75% bg IoU∈[0.1,0.5))
    """

    TRANSFORM = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, num_classes: int = 21, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = FastRCNN(num_classes=num_classes).to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4
        )

    @staticmethod
    def selective_search(image: np.ndarray, max_proposals: int = 2000) -> np.ndarray:
        _, regions = selectivesearch.selective_search(image, scale=500, sigma=0.9, min_size=10)
        boxes = np.array([[r["rect"][0], r["rect"][1],
                           r["rect"][0] + r["rect"][2],
                           r["rect"][1] + r["rect"][3]] for r in regions])
        return np.unique(boxes, axis=0)[:max_proposals]

    @staticmethod
    def _iou(box: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
        x1 = np.maximum(box[0], gt_boxes[:, 0])
        y1 = np.maximum(box[1], gt_boxes[:, 1])
        x2 = np.minimum(box[2], gt_boxes[:, 2])
        y2 = np.minimum(box[3], gt_boxes[:, 3])
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_b = (box[2] - box[0]) * (box[3] - box[1])
        area_g = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        return inter / (area_b + area_g - inter + 1e-6)

    def sample_rois(self, proposals: np.ndarray, gt_boxes: np.ndarray,
                    gt_labels: np.ndarray, n_rois: int = 64,
                    fg_fraction: float = 0.25) -> tuple:
        """
        Sample RoIs with 25% fg (IoU≥0.5) and 75% bg (IoU∈[0.1,0.5)).
        Returns (sampled_proposals, sampled_labels, sampled_targets).
        """
        n_fg = int(n_rois * fg_fraction)
        ious = np.stack([self._iou(p, gt_boxes) for p in proposals])  # (N_prop, N_gt)
        max_iou = ious.max(axis=1)
        best_gt = ious.argmax(axis=1)

        fg_idx = np.where(max_iou >= 0.5)[0]
        bg_idx = np.where((max_iou >= 0.1) & (max_iou < 0.5))[0]

        n_fg = min(n_fg, len(fg_idx))
        n_bg = min(n_rois - n_fg, len(bg_idx))

        fg_idx = np.random.choice(fg_idx, n_fg, replace=False) if n_fg > 0 else fg_idx
        bg_idx = np.random.choice(bg_idx, n_bg, replace=False) if n_bg > 0 else bg_idx
        keep = np.concatenate([fg_idx, bg_idx])

        sampled_props = proposals[keep]
        sampled_labels = np.zeros(len(keep), dtype=np.int64)
        sampled_labels[:n_fg] = gt_labels[best_gt[fg_idx]]

        # Regression targets (only meaningful for fg)
        sampled_targets = np.zeros((len(keep), 4), dtype=np.float32)
        if n_fg > 0:
            sampled_targets[:n_fg] = encode_boxes(
                sampled_props[:n_fg], gt_boxes[best_gt[fg_idx]]
            )
        return sampled_props, sampled_labels, sampled_targets

    def train_step(self, image: np.ndarray, gt_boxes: np.ndarray,
                   gt_labels: np.ndarray) -> float:
        """Single training step for one image."""
        proposals = self.selective_search(image)
        props, labels, targets = self.sample_rois(proposals, gt_boxes, gt_labels)

        img_t = self.TRANSFORM(Image.fromarray(image)).unsqueeze(0).to(self.device)
        # RoIs: [batch_idx, x1, y1, x2, y2]
        rois = torch.zeros(len(props), 5, dtype=torch.float32, device=self.device)
        rois[:, 1:] = torch.from_numpy(props.astype(np.float32)).to(self.device)

        labels_t  = torch.from_numpy(labels).to(self.device)
        targets_t = torch.from_numpy(targets).to(self.device)

        self.optimizer.zero_grad()
        cls_logits, bbox_pred = self.model(img_t, rois)
        loss = fast_rcnn_loss(cls_logits, bbox_pred, labels_t, targets_t)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    @torch.no_grad()
    def detect(self, image: np.ndarray, score_thresh: float = 0.5,
               nms_thresh: float = 0.3):
        """Run inference on a single image."""
        proposals = self.selective_search(image)
        img_t = self.TRANSFORM(Image.fromarray(image)).unsqueeze(0).to(self.device)
        rois = torch.zeros(len(proposals), 5, dtype=torch.float32, device=self.device)
        rois[:, 1:] = torch.from_numpy(proposals.astype(np.float32)).to(self.device)

        self.model.eval()
        cls_logits, bbox_pred = self.model(img_t, rois)
        probs = F.softmax(cls_logits, dim=1)  # (N, K+1)

        all_boxes, all_scores, all_cls = [], [], []
        for k in range(1, self.model.num_classes):
            scores_k = probs[:, k].cpu().numpy()
            keep = scores_k > score_thresh
            if keep.sum() == 0:
                continue
            deltas = bbox_pred[keep, 4 * k: 4 * k + 4]
            props_t = torch.from_numpy(proposals[keep].astype(np.float32)).to(self.device)
            boxes_k = decode_boxes(props_t, deltas).cpu().numpy()
            scores_k = scores_k[keep]
            keep_nms = _nms(boxes_k, scores_k, nms_thresh)
            all_boxes.append(boxes_k[keep_nms])
            all_scores.append(scores_k[keep_nms])
            all_cls.append(np.full(len(keep_nms), k))

        if not all_boxes:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
        return np.concatenate(all_boxes), np.concatenate(all_scores), np.concatenate(all_cls)


# ---------------------------------------------------------------------------
# NMS utility
# ---------------------------------------------------------------------------

def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=int)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        ix1 = np.maximum(x1[i], x1[order[1:]])
        iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]])
        iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return np.array(keep)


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
    return img, np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import torchvision.datasets as D

    DATA_ROOT  = "./data"
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_EPOCHS = 1

    dataset = D.VOCDetection(DATA_ROOT, year='2007', image_set='trainval', download=True)

    # ---- Limit to 1000 examples ----------------------------------------
    # To train on the full dataset, comment out the next line.
    dataset = torch.utils.data.Subset(dataset, range(1000))
    # --------------------------------------------------------------------

    trainer = FastRCNNTrainer(num_classes=21, device=DEVICE)

    print(f"Training Fast R-CNN on {len(dataset)} VOC 2007 images...")
    for epoch in range(NUM_EPOCHS):
        total_loss = 0.0
        for i, item in enumerate(dataset):
            parsed = load_voc_sample(item)
            if parsed is None:
                continue
            img, gt_boxes, gt_labels = parsed
            try:
                loss = trainer.train_step(img, gt_boxes, gt_labels)
                total_loss += loss
            except Exception as e:
                print(f"  Skipping image {i}: {e}")
                continue
            if (i + 1) % 100 == 0:
                print(f"  Epoch {epoch+1} [{i+1}/{len(dataset)}] avg loss: {total_loss/(i+1):.4f}")
        print(f"Epoch {epoch+1} done. Avg loss: {total_loss/len(dataset):.4f}")

    # --- Quick detection on first image ---
    parsed = load_voc_sample(dataset[0])
    if parsed:
        img, _, _ = parsed
        boxes, scores, cls_ids = trainer.detect(img)
        print(f"Detections on first image: {len(boxes)}")
        for b, s, c in zip(boxes[:5], scores[:5], cls_ids[:5]):
            print(f"  {VOC_CLASSES[c-1]}: score={s:.2f} box={b.astype(int)}")
