"""
Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks
Ren et al., 2015 — https://arxiv.org/abs/1506.01497

Key improvement over Fast R-CNN:
  - Replaces Selective Search with a Region Proposal Network (RPN) that shares
    convolutional features with the detection head — making proposals nearly free.
  - End-to-end trainable (4-step alternating training to share conv layers).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# Anchor generation
# ---------------------------------------------------------------------------

def generate_anchors(feat_h: int, feat_w: int, stride: int = 16,
                     scales: tuple = (128, 256, 512),
                     ratios: tuple = (0.5, 1.0, 2.0)) -> torch.Tensor:
    """
    Generate all anchors for a feature map of size (feat_h, feat_w).

    For each of the feat_h * feat_w locations and each of the k=9 anchor
    templates (3 scales × 3 ratios), produce a box [x1, y1, x2, y2] in
    original image pixel coordinates.

    Returns: (feat_h * feat_w * k, 4)
    """
    k = len(scales) * len(ratios)
    # Base anchors centred at (0,0)
    base_anchors = []
    for scale in scales:
        for ratio in ratios:
            w = scale * np.sqrt(1.0 / ratio)
            h = scale * np.sqrt(ratio)
            base_anchors.append([-w / 2, -h / 2, w / 2, h / 2])
    base_anchors = np.array(base_anchors, dtype=np.float32)  # (k, 4)

    # Shifts for every feature-map location
    shift_x = np.arange(0, feat_w) * stride + stride // 2
    shift_y = np.arange(0, feat_h) * stride + stride // 2
    sx, sy = np.meshgrid(shift_x, shift_y)
    shifts = np.stack([sx.ravel(), sy.ravel(), sx.ravel(), sy.ravel()], axis=1)  # (H*W, 4)

    # All anchors: (H*W, k, 4)
    anchors = base_anchors[None, :, :] + shifts[:, None, :]
    return torch.from_numpy(anchors.reshape(-1, 4))  # (H*W*k, 4)


# ---------------------------------------------------------------------------
# Region Proposal Network
# ---------------------------------------------------------------------------

class RPN(nn.Module):
    """
    Region Proposal Network (Section 3 of the paper).

    Slides a 3×3 conv window over the shared feature map.
    At each location predicts k=9 objectness scores and 4k box offsets.

    Architecture:
        shared_feat → 3×3 conv (512-d) → ReLU
                    → 1×1 conv → 2k cls scores   (object / not-object)
                    → 1×1 conv → 4k bbox offsets
    """

    def __init__(self, in_channels: int = 512, mid_channels: int = 512, k: int = 9):
        super().__init__()
        self.k = k
        self.conv = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        self.cls_head = nn.Conv2d(mid_channels, 2 * k, kernel_size=1)   # 2k: obj / not-obj
        self.reg_head = nn.Conv2d(mid_channels, 4 * k, kernel_size=1)   # 4k: box offsets

        for layer in [self.conv, self.cls_head, self.reg_head]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.constant_(layer.bias, 0)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (1, C, H, W) shared feature map
        Returns:
            rpn_cls: (1, 2k, H, W) — objectness logits
            rpn_reg: (1, 4k, H, W) — box deltas
        """
        x = F.relu(self.conv(x))
        return self.cls_head(x), self.reg_head(x)


# ---------------------------------------------------------------------------
# RoI Pooling (same as Fast R-CNN)
# ---------------------------------------------------------------------------

class RoIPool(nn.Module):
    def __init__(self, output_size: tuple[int, int] = (7, 7), spatial_scale: float = 1 / 16):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, feature_map: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
        out_h, out_w = self.output_size
        N = rois.shape[0]
        C, H, W = feature_map.shape[1:]
        output = torch.zeros(N, C, out_h, out_w, device=feature_map.device)
        for i, roi in enumerate(rois):
            x1 = int(roi[1].item() * self.spatial_scale)
            y1 = int(roi[2].item() * self.spatial_scale)
            x2 = max(int(roi[3].item() * self.spatial_scale), x1 + 1)
            y2 = max(int(roi[4].item() * self.spatial_scale), y1 + 1)
            roi_h, roi_w = y2 - y1, x2 - x1
            for ph in range(out_h):
                for pw in range(out_w):
                    hs = y1 + int(ph * roi_h / out_h)
                    he = y1 + int((ph + 1) * roi_h / out_h)
                    ws = x1 + int(pw * roi_w / out_w)
                    we = x1 + int((pw + 1) * roi_w / out_w)
                    hs, he = min(max(hs, 0), H), min(max(he, 1), H)
                    ws, we = min(max(ws, 0), W), min(max(we, 1), W)
                    cell = feature_map[0, :, hs:he, ws:we]
                    if cell.numel() > 0:
                        output[i, :, ph, pw] = cell.flatten(1).max(dim=1).values
        return output


# ---------------------------------------------------------------------------
# Detection head (same FC structure as Fast R-CNN)
# ---------------------------------------------------------------------------

class DetectionHead(nn.Module):
    def __init__(self, num_classes: int = 21):
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Sequential(
            nn.Linear(25088, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
            nn.Linear(4096, 4096),  nn.ReLU(inplace=True), nn.Dropout(0.5),
        )
        self.cls_head = nn.Linear(4096, num_classes)
        self.reg_head = nn.Linear(4096, num_classes * 4)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.normal_(self.reg_head.weight, std=0.001)
        nn.init.constant_(self.cls_head.bias, 0)
        nn.init.constant_(self.reg_head.bias, 0)

    def forward(self, x: torch.Tensor):
        x = self.fc(x.flatten(1))
        return self.cls_head(x), self.reg_head(x)


# ---------------------------------------------------------------------------
# Full Faster R-CNN model
# ---------------------------------------------------------------------------

class FasterRCNN(nn.Module):
    """
    Faster R-CNN with VGG16 backbone.

    Shared conv layers → RPN → proposals → RoI Pooling → Detection Head
    """

    def __init__(self, num_classes: int = 21, pretrained: bool = True,
                 stride: int = 16,
                 anchor_scales: tuple = (128, 256, 512),
                 anchor_ratios: tuple = (0.5, 1.0, 2.0)):
        super().__init__()
        self.stride = stride
        self.anchor_scales = anchor_scales
        self.anchor_ratios = anchor_ratios
        self.k = len(anchor_scales) * len(anchor_ratios)

        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
        # Shared backbone: VGG16 conv layers (drop last MaxPool)
        self.backbone = vgg.features[:-1]

        self.rpn = RPN(in_channels=512, mid_channels=512, k=self.k)
        self.roi_pool = RoIPool(output_size=(7, 7), spatial_scale=1 / stride)
        self.det_head = DetectionHead(num_classes=num_classes)

    def forward(self, image: torch.Tensor, gt_boxes: torch.Tensor = None,
                gt_labels: torch.Tensor = None):
        """
        Training: pass gt_boxes and gt_labels to compute losses.
        Inference: omit gt_boxes / gt_labels; returns (boxes, scores, class_ids).
        """
        feat = self.backbone(image)                          # (1, 512, H/16, W/16)
        _, _, fh, fw = feat.shape
        rpn_cls, rpn_reg = self.rpn(feat)                   # (1,2k,H,W), (1,4k,H,W)

        anchors = generate_anchors(fh, fw, self.stride,
                                   self.anchor_scales, self.anchor_ratios).to(image.device)

        if self.training and gt_boxes is not None:
            return self._forward_train(feat, rpn_cls, rpn_reg, anchors,
                                       gt_boxes, gt_labels, image.shape)
        else:
            return self._forward_test(feat, rpn_cls, rpn_reg, anchors, image.shape)

    # ------------------------------------------------------------------
    # Training forward
    # ------------------------------------------------------------------

    def _forward_train(self, feat, rpn_cls, rpn_reg, anchors,
                       gt_boxes, gt_labels, img_shape):
        img_h, img_w = img_shape[2], img_shape[3]

        # --- RPN targets ---
        rpn_cls_targets, rpn_reg_targets, rpn_mask = self._rpn_targets(
            anchors, gt_boxes, img_h, img_w)

        # --- RPN loss ---
        rpn_cls_flat = rpn_cls.permute(0, 2, 3, 1).reshape(-1, 2)
        rpn_reg_flat = rpn_reg.permute(0, 2, 3, 1).reshape(-1, 4)

        valid = rpn_mask != -1
        L_rpn_cls = F.cross_entropy(rpn_cls_flat[valid], rpn_cls_targets[valid])

        pos = rpn_mask == 1
        L_rpn_reg = smooth_l1_loss(rpn_reg_flat[pos], rpn_reg_targets[pos]).mean() \
            if pos.sum() > 0 else rpn_reg_flat.sum() * 0

        # --- Generate proposals from RPN ---
        proposals = self._decode_proposals(anchors, rpn_reg_flat.detach(),
                                           img_h, img_w, n_pre_nms=2000, n_post_nms=2000)

        # --- Sample RoIs for detection head ---
        rois, det_labels, det_targets = self._sample_rois(
            proposals, gt_boxes, gt_labels)

        rois_t = torch.zeros(len(rois), 5, device=feat.device)
        rois_t[:, 1:] = torch.from_numpy(rois.astype(np.float32)).to(feat.device)

        pooled = self.roi_pool(feat, rois_t)
        cls_logits, bbox_pred = self.det_head(pooled)

        det_labels_t  = torch.from_numpy(det_labels).to(feat.device)
        det_targets_t = torch.from_numpy(det_targets.astype(np.float32)).to(feat.device)
        L_det = fast_rcnn_loss(cls_logits, bbox_pred, det_labels_t, det_targets_t)

        return L_rpn_cls + L_rpn_reg + L_det

    # ------------------------------------------------------------------
    # Inference forward
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _forward_test(self, feat, rpn_cls, rpn_reg, anchors, img_shape):
        img_h, img_w = img_shape[2], img_shape[3]
        rpn_reg_flat = rpn_reg.permute(0, 2, 3, 1).reshape(-1, 4)
        proposals = self._decode_proposals(anchors, rpn_reg_flat,
                                           img_h, img_w, n_pre_nms=6000, n_post_nms=300)

        rois_t = torch.zeros(len(proposals), 5, device=feat.device)
        rois_t[:, 1:] = torch.from_numpy(proposals.astype(np.float32)).to(feat.device)

        pooled = self.roi_pool(feat, rois_t)
        cls_logits, bbox_pred = self.det_head(pooled)
        probs = F.softmax(cls_logits, dim=1).cpu().numpy()
        bbox_pred = bbox_pred.cpu().numpy()

        all_boxes, all_scores, all_cls = [], [], []
        for k in range(1, self.det_head.num_classes):
            scores_k = probs[:, k]
            keep = scores_k > 0.5
            if keep.sum() == 0:
                continue
            deltas = bbox_pred[keep, 4 * k: 4 * k + 4]
            boxes_k = _decode_boxes(proposals[keep], deltas)
            keep_nms = _nms(boxes_k, scores_k[keep], 0.3)
            all_boxes.append(boxes_k[keep_nms])
            all_scores.append(scores_k[keep][keep_nms])
            all_cls.append(np.full(len(keep_nms), k))

        if not all_boxes:
            return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
        return np.concatenate(all_boxes), np.concatenate(all_scores), np.concatenate(all_cls)

    # ------------------------------------------------------------------
    # RPN helpers
    # ------------------------------------------------------------------

    def _rpn_targets(self, anchors: torch.Tensor, gt_boxes: torch.Tensor,
                     img_h: int, img_w: int):
        """
        Assign each anchor a label: 1 (positive), 0 (negative), -1 (ignore).
        Positive: IoU > 0.7 with any GT, or highest IoU anchor for each GT.
        Negative: IoU < 0.3 with all GT.
        Sample 256 anchors, up to 1:1 pos:neg ratio.
        """
        A = anchors.numpy()
        G = gt_boxes.cpu().numpy()

        # Clip anchors to image and discard cross-boundary ones
        inside = ((A[:, 0] >= 0) & (A[:, 1] >= 0) &
                  (A[:, 2] <= img_w) & (A[:, 3] <= img_h))
        inside_idx = np.where(inside)[0]
        A_in = A[inside_idx]

        ious = _batch_iou(A_in, G)                    # (N_in, N_gt)
        max_iou = ious.max(axis=1)
        best_gt = ious.argmax(axis=1)

        labels = np.full(len(A), -1, dtype=np.int64)
        labels_in = np.full(len(A_in), -1, dtype=np.int64)
        labels_in[max_iou < 0.3] = 0
        labels_in[max_iou > 0.7] = 1
        # Highest IoU anchor for each GT is always positive
        for j in range(G.shape[0]):
            labels_in[ious[:, j].argmax()] = 1

        # Sample 256 anchors
        pos_idx = np.where(labels_in == 1)[0]
        neg_idx = np.where(labels_in == 0)[0]
        n_pos = min(128, len(pos_idx))
        n_neg = min(256 - n_pos, len(neg_idx))
        if len(pos_idx) > n_pos:
            labels_in[np.random.choice(pos_idx, len(pos_idx) - n_pos, replace=False)] = -1
        if len(neg_idx) > n_neg:
            labels_in[np.random.choice(neg_idx, len(neg_idx) - n_neg, replace=False)] = -1

        labels[inside_idx] = labels_in

        # Regression targets for positive anchors
        reg_targets = np.zeros((len(A), 4), dtype=np.float32)
        pos_in = np.where(labels_in == 1)[0]
        if len(pos_in) > 0:
            reg_targets[inside_idx[pos_in]] = _encode_boxes(
                A_in[pos_in], G[best_gt[pos_in]])

        return (torch.from_numpy(labels),
                torch.from_numpy(reg_targets),
                torch.from_numpy(labels))

    def _decode_proposals(self, anchors: torch.Tensor, rpn_reg: torch.Tensor,
                          img_h: int, img_w: int,
                          n_pre_nms: int = 2000, n_post_nms: int = 300) -> np.ndarray:
        """Decode RPN deltas → boxes, clip, NMS, return top proposals."""
        A = anchors.cpu().numpy()
        D = rpn_reg.cpu().numpy()
        boxes = _decode_boxes(A, D)
        # Clip to image
        boxes[:, 0] = np.clip(boxes[:, 0], 0, img_w)
        boxes[:, 1] = np.clip(boxes[:, 1], 0, img_h)
        boxes[:, 2] = np.clip(boxes[:, 2], 0, img_w)
        boxes[:, 3] = np.clip(boxes[:, 3], 0, img_h)
        # Remove tiny boxes
        ws = boxes[:, 2] - boxes[:, 0]
        hs = boxes[:, 3] - boxes[:, 1]
        keep = (ws >= 16) & (hs >= 16)
        boxes = boxes[keep]
        # Score by objectness (use raw reg norm as proxy; in practice use cls scores)
        scores = np.linalg.norm(D[keep], axis=1)
        order = scores.argsort()[::-1][:n_pre_nms]
        boxes = boxes[order]
        scores = scores[order]
        keep_nms = _nms(boxes, scores, iou_thresh=0.7)[:n_post_nms]
        return boxes[keep_nms]

    def _sample_rois(self, proposals: np.ndarray, gt_boxes: torch.Tensor,
                     gt_labels: torch.Tensor, n_rois: int = 128):
        """Sample 128 RoIs: 25% fg (IoU≥0.5), 75% bg (IoU∈[0.1,0.5))."""
        G = gt_boxes.cpu().numpy()
        L = gt_labels.cpu().numpy()
        ious = _batch_iou(proposals, G)
        max_iou = ious.max(axis=1)
        best_gt = ious.argmax(axis=1)

        fg_idx = np.where(max_iou >= 0.5)[0]
        bg_idx = np.where((max_iou >= 0.1) & (max_iou < 0.5))[0]
        n_fg = min(int(n_rois * 0.25), len(fg_idx))
        n_bg = min(n_rois - n_fg, len(bg_idx))
        fg_idx = np.random.choice(fg_idx, n_fg, replace=False) if n_fg > 0 else fg_idx
        bg_idx = np.random.choice(bg_idx, n_bg, replace=False) if n_bg > 0 else bg_idx
        keep = np.concatenate([fg_idx, bg_idx])

        sampled = proposals[keep]
        labels = np.zeros(len(keep), dtype=np.int64)
        labels[:n_fg] = L[best_gt[fg_idx]]
        targets = np.zeros((len(keep), 4), dtype=np.float32)
        if n_fg > 0:
            targets[:n_fg] = _encode_boxes(sampled[:n_fg], G[best_gt[fg_idx]])
        return sampled, labels, targets


# ---------------------------------------------------------------------------
# Losses and box utilities
# ---------------------------------------------------------------------------

def smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - target)
    return torch.where(diff < 1, 0.5 * diff ** 2, diff - 0.5)


def fast_rcnn_loss(cls_logits, bbox_pred, labels, bbox_targets, lam=1.0):
    L_cls = F.cross_entropy(cls_logits, labels)
    fg = labels > 0
    if fg.sum() == 0:
        return L_cls
    fg_labels = labels[fg]
    idx = torch.stack([4 * fg_labels + i for i in range(4)], dim=1)
    pred_fg = bbox_pred[fg].gather(1, idx)
    L_loc = smooth_l1_loss(pred_fg, bbox_targets[fg]).mean()
    return L_cls + lam * L_loc


def _encode_boxes(proposals: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    pw = proposals[:, 2] - proposals[:, 0]; ph = proposals[:, 3] - proposals[:, 1]
    px = proposals[:, 0] + 0.5 * pw;       py = proposals[:, 1] + 0.5 * ph
    gw = gt_boxes[:, 2] - gt_boxes[:, 0];  gh = gt_boxes[:, 3] - gt_boxes[:, 1]
    gx = gt_boxes[:, 0] + 0.5 * gw;        gy = gt_boxes[:, 1] + 0.5 * gh
    return np.stack([(gx - px) / pw, (gy - py) / ph,
                     np.log(gw / pw), np.log(gh / ph)], axis=1)


def _decode_boxes(proposals: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    pw = proposals[:, 2] - proposals[:, 0]; ph = proposals[:, 3] - proposals[:, 1]
    px = proposals[:, 0] + 0.5 * pw;       py = proposals[:, 1] + 0.5 * ph
    gx = deltas[:, 0] * pw + px;           gy = deltas[:, 1] * ph + py
    gw = np.exp(deltas[:, 2]) * pw;        gh = np.exp(deltas[:, 3]) * ph
    return np.stack([gx - 0.5 * gw, gy - 0.5 * gh,
                     gx + 0.5 * gw, gy + 0.5 * gh], axis=1)


def _batch_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """(N, 4) × (M, 4) → (N, M) IoU matrix."""
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-6)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.array([], dtype=int)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        ix1 = np.maximum(x1[i], x1[order[1:]]); iy1 = np.maximum(y1[i], y1[order[1:]])
        ix2 = np.minimum(x2[i], x2[order[1:]]); iy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return np.array(keep)


# ---------------------------------------------------------------------------
# Trainer (4-step alternating training)
# ---------------------------------------------------------------------------

class FasterRCNNTrainer:
    """
    Implements the 4-step alternating training procedure from the paper:
      Step 1: Train RPN from ImageNet init.
      Step 2: Train Fast R-CNN detector using Step-1 proposals.
      Step 3: Re-init RPN from Step-2 weights; freeze shared conv; fine-tune RPN layers only.
      Step 4: Freeze shared conv; fine-tune detection head only.

    For simplicity this trainer exposes a single joint training step that
    approximates the alternating procedure by training both heads together.
    """

    TRANSFORM = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, num_classes: int = 21, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = FasterRCNN(num_classes=num_classes).to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-4
        )

    def train_step(self, image: np.ndarray, gt_boxes: np.ndarray,
                   gt_labels: np.ndarray) -> float:
        img_t = self.TRANSFORM(Image.fromarray(image)).unsqueeze(0).to(self.device)
        gt_boxes_t  = torch.from_numpy(gt_boxes.astype(np.float32)).to(self.device)
        gt_labels_t = torch.from_numpy(gt_labels.astype(np.int64)).to(self.device)

        self.model.train()
        self.optimizer.zero_grad()
        loss = self.model(img_t, gt_boxes_t, gt_labels_t)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def detect(self, image: np.ndarray):
        self.model.eval()
        img_t = self.TRANSFORM(Image.fromarray(image)).unsqueeze(0).to(self.device)
        return self.model(img_t)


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

    trainer = FasterRCNNTrainer(num_classes=21, device=DEVICE)

    print(f"Training Faster R-CNN on {len(dataset)} VOC 2007 images...")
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
