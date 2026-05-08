"""
Mask R-CNN
He et al., 2017 — https://arxiv.org/abs/1703.06870

Key improvements over Faster R-CNN:
  - RoIAlign replaces RoI Pooling: eliminates quantization errors via bilinear
    interpolation, critical for pixel-accurate mask prediction.
  - Adds a third parallel branch to the detection head: a small FCN that
    predicts a binary segmentation mask per class per RoI.
  - Multi-task loss: L_cls + L_box + L_mask (mask loss is avg binary cross-entropy).
  - Mask branch uses sigmoid (not softmax) — K independent binary masks,
    one per class. Only the predicted class mask is used at inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import numpy as np
from PIL import Image


# ---------------------------------------------------------------------------
# RoIAlign
# ---------------------------------------------------------------------------

class RoIAlign(nn.Module):
    """
    RoIAlign (Section 3 of the paper).

    Unlike RoI Pooling, RoIAlign:
      1. Does NOT quantize the RoI boundaries (uses exact floating-point coords).
      2. Samples 4 points per bin via bilinear interpolation from the feature map.
      3. Averages the 4 sampled values per bin.

    This eliminates the ~1-pixel misalignment that hurts mask quality.

    Args:
        output_size:   (H, W) of the pooled output.
        spatial_scale: feature-map pixel / image pixel (e.g. 1/16 for stride-16).
        sampling_ratio: number of sample points per bin side (paper uses 2 → 4 pts).
    """

    def __init__(self, output_size: tuple[int, int] = (14, 14),
                 spatial_scale: float = 1 / 16,
                 sampling_ratio: int = 2):
        super().__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio

    def forward(self, feature_map: torch.Tensor, rois: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feature_map: (1, C, H, W)
            rois:        (N, 5) — [batch_idx, x1, y1, x2, y2] in image coords
        Returns:
            (N, C, out_H, out_W)
        """
        out_h, out_w = self.output_size
        sr = self.sampling_ratio
        N = rois.shape[0]
        C, H, W = feature_map.shape[1:]
        output = torch.zeros(N, C, out_h, out_w, device=feature_map.device,
                             dtype=feature_map.dtype)

        for i in range(N):
            # Map RoI to feature-map coordinates (no quantization)
            x1 = rois[i, 1].item() * self.spatial_scale
            y1 = rois[i, 2].item() * self.spatial_scale
            x2 = rois[i, 3].item() * self.spatial_scale
            y2 = rois[i, 4].item() * self.spatial_scale

            roi_w = x2 - x1
            roi_h = y2 - y1
            bin_w = roi_w / out_w
            bin_h = roi_h / out_h

            for ph in range(out_h):
                for pw in range(out_w):
                    # Sample sr×sr points uniformly inside this bin
                    samples = []
                    for iy in range(sr):
                        for ix in range(sr):
                            # Exact (non-quantized) sample coordinates
                            sy = y1 + ph * bin_h + (iy + 0.5) * bin_h / sr
                            sx = x1 + pw * bin_w + (ix + 0.5) * bin_w / sr
                            samples.append(
                                _bilinear_interpolate(feature_map[0], sx, sy, H, W)
                            )
                    # Average the sr² samples
                    output[i, :, ph, pw] = torch.stack(samples).mean(dim=0)

        return output


def _bilinear_interpolate(feat: torch.Tensor, x: float, y: float,
                           H: int, W: int) -> torch.Tensor:
    """
    Bilinear interpolation of feat (C, H, W) at continuous position (x, y).
    Clamps out-of-bounds coordinates to the feature map boundary.
    """
    x = max(0.0, min(x, W - 1.0))
    y = max(0.0, min(y, H - 1.0))

    x0, y0 = int(x), int(y)
    x1, y1 = min(x0 + 1, W - 1), min(y0 + 1, H - 1)

    dx, dy = x - x0, y - y0

    # Four corners
    q00 = feat[:, y0, x0]
    q01 = feat[:, y0, x1]
    q10 = feat[:, y1, x0]
    q11 = feat[:, y1, x1]

    return (q00 * (1 - dx) * (1 - dy) +
            q01 * dx       * (1 - dy) +
            q10 * (1 - dx) * dy       +
            q11 * dx       * dy)


# ---------------------------------------------------------------------------
# Backbone: ResNet-50 with FPN
# ---------------------------------------------------------------------------

class FPN(nn.Module):
    """
    Feature Pyramid Network on top of ResNet-50.
    Produces P2–P5 (all 256 channels) from C2–C5.
    RoIs are assigned to pyramid levels by their scale.
    """

    def __init__(self, out_channels: int = 256, pretrained: bool = True):
        super().__init__()
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None)

        # Bottom-up pathway (ResNet stages)
        self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = resnet.layer1   # C2, stride 4,  256 ch
        self.layer2 = resnet.layer2   # C3, stride 8,  512 ch
        self.layer3 = resnet.layer3   # C4, stride 16, 1024 ch
        self.layer4 = resnet.layer4   # C5, stride 32, 2048 ch

        # Lateral 1×1 convs
        self.lat2 = nn.Conv2d(256,  out_channels, 1)
        self.lat3 = nn.Conv2d(512,  out_channels, 1)
        self.lat4 = nn.Conv2d(1024, out_channels, 1)
        self.lat5 = nn.Conv2d(2048, out_channels, 1)

        # Output 3×3 convs (smooth aliasing from upsampling)
        self.out2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out3 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out4 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.out5 = nn.Conv2d(out_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> dict:
        x = self.layer0(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        # Top-down pathway
        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode='nearest')
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='nearest')
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='nearest')

        return {
            'p2': self.out2(p2),   # stride 4
            'p3': self.out3(p3),   # stride 8
            'p4': self.out4(p4),   # stride 16
            'p5': self.out5(p5),   # stride 32
        }


# ---------------------------------------------------------------------------
# RPN (same structure as Faster R-CNN, applied per FPN level)
# ---------------------------------------------------------------------------

class RPN(nn.Module):
    """
    RPN head shared across all FPN levels.
    At each level uses 3 aspect ratios; scale is implicit in the FPN level.
    """

    def __init__(self, in_channels: int = 256, k: int = 3):
        super().__init__()
        self.k = k
        self.conv     = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.cls_head = nn.Conv2d(in_channels, 2 * k, 1)
        self.reg_head = nn.Conv2d(in_channels, 4 * k, 1)
        for m in [self.conv, self.cls_head, self.reg_head]:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.conv(x))
        return self.cls_head(x), self.reg_head(x)


# ---------------------------------------------------------------------------
# Detection head (box + class)
# ---------------------------------------------------------------------------

class DetectionHead(nn.Module):
    """
    Two FC layers → cls + bbox branches.
    Input: RoIAlign output (256, 7, 7) → flattened to 12544.
    """

    def __init__(self, in_dim: int = 256 * 7 * 7, num_classes: int = 81):
        super().__init__()
        self.num_classes = num_classes
        self.fc = nn.Sequential(
            nn.Linear(in_dim, 1024), nn.ReLU(inplace=True),
            nn.Linear(1024, 1024),   nn.ReLU(inplace=True),
        )
        self.cls_head = nn.Linear(1024, num_classes)
        self.reg_head = nn.Linear(1024, num_classes * 4)
        nn.init.normal_(self.cls_head.weight, std=0.01)
        nn.init.normal_(self.reg_head.weight, std=0.001)
        nn.init.constant_(self.cls_head.bias, 0)
        nn.init.constant_(self.reg_head.bias, 0)

    def forward(self, x: torch.Tensor):
        x = self.fc(x.flatten(1))
        return self.cls_head(x), self.reg_head(x)


# ---------------------------------------------------------------------------
# Mask head — small FCN
# ---------------------------------------------------------------------------

class MaskHead(nn.Module):
    """
    Mask branch (Section 3.1 of the paper).

    Architecture (ResNet-FPN variant):
        4 × (3×3 conv, 256 ch, ReLU)
        → 2×2 deconv stride 2  (upsample 14×14 → 28×28)
        → 1×1 conv → K binary masks  (sigmoid at inference)

    Outputs K independent binary masks per RoI (one per class).
    At inference only the predicted class mask is used.
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 81):
        super().__init__()
        layers = []
        for _ in range(4):
            layers += [nn.Conv2d(in_channels, in_channels, 3, padding=1), nn.ReLU(inplace=True)]
        self.convs   = nn.Sequential(*layers)
        self.deconv  = nn.ConvTranspose2d(in_channels, in_channels, kernel_size=2, stride=2)
        self.out     = nn.Conv2d(in_channels, num_classes, 1)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (N, 256, 14, 14) — RoIAlign output for mask branch
        Returns:
            (N, K, 28, 28) — raw logits; apply sigmoid for probabilities
        """
        x = self.convs(x)
        x = F.relu(self.deconv(x))
        return self.out(x)


# ---------------------------------------------------------------------------
# Full Mask R-CNN model
# ---------------------------------------------------------------------------

class MaskRCNN(nn.Module):
    """
    Mask R-CNN with ResNet-50-FPN backbone.

    Forward pass (training):
        Returns dict of losses: rpn_cls, rpn_reg, det_cls, det_reg, mask

    Forward pass (inference):
        Returns (boxes, scores, class_ids, masks)
    """

    # FPN level → anchor scale (area in original image pixels)
    LEVEL_SCALES = {'p2': 32, 'p3': 64, 'p4': 128, 'p5': 256}
    LEVEL_STRIDES = {'p2': 4, 'p3': 8, 'p4': 16, 'p5': 32}
    ANCHOR_RATIOS = (0.5, 1.0, 2.0)   # k=3 per level

    def __init__(self, num_classes: int = 81, pretrained: bool = True):
        super().__init__()
        self.num_classes = num_classes
        self.fpn = FPN(out_channels=256, pretrained=pretrained)
        self.rpn = RPN(in_channels=256, k=len(self.ANCHOR_RATIOS))

        # Box head: RoIAlign 7×7
        self.roi_align_box  = RoIAlign(output_size=(7, 7),  spatial_scale=1/16)
        # Mask head: RoIAlign 14×14
        self.roi_align_mask = RoIAlign(output_size=(14, 14), spatial_scale=1/16)

        self.det_head  = DetectionHead(in_dim=256 * 7 * 7,  num_classes=num_classes)
        self.mask_head = MaskHead(in_channels=256, num_classes=num_classes)

    def forward(self, image: torch.Tensor,
                gt_boxes: torch.Tensor = None,
                gt_labels: torch.Tensor = None,
                gt_masks: torch.Tensor = None):
        fpn_feats = self.fpn(image)

        # Use P4 (stride 16) as the representative feature map for RPN + RoI ops
        # (a full implementation would run RPN on all levels)
        feat = fpn_feats['p4']
        _, _, fh, fw = feat.shape

        rpn_cls, rpn_reg = self.rpn(feat)
        anchors = _generate_anchors(fh, fw, stride=16,
                                    scale=self.LEVEL_SCALES['p4'],
                                    ratios=self.ANCHOR_RATIOS).to(image.device)

        if self.training and gt_boxes is not None:
            return self._forward_train(feat, rpn_cls, rpn_reg, anchors,
                                       gt_boxes, gt_labels, gt_masks, image.shape)
        else:
            return self._forward_test(feat, rpn_cls, rpn_reg, anchors, image.shape)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _forward_train(self, feat, rpn_cls, rpn_reg, anchors,
                       gt_boxes, gt_labels, gt_masks, img_shape):
        img_h, img_w = img_shape[2], img_shape[3]
        G = gt_boxes.cpu().numpy()
        L = gt_labels.cpu().numpy()

        # RPN targets & loss
        cls_tgt, reg_tgt, mask_flag = _rpn_targets(anchors.cpu().numpy(), G, img_h, img_w)
        rpn_cls_flat = rpn_cls.permute(0, 2, 3, 1).reshape(-1, 2)
        rpn_reg_flat = rpn_reg.permute(0, 2, 3, 1).reshape(-1, 4)
        valid = mask_flag != -1
        L_rpn_cls = F.cross_entropy(rpn_cls_flat[valid],
                                    torch.from_numpy(cls_tgt[valid]).to(feat.device))
        pos = mask_flag == 1
        L_rpn_reg = (_smooth_l1(rpn_reg_flat[pos],
                                torch.from_numpy(reg_tgt[pos]).to(feat.device)).mean()
                     if pos.sum() > 0 else rpn_reg_flat.sum() * 0)

        # Proposals → sample RoIs
        proposals = _decode_proposals(anchors.cpu().numpy(),
                                      rpn_reg_flat.detach().cpu().numpy(),
                                      img_h, img_w)
        rois, det_labels, det_targets, roi_gt_idx = _sample_rois(proposals, G, L)

        rois_t = torch.zeros(len(rois), 5, device=feat.device)
        rois_t[:, 1:] = torch.from_numpy(rois.astype(np.float32)).to(feat.device)

        # Detection head
        pooled_box = self.roi_align_box(feat, rois_t)
        cls_logits, bbox_pred = self.det_head(pooled_box)
        det_labels_t  = torch.from_numpy(det_labels).to(feat.device)
        det_targets_t = torch.from_numpy(det_targets.astype(np.float32)).to(feat.device)
        L_det_cls, L_det_reg = _det_loss(cls_logits, bbox_pred, det_labels_t, det_targets_t)

        # Mask head — only on foreground RoIs
        fg_mask = det_labels > 0
        L_mask = feat.sum() * 0  # default zero
        if fg_mask.sum() > 0 and gt_masks is not None:
            fg_rois_t = rois_t[fg_mask]
            pooled_mask = self.roi_align_mask(feat, fg_rois_t)
            mask_logits = self.mask_head(pooled_mask)   # (N_fg, K, 28, 28)

            # Build mask targets: resize GT mask to 28×28 for each fg RoI
            fg_labels = det_labels[fg_mask]
            fg_gt_idx = roi_gt_idx[fg_mask]
            mask_targets = _build_mask_targets(
                rois[fg_mask], gt_masks.cpu().numpy(), fg_gt_idx, size=28)
            mask_targets_t = torch.from_numpy(mask_targets).to(feat.device)

            # Select the mask for the GT class of each RoI
            fg_labels_t = torch.from_numpy(fg_labels).to(feat.device)
            pred_masks = mask_logits[torch.arange(len(fg_labels_t)), fg_labels_t - 1]
            L_mask = F.binary_cross_entropy_with_logits(pred_masks, mask_targets_t)

        return {
            'rpn_cls': L_rpn_cls, 'rpn_reg': L_rpn_reg,
            'det_cls': L_det_cls, 'det_reg': L_det_reg,
            'mask':    L_mask,
        }

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _forward_test(self, feat, rpn_cls, rpn_reg, anchors, img_shape):
        img_h, img_w = img_shape[2], img_shape[3]
        rpn_reg_flat = rpn_reg.permute(0, 2, 3, 1).reshape(-1, 4)
        proposals = _decode_proposals(anchors.cpu().numpy(),
                                      rpn_reg_flat.cpu().numpy(),
                                      img_h, img_w, n_post_nms=300)

        rois_t = torch.zeros(len(proposals), 5, device=feat.device)
        rois_t[:, 1:] = torch.from_numpy(proposals.astype(np.float32)).to(feat.device)

        pooled_box = self.roi_align_box(feat, rois_t)
        cls_logits, bbox_pred = self.det_head(pooled_box)
        probs = F.softmax(cls_logits, dim=1).cpu().numpy()
        bbox_pred_np = bbox_pred.cpu().numpy()

        all_boxes, all_scores, all_cls, all_masks = [], [], [], []
        for k in range(1, self.num_classes):
            scores_k = probs[:, k]
            keep = scores_k > 0.5
            if keep.sum() == 0:
                continue
            deltas = bbox_pred_np[keep, 4 * k: 4 * k + 4]
            boxes_k = _decode_boxes(proposals[keep], deltas)
            keep_nms = _nms(boxes_k, scores_k[keep], 0.5)

            # Mask prediction for kept boxes
            kept_rois = torch.zeros(len(keep_nms), 5, device=feat.device)
            kept_rois[:, 1:] = torch.from_numpy(
                boxes_k[keep_nms].astype(np.float32)).to(feat.device)
            pooled_mask = self.roi_align_mask(feat, kept_rois)
            mask_logits = self.mask_head(pooled_mask)          # (M, K, 28, 28)
            masks_k = torch.sigmoid(mask_logits[:, k - 1]).cpu().numpy() > 0.5

            all_boxes.append(boxes_k[keep_nms])
            all_scores.append(scores_k[keep][keep_nms])
            all_cls.append(np.full(len(keep_nms), k))
            all_masks.append(masks_k)

        if not all_boxes:
            return (np.empty((0, 4)), np.empty(0),
                    np.empty(0, dtype=int), np.empty((0, 28, 28), dtype=bool))
        return (np.concatenate(all_boxes), np.concatenate(all_scores),
                np.concatenate(all_cls),   np.concatenate(all_masks))


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def _smooth_l1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = torch.abs(pred - target)
    return torch.where(diff < 1, 0.5 * diff ** 2, diff - 0.5)


def _det_loss(cls_logits, bbox_pred, labels, bbox_targets, lam=1.0):
    L_cls = F.cross_entropy(cls_logits, labels)
    fg = labels > 0
    if fg.sum() == 0:
        return L_cls, cls_logits.sum() * 0
    fg_labels = labels[fg]
    idx = torch.stack([4 * fg_labels + i for i in range(4)], dim=1)
    pred_fg = bbox_pred[fg].gather(1, idx)
    L_reg = _smooth_l1(pred_fg, bbox_targets[fg]).mean()
    return L_cls, lam * L_reg


# ---------------------------------------------------------------------------
# Anchor & box utilities
# ---------------------------------------------------------------------------

def _generate_anchors(feat_h: int, feat_w: int, stride: int,
                      scale: int, ratios: tuple) -> torch.Tensor:
    """Generate anchors for a single FPN level."""
    base = []
    for r in ratios:
        w = scale * np.sqrt(1.0 / r)
        h = scale * np.sqrt(r)
        base.append([-w / 2, -h / 2, w / 2, h / 2])
    base = np.array(base, dtype=np.float32)

    sx = np.arange(feat_w) * stride + stride // 2
    sy = np.arange(feat_h) * stride + stride // 2
    gx, gy = np.meshgrid(sx, sy)
    shifts = np.stack([gx.ravel(), gy.ravel(), gx.ravel(), gy.ravel()], axis=1)
    anchors = base[None] + shifts[:, None]
    return torch.from_numpy(anchors.reshape(-1, 4))


def _encode_boxes(proposals: np.ndarray, gt_boxes: np.ndarray) -> np.ndarray:
    pw = proposals[:, 2] - proposals[:, 0]; ph = proposals[:, 3] - proposals[:, 1]
    px = proposals[:, 0] + 0.5 * pw;       py = proposals[:, 1] + 0.5 * ph
    gw = gt_boxes[:, 2] - gt_boxes[:, 0];  gh = gt_boxes[:, 3] - gt_boxes[:, 1]
    gx = gt_boxes[:, 0] + 0.5 * gw;        gy = gt_boxes[:, 1] + 0.5 * gh
    return np.stack([(gx - px) / pw, (gy - py) / ph,
                     np.log(np.clip(gw / pw, 1e-6, None)),
                     np.log(np.clip(gh / ph, 1e-6, None))], axis=1)


def _decode_boxes(proposals: np.ndarray, deltas: np.ndarray) -> np.ndarray:
    pw = proposals[:, 2] - proposals[:, 0]; ph = proposals[:, 3] - proposals[:, 1]
    px = proposals[:, 0] + 0.5 * pw;       py = proposals[:, 1] + 0.5 * ph
    gx = deltas[:, 0] * pw + px;           gy = deltas[:, 1] * ph + py
    gw = np.exp(np.clip(deltas[:, 2], -4, 4)) * pw
    gh = np.exp(np.clip(deltas[:, 3], -4, 4)) * ph
    return np.stack([gx - 0.5 * gw, gy - 0.5 * gh,
                     gx + 0.5 * gw, gy + 0.5 * gh], axis=1)


def _batch_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-6)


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


def _rpn_targets(anchors: np.ndarray, gt_boxes: np.ndarray, img_h: int, img_w: int):
    inside = ((anchors[:, 0] >= 0) & (anchors[:, 1] >= 0) &
              (anchors[:, 2] <= img_w) & (anchors[:, 3] <= img_h))
    idx = np.where(inside)[0]
    A_in = anchors[idx]
    ious = _batch_iou(A_in, gt_boxes)
    max_iou = ious.max(axis=1)
    best_gt = ious.argmax(axis=1)

    labels_in = np.full(len(A_in), -1, dtype=np.int64)
    labels_in[max_iou < 0.3] = 0
    labels_in[max_iou > 0.7] = 1
    for j in range(gt_boxes.shape[0]):
        labels_in[ious[:, j].argmax()] = 1

    pos_idx = np.where(labels_in == 1)[0]
    neg_idx = np.where(labels_in == 0)[0]
    n_pos = min(128, len(pos_idx))
    n_neg = min(256 - n_pos, len(neg_idx))
    if len(pos_idx) > n_pos:
        labels_in[np.random.choice(pos_idx, len(pos_idx) - n_pos, replace=False)] = -1
    if len(neg_idx) > n_neg:
        labels_in[np.random.choice(neg_idx, len(neg_idx) - n_neg, replace=False)] = -1

    labels = np.full(len(anchors), -1, dtype=np.int64)
    labels[idx] = labels_in

    reg_targets = np.zeros((len(anchors), 4), dtype=np.float32)
    pos_in = np.where(labels_in == 1)[0]
    if len(pos_in) > 0:
        reg_targets[idx[pos_in]] = _encode_boxes(A_in[pos_in], gt_boxes[best_gt[pos_in]])

    return labels, reg_targets, labels


def _decode_proposals(anchors, rpn_reg, img_h, img_w,
                      n_pre_nms=6000, n_post_nms=1000):
    boxes = _decode_boxes(anchors, rpn_reg)
    boxes[:, 0] = np.clip(boxes[:, 0], 0, img_w)
    boxes[:, 1] = np.clip(boxes[:, 1], 0, img_h)
    boxes[:, 2] = np.clip(boxes[:, 2], 0, img_w)
    boxes[:, 3] = np.clip(boxes[:, 3], 0, img_h)
    ws = boxes[:, 2] - boxes[:, 0]; hs = boxes[:, 3] - boxes[:, 1]
    keep = (ws >= 16) & (hs >= 16)
    boxes = boxes[keep]
    scores = np.linalg.norm(rpn_reg[keep], axis=1)
    order = scores.argsort()[::-1][:n_pre_nms]
    boxes, scores = boxes[order], scores[order]
    keep_nms = _nms(boxes, scores, 0.7)[:n_post_nms]
    return boxes[keep_nms]


def _sample_rois(proposals, gt_boxes, gt_labels, n_rois=512):
    ious = _batch_iou(proposals, gt_boxes)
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
    labels[:n_fg] = gt_labels[best_gt[fg_idx]]
    targets = np.zeros((len(keep), 4), dtype=np.float32)
    if n_fg > 0:
        targets[:n_fg] = _encode_boxes(sampled[:n_fg], gt_boxes[best_gt[fg_idx]])
    gt_idx = best_gt[keep]
    return sampled, labels, targets, gt_idx


def _build_mask_targets(rois: np.ndarray, gt_masks: np.ndarray,
                        gt_idx: np.ndarray, size: int = 28) -> np.ndarray:
    """
    For each fg RoI, crop the corresponding GT mask and resize to size×size.
    gt_masks: (N_gt, H, W) binary array.
    """
    targets = np.zeros((len(rois), size, size), dtype=np.float32)
    for i, (roi, gi) in enumerate(zip(rois, gt_idx)):
        x1, y1, x2, y2 = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
        if gi >= len(gt_masks):
            continue
        mask = gt_masks[gi]
        crop = mask[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        if crop.size == 0:
            continue
        pil = Image.fromarray(crop.astype(np.uint8) * 255).resize(
            (size, size), Image.NEAREST)
        targets[i] = np.array(pil) / 255.0
    return targets


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class MaskRCNNTrainer:
    TRANSFORM = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def __init__(self, num_classes: int = 81, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = MaskRCNN(num_classes=num_classes).to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)

    def train_step(self, image: np.ndarray, gt_boxes: np.ndarray,
                   gt_labels: np.ndarray, gt_masks: np.ndarray = None) -> dict:
        img_t = self.TRANSFORM(Image.fromarray(image)).unsqueeze(0).to(self.device)
        gt_boxes_t  = torch.from_numpy(gt_boxes.astype(np.float32)).to(self.device)
        gt_labels_t = torch.from_numpy(gt_labels.astype(np.int64)).to(self.device)
        gt_masks_t  = (torch.from_numpy(gt_masks.astype(np.float32)).to(self.device)
                       if gt_masks is not None else None)

        self.model.train()
        self.optimizer.zero_grad()
        losses = self.model(img_t, gt_boxes_t, gt_labels_t, gt_masks_t)
        total = sum(losses.values())
        total.backward()
        self.optimizer.step()
        return {k: v.item() for k, v in losses.items()}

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

def load_voc_sample(det_ds, seg_dir, idx):
    """
    Load a VOC image that has both a detection annotation and a segmentation mask.
    Returns (np_image, gt_boxes [x1y1x2y2], gt_labels, gt_masks [N,H,W]) or None.
    """
    import os
    img_pil, ann = det_ds[idx]
    fname = ann['annotation']['filename'].replace('.jpg', '')
    mask_path = os.path.join(seg_dir, fname + '.png')
    if not os.path.exists(mask_path):
        return None

    img = np.array(img_pil.convert("RGB"))
    seg = np.array(Image.open(mask_path))  # palette: pixel value = class index, 255 = boundary

    objs = ann['annotation']['object']
    if not isinstance(objs, list):
        objs = [objs]

    boxes, labels, masks = [], [], []
    for o in objs:
        if o.get('difficult', '0') == '1':
            continue
        cls_idx = VOC_CLASSES.index(o['name']) + 1  # 1-indexed
        bb = o['bndbox']
        boxes.append([int(bb['xmin']), int(bb['ymin']), int(bb['xmax']), int(bb['ymax'])])
        labels.append(cls_idx)
        # Binary mask: pixels belonging to this class within the bounding box
        masks.append((seg == cls_idx).astype(np.uint8))

    if not boxes:
        return None

    return (img,
            np.array(boxes,  dtype=np.float32),
            np.array(labels, dtype=np.int64),
            np.stack(masks, axis=0))   # (N, H, W)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import torchvision.datasets as D
    import os

    DATA_ROOT = "./data"
    SEG_DIR   = os.path.join(DATA_ROOT, "VOCdevkit/VOC2007/SegmentationClass")
    DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_EPOCHS = 1

    det_ds = D.VOCDetection(DATA_ROOT, year='2007', image_set='trainval', download=True)

    # Collect indices that have segmentation masks
    seg_ids = {f.replace('.png', '') for f in os.listdir(SEG_DIR)}
    valid_indices = [i for i in range(len(det_ds))
                     if det_ds[i][1]['annotation']['filename'].replace('.jpg','') in seg_ids]

    # ---- Limit to 1000 examples ----------------------------------------
    # To train on the full dataset, comment out the next line.
    valid_indices = valid_indices[:1000]
    # --------------------------------------------------------------------

    trainer = MaskRCNNTrainer(num_classes=21, device=DEVICE)

    print(f"Training Mask R-CNN on {len(valid_indices)} VOC 2007 images (with segmentation masks)...")
    for epoch in range(NUM_EPOCHS):
        total_loss = 0.0
        n = 0
        for i, idx in enumerate(valid_indices):
            parsed = load_voc_sample(det_ds, SEG_DIR, idx)
            if parsed is None:
                continue
            img, gt_boxes, gt_labels, gt_masks = parsed
            try:
                losses = trainer.train_step(img, gt_boxes, gt_labels, gt_masks)
                total_loss += sum(losses.values())
                n += 1
            except Exception as e:
                print(f"  Skipping image {i}: {e}")
                continue
            if (i + 1) % 100 == 0:
                print(f"  Epoch {epoch+1} [{i+1}/{len(valid_indices)}] avg loss: {total_loss/max(n,1):.4f}")
        print(f"Epoch {epoch+1} done. Avg loss: {total_loss/max(n,1):.4f}")

    # --- Quick detection on first valid image ---
    parsed = load_voc_sample(det_ds, SEG_DIR, valid_indices[0])
    if parsed:
        img, _, _, _ = parsed
        boxes, scores, cls_ids, masks = trainer.detect(img)
        print(f"Detections on first image: {len(boxes)}")
        for b, s, c in zip(boxes[:5], scores[:5], cls_ids[:5]):
            print(f"  {VOC_CLASSES[c-1]}: score={s:.2f} box={b.astype(int)}")
