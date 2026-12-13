"""
NEU-DET multi-scale FPN single-stage detector and Focal + CIoU detection loss.

Upgrades the baseline single-scale scratch CNN with:
  - ImageNet-pretrained ResNet-34 backbone (C3, C4, C5)
  - 3-level Feature Pyramid Network (P3 stride 8, P4 stride 16, P5 stride 32)
  - Decoupled objectness/classification and box regression towers
  - Prior probability bias initialization on objectness
  - Focal loss for objectness + label-smoothed CE for class + CIoU box loss
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from anchor import ASPECT_RATIOS, FPN_SCALES
from box_utils import ciou_loss_torch, decode_boxes_torch
from neu_det_dataset import NUM_CLASSES


def _ensure_local_torch_cache():
    local_cache = os.path.join(os.path.dirname(__file__), ".torch_cache")
    if os.path.isdir(local_cache) and "TORCH_HOME" not in os.environ:
        os.environ["TORCH_HOME"] = local_cache
        torch.hub.set_dir(local_cache)


class ConvBlock(nn.Module):
    """Conv2d + BatchNorm2d + SiLU building block."""

    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResNetFPNDetector(nn.Module):
    """Multi-scale ResNet-34 + FPN single-stage detector with decoupled heads.

    Predicts on P3 (stride 8), P4 (stride 16), and P5 (stride 32).
    Flattened outputs match anchor ordering across (P3, P4, P5):
      objectness:   (B, N_anchors)
      class_logits: (B, N_anchors, num_classes)
      box_deltas:   (B, N_anchors, 4)
    """

    def __init__(
        self,
        num_classes=NUM_CLASSES,
        num_anchors_per_cell=len(FPN_SCALES[0]) * len(ASPECT_RATIOS),
        fpn_channels=256,
        pretrained=True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_anchors_per_cell = num_anchors_per_cell

        if pretrained:
            _ensure_local_torch_cache()
            backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)
        else:
            backbone = resnet34(weights=None)

        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1  # stride 4, 64 ch
        self.layer2 = backbone.layer2  # stride 8, 128 ch (C3)
        self.layer3 = backbone.layer3  # stride 16, 256 ch (C4)
        self.layer4 = backbone.layer4  # stride 32, 512 ch (C5)

        self.lat_c3 = nn.Conv2d(128, fpn_channels, kernel_size=1)
        self.lat_c4 = nn.Conv2d(256, fpn_channels, kernel_size=1)
        self.lat_c5 = nn.Conv2d(512, fpn_channels, kernel_size=1)

        self.smooth_p3 = ConvBlock(fpn_channels, fpn_channels)
        self.smooth_p4 = ConvBlock(fpn_channels, fpn_channels)
        self.smooth_p5 = ConvBlock(fpn_channels, fpn_channels)

        self.cls_tower = nn.Sequential(
            ConvBlock(fpn_channels, fpn_channels),
            ConvBlock(fpn_channels, fpn_channels),
        )
        self.box_tower = nn.Sequential(
            ConvBlock(fpn_channels, fpn_channels),
            ConvBlock(fpn_channels, fpn_channels),
        )

        self.obj_head = nn.Conv2d(fpn_channels, num_anchors_per_cell, kernel_size=1)
        self.cls_head = nn.Conv2d(
            fpn_channels, num_anchors_per_cell * num_classes, kernel_size=1
        )
        self.box_head = nn.Conv2d(fpn_channels, num_anchors_per_cell * 4, kernel_size=1)

        self._init_head_weights()

    def _init_head_weights(self):
        for module in [self.cls_tower, self.box_tower, self.obj_head, self.cls_head, self.box_head]:
            for layer in module.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, std=0.01)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0.0)

        prior_prob = 0.01
        bias_init = -math.log((1.0 - prior_prob) / prior_prob)
        nn.init.constant_(self.obj_head.bias, bias_init)

    def backbone_parameters(self):
        for module in (self.stem, self.layer1, self.layer2, self.layer3, self.layer4):
            yield from module.parameters()

    def head_parameters(self):
        for module in (
            self.lat_c3,
            self.lat_c4,
            self.lat_c5,
            self.smooth_p3,
            self.smooth_p4,
            self.smooth_p5,
            self.cls_tower,
            self.box_tower,
            self.obj_head,
            self.cls_head,
            self.box_head,
        ):
            yield from module.parameters()

    def _forward_head_level(self, feat):
        b = feat.size(0)
        cls_feat = self.cls_tower(feat)
        box_feat = self.box_tower(feat)

        obj = self.obj_head(cls_feat).permute(0, 2, 3, 1).contiguous().view(b, -1)
        cls_logits = (
            self.cls_head(cls_feat)
            .permute(0, 2, 3, 1)
            .contiguous()
            .view(b, -1, self.num_classes)
        )
        box_deltas = (
            self.box_head(box_feat).permute(0, 2, 3, 1).contiguous().view(b, -1, 4)
        )
        return obj, cls_logits, box_deltas

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p5 = self.lat_c5(c5)
        p4 = self.lat_c4(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="nearest")
        p3 = self.lat_c3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")

        levels = (self.smooth_p3(p3), self.smooth_p4(p4), self.smooth_p5(p5))
        objs, clss, boxes = zip(*(self._forward_head_level(lvl) for lvl in levels))
        return torch.cat(objs, dim=1), torch.cat(clss, dim=1), torch.cat(boxes, dim=1)


# Alias kept for backwards compatibility with existing imports
YoloInspiredDetector = ResNetFPNDetector


class DetectionLoss(nn.Module):
    """Multi-task detection loss: Focal objectness, label-smoothed CE, CIoU + SmoothL1."""

    def __init__(
        self,
        focal_alpha=0.5,
        focal_gamma=2.0,
        box_loss_weight=3.0,
        cls_loss_weight=1.0,
        obj_loss_weight=1.5,
        label_smoothing=0.05,
    ):
        super().__init__()
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.box_loss_weight = box_loss_weight
        self.cls_loss_weight = cls_loss_weight
        self.obj_loss_weight = obj_loss_weight
        self.label_smoothing = label_smoothing

    def _focal_bce_with_logits(self, logits, targets):
        prob = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
        alpha_t = self.focal_alpha * targets + (1.0 - self.focal_alpha) * (1.0 - targets)
        modulating = (1.0 - p_t).clamp(min=1e-6) ** self.focal_gamma
        return (alpha_t * modulating * bce).sum()

    def forward(
        self,
        objectness,
        class_logits,
        box_deltas,
        target_labels,
        target_deltas,
        anchors=None,
    ):
        pos_mask = target_labels > 0
        valid_mask = target_labels >= 0
        num_pos = pos_mask.sum().clamp_min(1)
        zero = torch.zeros((), device=objectness.device, dtype=objectness.dtype)

        if valid_mask.any():
            valid_obj = objectness[valid_mask]
            valid_targets = (target_labels[valid_mask] > 0).to(valid_obj.dtype)
            obj_loss = self._focal_bce_with_logits(valid_obj, valid_targets) / num_pos
        else:
            obj_loss = zero

        if pos_mask.any():
            pos_class_logits = class_logits[pos_mask]
            pos_target_classes = (target_labels[pos_mask] - 1).long()
            cls_loss = (
                F.cross_entropy(
                    pos_class_logits,
                    pos_target_classes,
                    reduction="sum",
                    label_smoothing=self.label_smoothing,
                )
                / num_pos
            )

            pos_pred_deltas = box_deltas[pos_mask]
            pos_tgt_deltas = target_deltas[pos_mask]
            if anchors is not None:
                batch_size = objectness.size(0)
                anchors_exp = anchors.unsqueeze(0).expand(batch_size, -1, -1)
                pos_anchors = anchors_exp[pos_mask]
                pred_boxes = decode_boxes_torch(pos_anchors, pos_pred_deltas)
                tgt_boxes = decode_boxes_torch(pos_anchors, pos_tgt_deltas)
                ciou_loss = ciou_loss_torch(pred_boxes, tgt_boxes).sum() / num_pos
                l1_loss = (
                    F.smooth_l1_loss(pos_pred_deltas, pos_tgt_deltas, reduction="sum")
                    / num_pos
                )
                box_loss = ciou_loss + 0.2 * l1_loss
            else:
                box_loss = (
                    F.smooth_l1_loss(pos_pred_deltas, pos_tgt_deltas, reduction="sum")
                    / num_pos
                )
        else:
            cls_loss = zero
            box_loss = zero

        loss = (
            self.obj_loss_weight * obj_loss
            + self.cls_loss_weight * cls_loss
            + self.box_loss_weight * box_loss
        )
        parts = {
            "obj_loss": float(obj_loss.item()),
            "cls_loss": float(cls_loss.item()),
            "box_loss": float(box_loss.item()),
        }
        return loss, parts
