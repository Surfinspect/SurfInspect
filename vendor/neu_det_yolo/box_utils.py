"""
Phase 2 (NEU-DET): Bounding box math.

Adapted from src/box_utils.py:
  - "corners": (x1, y1, x2, y2) in pixels
  - "center":  (cx, cy, w, h) in pixels
  - SSD/YOLO-style delta encoding/decoding relative to anchor boxes
  - Scalar and vectorized NumPy IoU
"""

import math
import numpy as np
import torch


def corners_to_center(box):
    """(x1, y1, x2, y2) -> (cx, cy, w, h)"""
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    return (cx, cy, w, h)


def center_to_corners(box):
    """(cx, cy, w, h) -> (x1, y1, x2, y2)"""
    cx, cy, w, h = box
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return (x1, y1, x2, y2)


def encode_boxes_np(anchors, gt_boxes):
    """Encode ground-truth boxes relative to anchors as (dx, dy, dw, dh).

    anchors:  (N, 4) corner format
    gt_boxes: (N, 4) corner format
    returns:  (N, 4) float32 deltas
    """
    anchors = np.asarray(anchors, dtype=np.float32)
    gt_boxes = np.asarray(gt_boxes, dtype=np.float32)

    if anchors.ndim == 1:
        anchors = anchors[None, :]
    if gt_boxes.ndim == 1:
        gt_boxes = gt_boxes[None, :]

    anchor_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
    anchor_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
    anchor_w = np.maximum(anchors[:, 2] - anchors[:, 0], 1e-6)
    anchor_h = np.maximum(anchors[:, 3] - anchors[:, 1], 1e-6)

    gt_cx = (gt_boxes[:, 0] + gt_boxes[:, 2]) / 2.0
    gt_cy = (gt_boxes[:, 1] + gt_boxes[:, 3]) / 2.0
    gt_w = np.maximum(gt_boxes[:, 2] - gt_boxes[:, 0], 1e-6)
    gt_h = np.maximum(gt_boxes[:, 3] - gt_boxes[:, 1], 1e-6)

    dx = (gt_cx - anchor_cx) / anchor_w
    dy = (gt_cy - anchor_cy) / anchor_h
    dw = np.log(gt_w / anchor_w)
    dh = np.log(gt_h / anchor_h)

    return np.stack([dx, dy, dw, dh], axis=1).astype(np.float32)


def decode_boxes_torch(anchors, deltas, max_exp_clamp=10.0):
    """Decode anchor deltas back to corner-format boxes for inference."""
    anchors = anchors.to(deltas.device).float()
    deltas = deltas.float()

    anchor_cx = (anchors[:, 0] + anchors[:, 2]) / 2.0
    anchor_cy = (anchors[:, 1] + anchors[:, 3]) / 2.0
    anchor_w = torch.clamp(anchors[:, 2] - anchors[:, 0], min=1e-6)
    anchor_h = torch.clamp(anchors[:, 3] - anchors[:, 1], min=1e-6)

    dx = deltas[:, 0]
    dy = deltas[:, 1]
    # Clamp log-scale predictions to prevent exp() overflow early in training
    dw = torch.clamp(deltas[:, 2], min=-max_exp_clamp, max=max_exp_clamp)
    dh = torch.clamp(deltas[:, 3], min=-max_exp_clamp, max=max_exp_clamp)

    pred_cx = dx * anchor_w + anchor_cx
    pred_cy = dy * anchor_h + anchor_cy
    pred_w = torch.exp(dw) * anchor_w
    pred_h = torch.exp(dh) * anchor_h

    x1 = pred_cx - pred_w / 2.0
    y1 = pred_cy - pred_h / 2.0
    x2 = pred_cx + pred_w / 2.0
    y2 = pred_cy + pred_h / 2.0

    return torch.stack([x1, y1, x2, y2], dim=1)


def ciou_loss_torch(pred_boxes, target_boxes, eps=1e-7):
    """Compute element-wise Complete IoU (CIoU) loss = 1 - CIoU for (N, 4) corner boxes."""
    px1, py1, px2, py2 = pred_boxes.unbind(dim=-1)
    gx1, gy1, gx2, gy2 = target_boxes.unbind(dim=-1)

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    gw = (gx2 - gx1).clamp(min=eps)
    gh = (gy2 - gy1).clamp(min=eps)

    ix1 = torch.maximum(px1, gx1)
    iy1 = torch.maximum(py1, gy1)
    ix2 = torch.minimum(px2, gx2)
    iy2 = torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0.0) * (iy2 - iy1).clamp(min=0.0)

    area_p = pw * ph
    area_g = gw * gh
    union = (area_p + area_g - inter).clamp(min=eps)
    iou_val = inter / union

    pcx = (px1 + px2) * 0.5
    pcy = (py1 + py2) * 0.5
    gcx = (gx1 + gx2) * 0.5
    gcy = (gy1 + gy2) * 0.5
    rho2 = (pcx - gcx) ** 2 + (pcy - gcy) ** 2

    cx1 = torch.minimum(px1, gx1)
    cy1 = torch.minimum(py1, gy1)
    cx2 = torch.maximum(px2, gx2)
    cy2 = torch.maximum(py2, gy2)
    c2 = (cx2 - cx1) ** 2 + (cy2 - cy1) ** 2 + eps

    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)) ** 2
    with torch.no_grad():
        alpha = v / ((1.0 - iou_val) + v + eps)

    ciou = iou_val - (rho2 / c2 + alpha * v)
    return 1.0 - ciou


def iou(box_a, box_b):
    """Compute scalar IoU between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def iou_batch(boxes_a, boxes_b):
    """Vectorized pairwise IoU between (N, 4) and (M, 4) corner-format arrays."""
    boxes_a = np.asarray(boxes_a, dtype=np.float32)
    boxes_b = np.asarray(boxes_b, dtype=np.float32)

    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter_area = inter_w * inter_h

    area_a = np.clip(boxes_a[:, 2] - boxes_a[:, 0], 0, None) * np.clip(
        boxes_a[:, 3] - boxes_a[:, 1], 0, None
    )
    area_b = np.clip(boxes_b[:, 2] - boxes_b[:, 0], 0, None) * np.clip(
        boxes_b[:, 3] - boxes_b[:, 1], 0, None
    )

    union = area_a[:, None] + area_b[None, :] - inter_area
    union = np.clip(union, 1e-9, None)

    return inter_area / union
