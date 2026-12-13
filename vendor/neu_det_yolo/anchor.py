"""
Phase 3 (NEU-DET): Anchor grid generation & ground-truth matching.

Adapted from src/anchor.py for 256x256 inputs with a 16x16 grid (stride=16)
and 9 anchors per cell (3 scales x 3 aspect ratios = 2,304 anchors) to cover
small inclusions/crazing as well as wide/tall scratches on steel surfaces.
"""

import numpy as np
from PIL import Image, ImageDraw
from box_utils import iou_batch, center_to_corners

IMG_SIZE = 320
STRIDE = 16
FPN_STRIDES = (8, 16, 32)
FPN_SCALES = ((24, 38), (60, 96), (144, 224))
SCALES = (24, 52, 104)
ASPECT_RATIOS = (0.18, 0.45, 1.0, 2.2, 5.5)


def _generate_level_anchors(img_size, stride, scales, aspect_ratios, clip=False):
    anchors = []
    grid_size = img_size // stride

    for row in range(grid_size):
        for col in range(grid_size):
            cx = (col + 0.5) * stride
            cy = (row + 0.5) * stride

            for scale in scales:
                for ratio in aspect_ratios:
                    w = scale * np.sqrt(ratio)
                    h = scale / np.sqrt(ratio)
                    x1, y1, x2, y2 = center_to_corners((cx, cy, w, h))
                    if clip:
                        x1 = max(0.0, min(float(img_size), x1))
                        y1 = max(0.0, min(float(img_size), y1))
                        x2 = max(0.0, min(float(img_size), x2))
                        y2 = max(0.0, min(float(img_size), y2))
                    anchors.append((x1, y1, x2, y2))

    return anchors


def generate_anchors(
    img_size=IMG_SIZE,
    stride=None,
    scales=None,
    aspect_ratios=ASPECT_RATIOS,
    fpn_strides=FPN_STRIDES,
    fpn_scales=FPN_SCALES,
    clip=False,
):
    """Generate (N, 4) anchor boxes in (x1, y1, x2, y2) corner format."""
    if fpn_strides is not None and fpn_scales is not None and stride is None:
        all_anchors = []
        for s_level, sc_level in zip(fpn_strides, fpn_scales):
            all_anchors.extend(
                _generate_level_anchors(
                    img_size, s_level, sc_level, aspect_ratios, clip=clip
                )
            )
        return np.array(all_anchors, dtype=np.float32)

    s = STRIDE if stride is None else stride
    sc = SCALES if scales is None else scales
    return np.array(
        _generate_level_anchors(img_size, s, sc, aspect_ratios, clip=clip),
        dtype=np.float32,
    )


def match_anchors_to_gt(
    anchors,
    gt_boxes,
    gt_labels,
    pos_iou_thresh=0.45,
    neg_iou_thresh=0.30,
):
    """Match anchors against ground-truth boxes via IoU thresholds + forced best match.

    Returns:
      matched_labels: (N,) int64 array (-1 ignore, 0 background, 1..C class_idx + 1)
      matched_boxes:  (N, 4) float32 corner-format GT boxes for positive anchors
    """
    n_anchors = anchors.shape[0]
    matched_labels = np.zeros((n_anchors,), dtype=np.int64)
    matched_boxes = np.zeros((n_anchors, 4), dtype=np.float32)

    if len(gt_boxes) == 0:
        return matched_labels, matched_boxes

    iou_matrix = iou_batch(anchors, gt_boxes)
    best_gt_for_anchor = iou_matrix.argmax(axis=1)
    best_iou_for_anchor = iou_matrix.max(axis=1)

    ignore_mask = (best_iou_for_anchor >= neg_iou_thresh) & (
        best_iou_for_anchor < pos_iou_thresh
    )
    matched_labels[ignore_mask] = -1

    positive_mask = best_iou_for_anchor >= pos_iou_thresh
    matched_labels[positive_mask] = gt_labels[best_gt_for_anchor[positive_mask]] + 1
    matched_boxes[positive_mask] = gt_boxes[best_gt_for_anchor[positive_mask]]

    # Ensure every GT box gets at least one positive anchor regardless of IoU
    best_anchor_for_gt = iou_matrix.argmax(axis=0)
    for gt_idx, anchor_idx in enumerate(best_anchor_for_gt):
        matched_labels[anchor_idx] = gt_labels[gt_idx] + 1
        matched_boxes[anchor_idx] = gt_boxes[gt_idx]

    return matched_labels, matched_boxes


def visualize_matching(img, gt_boxes, anchors, matched_labels, save_path):
    """Draw sample background, positive, and ground-truth boxes onto an image."""
    vis = img.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)

    background_idx = np.where(matched_labels == 0)[0]
    if len(background_idx) > 0:
        sample = np.random.choice(
            background_idx, size=min(15, len(background_idx)), replace=False
        )
        for idx in sample:
            draw.rectangle(list(anchors[idx]), outline=(90, 90, 90), width=1)

    for idx in np.where(matched_labels > 0)[0]:
        draw.rectangle(list(anchors[idx]), outline=(80, 255, 120), width=1)

    for box in gt_boxes:
        draw.rectangle(list(box), outline=(255, 80, 80), width=2)

    vis.save(save_path)
