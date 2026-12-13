"""
Phase 6a (NEU-DET): Greedy Non-Max Suppression (NMS) from scratch.

Adapted directly from src/nms.py.
"""

import numpy as np
from box_utils import iou_batch


def nms(boxes, scores, iou_threshold=0.4):
    """Greedy NMS over (N, 4) corner boxes and (N,) confidence scores."""
    if len(boxes) == 0:
        return []

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        current = order[0]
        keep.append(int(current))

        if order.size == 1:
            break

        rest = order[1:]
        ious = iou_batch(boxes[current : current + 1], boxes[rest])[0]
        order = rest[ious <= iou_threshold]

    return keep


def nms_per_class(boxes, scores, classes, iou_threshold=0.4):
    """Apply NMS separately per predicted class so distinct defects can overlap."""
    if len(boxes) == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    keep_all = []
    for c in np.unique(classes):
        class_mask = np.where(classes == c)[0]
        class_keep = nms(boxes[class_mask], scores[class_mask], iou_threshold)
        keep_all.extend(class_mask[class_keep])

    keep_all = np.array(keep_all, dtype=np.int64)
    # Keep final boxes sorted by descending confidence
    keep_all = keep_all[np.argsort(-scores[keep_all])]
    return boxes[keep_all], scores[keep_all], classes[keep_all]
