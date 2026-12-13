"""
Phase 6b (NEU-DET): Full inference pipeline (model -> decode -> threshold -> NMS).
"""

import argparse
import os
import numpy as np
from PIL import Image, ImageDraw
import torch

from anchor import ASPECT_RATIOS, FPN_SCALES, FPN_STRIDES, IMG_SIZE, generate_anchors
from box_utils import decode_boxes_torch
from detector_model import ResNetFPNDetector
from neu_det_dataset import (
    NEU_CLASSES,
    NUM_CLASSES,
    discover_neu_det_splits,
    image_to_tensor,
    resize_sample,
)
from nms import nms_per_class

COLORS = [
    (255, 80, 80),
    (80, 200, 255),
    (120, 255, 120),
    (255, 220, 80),
    (220, 120, 255),
    (255, 150, 70),
]


def load_model(checkpoint_path, device="cpu"):
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(payload, dict) and "model_state" in payload:
        img_size = payload.get("img_size", IMG_SIZE)
        num_classes = payload.get("num_classes", NUM_CLASSES)
        fpn_strides = tuple(payload.get("fpn_strides", FPN_STRIDES))
        fpn_scales = tuple(tuple(s) for s in payload.get("fpn_scales", FPN_SCALES))
        aspect_ratios = tuple(payload.get("aspect_ratios", ASPECT_RATIOS))
        imagenet_norm = payload.get("imagenet_norm", True)
        state = payload["model_state"]
    else:
        img_size = IMG_SIZE
        num_classes = NUM_CLASSES
        fpn_strides = FPN_STRIDES
        fpn_scales = FPN_SCALES
        aspect_ratios = ASPECT_RATIOS
        imagenet_norm = True
        state = payload

    num_anchors_per_cell = len(fpn_scales[0]) * len(aspect_ratios)
    model = ResNetFPNDetector(
        num_classes=num_classes,
        num_anchors_per_cell=num_anchors_per_cell,
        pretrained=False,
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    cfg = {
        "img_size": img_size,
        "fpn_strides": fpn_strides,
        "fpn_scales": fpn_scales,
        "aspect_ratios": aspect_ratios,
        "imagenet_norm": imagenet_norm,
    }
    return model, img_size, cfg


def detect(
    model,
    anchors_t,
    image_tensor,
    img_size=IMG_SIZE,
    obj_thresh=0.35,
    nms_thresh=0.4,
    max_dets=100,
):
    """Run forward pass, box decoding, thresholding, and per-class NMS on 1 image."""
    model.eval()
    with torch.no_grad():
        objectness, class_logits, box_deltas = model(image_tensor)
        obj_scores = torch.sigmoid(objectness)[0]
        class_probs = torch.softmax(class_logits[0], dim=-1)
        decoded_boxes = decode_boxes_torch(anchors_t, box_deltas[0])
        decoded_boxes = decoded_boxes.clamp(min=0.0, max=float(img_size))

        class_conf, class_idx = class_probs.max(dim=-1)
        combined_scores = obj_scores * class_conf

    keep_mask = combined_scores > obj_thresh
    if keep_mask.sum() == 0:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    boxes_t = decoded_boxes[keep_mask]
    scores_t = combined_scores[keep_mask]
    classes_t = class_idx[keep_mask]
    if scores_t.numel() > 1000:
        topk_idx = torch.topk(scores_t, k=1000).indices
        boxes_t = boxes_t[topk_idx]
        scores_t = scores_t[topk_idx]
        classes_t = classes_t[topk_idx]

    boxes_np = boxes_t.cpu().numpy()
    scores_np = scores_t.cpu().numpy()
    classes_np = classes_t.cpu().numpy()

    boxes_out, scores_out, classes_out = nms_per_class(
        boxes_np, scores_np, classes_np, iou_threshold=nms_thresh
    )
    if max_dets is not None and len(boxes_out) > max_dets:
        boxes_out = boxes_out[:max_dets]
        scores_out = scores_out[:max_dets]
        classes_out = classes_out[:max_dets]
    return boxes_out, scores_out, classes_out


def visualize_detections(img, boxes, scores, classes, save_path):
    vis = img.copy().convert("RGB")
    draw = ImageDraw.Draw(vis)
    for box, score, cls in zip(boxes, scores, classes):
        color = COLORS[int(cls) % len(COLORS)]
        draw.rectangle(list(box), outline=color, width=2)
        text_y = max(0.0, float(box[1]) - 11.0)
        draw.text(
            (float(box[0]) + 2.0, text_y),
            f"{NEU_CLASSES[int(cls)]} {score:.2f}",
            fill=color,
        )
    vis.save(save_path)


def run_cli(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, img_size, cfg = load_model(args.checkpoint, device=device)
    anchors_np = generate_anchors(
        img_size=img_size,
        fpn_strides=cfg["fpn_strides"],
        fpn_scales=cfg["fpn_scales"],
        aspect_ratios=cfg["aspect_ratios"],
    )
    anchors_t = torch.from_numpy(anchors_np).to(device)

    os.makedirs(args.output_dir, exist_ok=True)

    if args.image:
        image_paths = [args.image]
    elif args.data_dir:
        _, val_samples = discover_neu_det_splits(args.data_dir)
        image_paths = [p for p, _ in val_samples[: args.limit]]
    else:
        raise ValueError("Provide either --image or --data-dir")

    for i, path in enumerate(image_paths):
        with Image.open(path) as raw_img:
            resized_img, _ = resize_sample(
                raw_img, np.zeros((0, 4), dtype=np.float32), img_size=img_size
            )
        tensor = (
            torch.from_numpy(
                image_to_tensor(resized_img, normalize=cfg["imagenet_norm"])
            )
            .unsqueeze(0)
            .to(device)
        )
        boxes, scores, classes = detect(
            model,
            anchors_t,
            tensor,
            img_size=img_size,
            obj_thresh=args.obj_thresh,
            nms_thresh=args.nms_thresh,
        )
        out_name = f"pred_{i}_{os.path.splitext(os.path.basename(path))[0]}.png"
        out_path = os.path.join(args.output_dir, out_name)
        visualize_detections(resized_img, boxes, scores, classes, out_path)
        preds = [f"{NEU_CLASSES[int(c)]}({s:.2f})" for c, s in zip(classes, scores)]
        print(f"{os.path.basename(path)} -> {preds} | saved {out_path}")


def parse_args():
    default_ckpt = os.path.join(
        os.path.dirname(__file__), "outputs", "checkpoints", "neu_det_detector_best.pt"
    )
    default_out = os.path.join(os.path.dirname(__file__), "outputs", "visuals")
    parser = argparse.ArgumentParser(description="Run NEU-DET detector inference")
    parser.add_argument("--checkpoint", default=default_ckpt)
    parser.add_argument("--image", help="Single image path to run detection on")
    parser.add_argument("--data-dir", help="NEU-DET root to visualize val samples")
    parser.add_argument("--output-dir", default=default_out)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--obj-thresh", type=float, default=0.35)
    parser.add_argument("--nms-thresh", type=float, default=0.4)
    return parser.parse_args()


if __name__ == "__main__":
    run_cli(parse_args())
