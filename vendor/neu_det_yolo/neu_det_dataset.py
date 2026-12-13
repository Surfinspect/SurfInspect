"""
NEU-DET dataset loader (replaces Phase 4 synthetic data for real steel defect images).

Supports common NEU-DET layouts:
  1. Pre-split folders:
       <root>/train/images + <root>/train/annotations (or labels)
       <root>/validation/images + <root>/validation/annotations (or val/...)
  2. Single folder (auto-split deterministically by --val-split):
       <root>/IMAGES + <root>/ANNOTATIONS  (original NEU-DET layout)
       <root>/images + <root>/annotations (or labels)

Supports both Pascal VOC .xml annotations and YOLO .txt annotations.
"""

import os
import random
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset

from anchor import IMG_SIZE, match_anchors_to_gt
from box_utils import encode_boxes_np

NEU_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches",
]
NUM_CLASSES = len(NEU_CLASSES)

_CLASS_ALIASES = {
    "crazing": 0,
    "inclusion": 1,
    "patches": 2,
    "pitted_surface": 3,
    "pitted surface": 3,
    "rolled-in_scale": 4,
    "rolled_in_scale": 4,
    "rolled-in scale": 4,
    "rolled in scale": 4,
    "scratches": 5,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def normalize_class_name(name):
    """Map raw NEU-DET annotation class string to integer class index."""
    key = name.strip().lower()
    if key in _CLASS_ALIASES:
        return _CLASS_ALIASES[key]
    raise ValueError(f"Unknown NEU-DET class name: {name!r}")


def _find_subdir(base_dir, candidates):
    for name in candidates:
        path = os.path.join(base_dir, name)
        if os.path.isdir(path):
            return path
    return None


def _collect_images_recursive(img_dir):
    paths = []
    for root, _, files in os.walk(img_dir):
        for fname in sorted(files):
            if os.path.splitext(fname)[1].lower() in IMAGE_EXTS:
                paths.append(os.path.join(root, fname))
    return sorted(paths)


def _index_annotations(ann_dir):
    """Map stem -> annotation file path (.xml preferred over .txt if both exist)."""
    ann_map = {}
    for root, _, files in os.walk(ann_dir):
        for fname in sorted(files):
            stem, ext = os.path.splitext(fname)
            ext = ext.lower()
            if ext in {".xml", ".txt"}:
                full_path = os.path.join(root, fname)
                if stem not in ann_map or ext == ".xml":
                    ann_map[stem] = full_path
    return ann_map


def _discover_samples_in_dir(split_dir):
    img_dir = _find_subdir(split_dir, ["images", "IMAGES", "Images"])
    ann_dir = _find_subdir(
        split_dir, ["annotations", "ANNOTATIONS", "Annotations", "labels", "LABELS"]
    )
    if img_dir is None:
        img_dir = split_dir
    if ann_dir is None:
        ann_dir = split_dir

    image_paths = _collect_images_recursive(img_dir)
    ann_map = _index_annotations(ann_dir)

    samples = []
    for img_path in image_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        ann_path = ann_map.get(stem)
        if ann_path is not None:
            samples.append((img_path, ann_path))
    return samples


def discover_neu_det_splits(data_dir, val_split=0.2, seed=42):
    """Discover train and validation (image_path, annotation_path) pairs."""
    train_dir = _find_subdir(data_dir, ["train", "TRAIN"])
    val_dir = _find_subdir(data_dir, ["validation", "val", "VAL", "test"])

    if train_dir is not None and val_dir is not None:
        train_samples = _discover_samples_in_dir(train_dir)
        val_samples = _discover_samples_in_dir(val_dir)
        if not train_samples or not val_samples:
            raise FileNotFoundError(
                f"Found split folders under {data_dir}, but missing paired images/annotations."
            )
        return train_samples, val_samples

    all_samples = _discover_samples_in_dir(data_dir)
    if not all_samples:
        raise FileNotFoundError(
            f"No paired NEU-DET images and XML/TXT annotations found under {data_dir}."
        )

    rng = random.Random(seed)
    shuffled = list(all_samples)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_split))
    return shuffled[n_val:], shuffled[:n_val]


def load_voc_xml(xml_path):
    """Parse a Pascal VOC XML file -> (boxes (M, 4) corners, labels (M,))."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    labels = []

    for obj in root.findall("object"):
        name_el = obj.find("name")
        bbox_el = obj.find("bndbox")
        if name_el is None or bbox_el is None:
            continue
        cls_idx = normalize_class_name(name_el.text)
        x1 = float(bbox_el.findtext("xmin"))
        y1 = float(bbox_el.findtext("ymin"))
        x2 = float(bbox_el.findtext("xmax"))
        y2 = float(bbox_el.findtext("ymax"))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
            labels.append(cls_idx)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_yolo_txt(txt_path, orig_w, orig_h):
    """Parse a YOLO .txt label file -> (boxes (M, 4) pixel corners, labels (M,))."""
    boxes = []
    labels = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_idx = int(float(parts[0]))
            cx = float(parts[1]) * orig_w
            cy = float(parts[2]) * orig_h
            bw = float(parts[3]) * orig_w
            bh = float(parts[4]) * orig_h
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0
            x2 = cx + bw / 2.0
            y2 = cy + bh / 2.0
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                labels.append(cls_idx)

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


def load_annotation(ann_path, orig_w, orig_h):
    if ann_path.lower().endswith(".xml"):
        return load_voc_xml(ann_path)
    return load_yolo_txt(ann_path, orig_w, orig_h)


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def image_to_tensor(img, normalize=True):
    """PIL RGB Image -> (3, H, W) float32 numpy array (ImageNet-normalized by default)."""
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    chw = arr.transpose(2, 0, 1)
    if normalize:
        chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return chw


def resize_sample(img, boxes, img_size=IMG_SIZE):
    """Resize image to (img_size, img_size) and scale corner boxes accordingly."""
    orig_w, orig_h = img.size
    resized = img.convert("RGB").resize((img_size, img_size), Image.BILINEAR)
    if len(boxes) == 0:
        return resized, boxes.copy()

    scale_x = img_size / float(orig_w)
    scale_y = img_size / float(orig_h)
    scaled = boxes.copy()
    scaled[:, [0, 2]] = np.clip(scaled[:, [0, 2]] * scale_x, 0.0, float(img_size))
    scaled[:, [1, 3]] = np.clip(scaled[:, [1, 3]] * scale_y, 0.0, float(img_size))
    return resized, scaled


def _rotate_90_ccw(img, boxes, img_size):
    img = img.transpose(Image.ROTATE_90)
    if len(boxes) > 0:
        rotated = boxes.copy()
        rotated[:, 0] = boxes[:, 1]
        rotated[:, 1] = img_size - boxes[:, 2]
        rotated[:, 2] = boxes[:, 3]
        rotated[:, 3] = img_size - boxes[:, 0]
        boxes = rotated
    return img, boxes


def augment_sample(img, boxes, labels=None, img_size=IMG_SIZE):
    """Apply 90-deg rotations, flips, random crop/zoom, and photometric jitter."""
    boxes = boxes.copy()
    labels_out = labels.copy() if labels is not None else None

    rot_k = random.randint(0, 3)
    for _ in range(rot_k):
        img, boxes = _rotate_90_ccw(img, boxes, img_size)

    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if len(boxes) > 0:
            x1 = img_size - boxes[:, 2]
            x2 = img_size - boxes[:, 0]
            boxes[:, 0] = x1
            boxes[:, 2] = x2

    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        if len(boxes) > 0:
            y1 = img_size - boxes[:, 3]
            y2 = img_size - boxes[:, 1]
            boxes[:, 1] = y1
            boxes[:, 3] = y2

    if random.random() < 0.45 and len(boxes) > 0:
        crop_scale = random.uniform(0.75, 0.98)
        crop_size = max(32, int(round(img_size * crop_scale)))
        max_off = img_size - crop_size
        if max_off > 0:
            x0 = random.randint(0, max_off)
            y0 = random.randint(0, max_off)
            orig_areas = np.maximum(boxes[:, 2] - boxes[:, 0], 1e-3) * np.maximum(
                boxes[:, 3] - boxes[:, 1], 1e-3
            )
            cropped_boxes = boxes.copy()
            cropped_boxes[:, [0, 2]] = np.clip(
                cropped_boxes[:, [0, 2]] - x0, 0.0, float(crop_size)
            )
            cropped_boxes[:, [1, 3]] = np.clip(
                cropped_boxes[:, [1, 3]] - y0, 0.0, float(crop_size)
            )
            bw = cropped_boxes[:, 2] - cropped_boxes[:, 0]
            bh = cropped_boxes[:, 3] - cropped_boxes[:, 1]
            keep = (bw >= 4.0) & (bh >= 4.0) & ((bw * bh) / orig_areas >= 0.35)
            if keep.any():
                img = img.crop((x0, y0, x0 + crop_size, y0 + crop_size)).resize(
                    (img_size, img_size), Image.BILINEAR
                )
                scale_f = img_size / float(crop_size)
                boxes = cropped_boxes[keep] * scale_f
                if labels_out is not None:
                    labels_out = labels_out[keep]

    if random.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(random.uniform(0.8, 1.2))
    if random.random() < 0.3:
        img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.8, 1.3))

    if labels is not None:
        return img, boxes, labels_out
    return img, boxes


class NeuDetDataset(Dataset):
    """PyTorch dataset yielding (image_tensor, matched_labels, target_deltas)."""

    def __init__(self, samples, anchors_np, img_size=IMG_SIZE, augment=False, normalize=True):
        self.samples = samples
        self.anchors_np = anchors_np
        self.img_size = img_size
        self.augment = augment
        self.normalize = normalize

    def __len__(self):
        return len(self.samples)

    def load_raw(self, idx):
        img_path, ann_path = self.samples[idx]
        with Image.open(img_path) as raw_img:
            orig_w, orig_h = raw_img.size
            boxes, labels = load_annotation(ann_path, orig_w, orig_h)
            img, boxes = resize_sample(raw_img, boxes, img_size=self.img_size)
        return img, boxes, labels

    def __getitem__(self, idx):
        img, boxes, labels = self.load_raw(idx)
        if self.augment:
            img, boxes, labels = augment_sample(
                img, boxes, labels=labels, img_size=self.img_size
            )

        image_tensor = image_to_tensor(img, normalize=self.normalize)
        matched_labels, matched_boxes = match_anchors_to_gt(
            self.anchors_np, boxes, labels
        )
        deltas = np.zeros((len(self.anchors_np), 4), dtype=np.float32)
        pos = matched_labels > 0
        if pos.any():
            deltas[pos] = encode_boxes_np(self.anchors_np[pos], matched_boxes[pos])

        return (
            torch.from_numpy(image_tensor),
            torch.from_numpy(matched_labels),
            torch.from_numpy(deltas),
        )
