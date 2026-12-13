#!/usr/bin/env python3
"""Build train/val/test manifests and PNG masks for Severstal Steel Defect Detection.

Reads ``<data_root>/train_images/*.jpg`` and ``<data_root>/train.csv`` (with
``ImageId, ClassId, EncodedPixels``; unlabeled ``test_images/`` are ignored):

* Clean images (no non-empty ``EncodedPixels`` in ``train.csv``) are split with
  a fixed seed into ``train``, ``val``, and held-out good ``test``.
* Defective images (at least one non-empty ``EncodedPixels``) go exclusively to
  ``test`` (never ``train`` or ``val``).
* Optional RLE masks are decoded once to ``<processed>/masks/<stem>.png`` with
  pixel values ``0`` (background) and ``1..4`` (``ClassId``) so ``src.infer``
  and ``src.evaluate --pixel-metrics`` can read them without re-parsing CSVs.

Usage:
    python -m src.data.split --dataset severstal
    python -m src.data.split_severstal --val-fraction 0.15 --test-fraction 0.15 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.split import (  # noqa: E402
    MANIFEST_COLUMNS,
    SPLITS,
    ManifestRow,
    SplitError,
    _git_commit,
    check_leakage,
    resolve_data_root,
    resolve_out,
    write_manifests,
)

CLEAN_SUBSET = "Severstal_clean"
DEFECTED_SUBSET = "Severstal_defected"
TRAIN_IMAGES_DIR = "train_images"
TRAIN_CSV = "train.csv"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def resolve_masks_out(explicit: Path | None, manifests_out: Path) -> Path:
    """Return the decoded mask directory (``<processed>/masks`` by default)."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    data_root_env = os.environ.get("DATA_ROOT")
    if data_root_env:
        return (Path(data_root_env).expanduser() / "processed" / "masks").resolve()
    return manifests_out.parent / "masks"


def decode_rle(encoded_pixels: str, shape: tuple[int, int]) -> np.ndarray:
    """Decode a Severstal column-major 1-based RLE string into a binary mask."""
    height, width = int(shape[0]), int(shape[1])
    mask = np.zeros(height * width, dtype=np.uint8)
    tokens = str(encoded_pixels).strip().split()
    if not tokens:
        return mask.reshape((height, width))
    if len(tokens) % 2 != 0:
        raise SplitError(f"malformed RLE string with {len(tokens)} tokens")

    numbers = np.asarray(tokens, dtype=np.int64)
    starts = numbers[0::2] - 1
    lengths = numbers[1::2]
    for start, length in zip(starts, lengths):
        if start < 0 or length < 0 or start + length > mask.size:
            raise SplitError(
                f"RLE segment ({start + 1}, {length}) out of bounds for {height}x{width}"
            )
        mask[start : start + length] = 1
    # Severstal encodes masks in column-major (Fortran) order.
    return mask.reshape((height, width), order="F")


def decode_class_masks(
    rle_entries: list[tuple[int, str]], shape: tuple[int, int]
) -> np.ndarray:
    """Combine ``(class_id, encoded_pixels)`` entries into a single uint8 mask."""
    combined = np.zeros((int(shape[0]), int(shape[1])), dtype=np.uint8)
    for class_id, rle in rle_entries:
        binary = decode_rle(rle, shape)
        combined[binary > 0] = int(class_id)
    return combined


def parse_train_csv(csv_path: Path) -> dict[str, list[tuple[int, str]]]:
    """Read ``train.csv`` into ``{image_filename: [(class_id, rle), ...]}``.

    Supports both ``ImageId, ClassId, EncodedPixels`` and legacy
    ``ImageId_ClassId, EncodedPixels`` column layouts.
    """
    if not csv_path.is_file():
        raise SplitError(f"{csv_path} is missing; check your Severstal dataset path")

    defects: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        if {"ImageId", "ClassId", "EncodedPixels"} <= fields:
            legacy = False
        elif {"ImageId_ClassId", "EncodedPixels"} <= fields:
            legacy = True
        else:
            raise SplitError(
                f"unexpected columns in {csv_path}: {sorted(fields)}"
            )

        for row in reader:
            rle = (row.get("EncodedPixels") or "").strip()
            if not rle:
                continue
            if legacy:
                image_id, _, class_str = (row.get("ImageId_ClassId") or "").rpartition("_")
            else:
                image_id = (row.get("ImageId") or "").strip()
                class_str = (row.get("ClassId") or "").strip()
            if not image_id or not class_str:
                raise SplitError(f"invalid row in {csv_path}: {row}")
            defects[image_id].append((int(class_str), rle))

    return defects


def discover_train_images(data_root: Path) -> list[Path]:
    """Return sorted image files inside ``<data_root>/train_images``."""
    images_dir = Path(data_root) / TRAIN_IMAGES_DIR
    if not images_dir.is_dir():
        raise SplitError(
            f"{images_dir} is missing; point --data-root or $DATA_ROOT/raw at "
            "the Severstal folder containing train_images/ and train.csv"
        )
    files = sorted(
        (
            p
            for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.casefold(),
    )
    if not files:
        raise SplitError(f"no images found under {images_dir}")
    return files


def split_clean_names(
    clean_names: list[str],
    *,
    seed: int,
    val_fraction: float,
    test_fraction: float,
) -> dict[str, list[str]]:
    """Deterministically split clean image filenames into train/val/test."""
    if not (0.0 <= val_fraction < 1.0) or not (0.0 < test_fraction < 1.0):
        raise SplitError("val_fraction must be in [0, 1) and test_fraction in (0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise SplitError("val_fraction + test_fraction must be < 1.0")

    total = len(clean_names)
    if total < 3:
        raise SplitError(f"need at least 3 clean images for train/val/test, found {total}")

    shuffled = sorted(clean_names, key=str.casefold)
    random.Random(seed).shuffle(shuffled)

    n_test = max(1, round(total * test_fraction))
    n_val = max(1, round(total * val_fraction)) if val_fraction > 0 else 0
    if n_test + n_val >= total:
        raise SplitError(
            f"too few clean images ({total}) for n_val={n_val}, n_test={n_test}"
        )

    test_names = sorted(shuffled[:n_test], key=str.casefold)
    val_names = sorted(shuffled[n_test : n_test + n_val], key=str.casefold)
    train_names = sorted(shuffled[n_test + n_val :], key=str.casefold)
    return {"train": train_names, "val": val_names, "test": test_names}


def _export_defective_masks(
    data_root: Path,
    defective_files: list[Path],
    defects: dict[str, list[tuple[int, str]]],
    masks_dir: Path,
    *,
    force: bool = False,
) -> int:
    """Decode and write RLE PNG masks for defective images; return count written."""
    masks_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for image_path in tqdm(defective_files, desc="decode masks", unit="img", leave=True):
        target = masks_dir / f"{image_path.stem}.png"
        if target.is_file() and not force:
            continue
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise SplitError(f"could not read {image_path} while decoding mask")
        mask = decode_class_masks(defects[image_path.name], image.shape[:2])
        if not cv2.imwrite(str(target), mask):
            raise SplitError(f"failed to write mask: {target}")
        written += 1
    return written


def build_severstal_rows(
    data_root: Path,
    image_files: list[Path],
    defects: dict[str, list[tuple[int, str]]],
    clean_plan: dict[str, list[str]],
) -> list[ManifestRow]:
    """Build manifest rows adhering to the PLAN.md 2.2 CSV contract."""
    assigned_clean = {
        name: split for split, names in clean_plan.items() for name in names
    }
    rows: list[ManifestRow] = []
    for image_path in image_files:
        rel_path = image_path.relative_to(data_root).as_posix()
        stem = image_path.stem
        if image_path.name in defects:
            rows.append(
                ManifestRow(
                    path=rel_path,
                    label=1,
                    subset=DEFECTED_SUBSET,
                    object_name=stem,
                    filename=image_path.name,
                    split="test",
                    plate_key=f"{DEFECTED_SUBSET}/{stem}",
                )
            )
        else:
            split = assigned_clean.get(image_path.name)
            if split is None:
                raise SplitError(f"clean image {image_path.name} has no assigned split")
            rows.append(
                ManifestRow(
                    path=rel_path,
                    label=0,
                    subset=CLEAN_SUBSET,
                    object_name=stem,
                    filename=image_path.name,
                    split=split,
                    plate_key=f"{CLEAN_SUBSET}/{stem}",
                )
            )
    return rows


def build_severstal_meta(
    rows: list[ManifestRow],
    defects: dict[str, list[tuple[int, str]]],
    *,
    seed: int,
    val_fraction: float,
    test_fraction: float,
    data_root: Path,
    masks_dir: Path | None,
) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        subset_rows = [r for r in rows if r.split == split]
        counts[split] = {
            "images": len(subset_rows),
            "good": sum(r.label == 0 for r in subset_rows),
            "defective": sum(r.label == 1 for r in subset_rows),
        }
    class_counts: Counter[int] = Counter()
    for entries in defects.values():
        for class_id, _ in entries:
            class_counts[class_id] += 1

    return {
        "dataset": "severstal",
        "seed": seed,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "data_root": str(data_root),
        "masks_dir": str(masks_dir) if masks_dir is not None else None,
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": counts,
        "defect_class_instances": {
            str(k): int(class_counts[k]) for k in sorted(class_counts)
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build train/val/test manifests for Severstal Steel Defect Detection."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Severstal root containing train_images/ and train.csv (default: $DATA_ROOT/raw)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="manifest directory (default: $DATA_ROOT/processed/splits)",
    )
    parser.add_argument(
        "--masks-dir",
        type=Path,
        default=None,
        help="directory for decoded RLE PNG masks (default: $DATA_ROOT/processed/masks)",
    )
    parser.add_argument("--seed", type=int, default=42, help="split seed")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.15,
        help="fraction of clean images held out for validation (default: 0.15)",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.15,
        help="fraction of clean images held out for test (default: 0.15)",
    )
    parser.add_argument(
        "--no-masks",
        action="store_true",
        help="skip decoding train.csv RLE masks to PNG files",
    )
    parser.add_argument(
        "--force-masks",
        action="store_true",
        help="re-decode existing PNG masks",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print counts without writing files"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    data_root = resolve_data_root(args.data_root)
    out_dir = resolve_out(args.out)
    masks_dir = None if args.no_masks else resolve_masks_out(args.masks_dir, out_dir)

    print(f"dataset:   severstal")
    print(f"data root: {data_root}")
    print(f"output:    {out_dir if not args.dry_run else '(dry run)'}")

    try:
        image_files = discover_train_images(data_root)
        defects = parse_train_csv(data_root / TRAIN_CSV)
        image_names = {p.name for p in image_files}
        missing_in_dir = sorted(name for name in defects if name not in image_names)
        if missing_in_dir:
            raise SplitError(
                f"{len(missing_in_dir)} train.csv image(s) missing from {TRAIN_IMAGES_DIR}, "
                f"e.g. {missing_in_dir[0]}"
            )

        clean_names = [p.name for p in image_files if p.name not in defects]
        defective_files = [p for p in image_files if p.name in defects]

        plan = split_clean_names(
            clean_names,
            seed=args.seed,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
        )
        rows = build_severstal_rows(data_root, image_files, defects, plan)
        check_leakage(rows)
    except SplitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for split in SPLITS:
        subset_rows = [r for r in rows if r.split == split]
        good = sum(r.label == 0 for r in subset_rows)
        bad = sum(r.label == 1 for r in subset_rows)
        print(f"{split:>5}: {len(subset_rows)} images ({good} good, {bad} defective)")

    if args.dry_run:
        print("dry run: no manifests or masks written")
        return 0

    meta = build_severstal_meta(
        rows,
        defects,
        seed=args.seed,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        data_root=data_root,
        masks_dir=masks_dir,
    )
    write_manifests(out_dir, rows, meta)
    print(f"wrote train.csv, val.csv, test.csv, split.json to {out_dir}")

    if masks_dir is not None and defective_files:
        written = _export_defective_masks(
            data_root, defective_files, defects, masks_dir, force=args.force_masks
        )
        print(f"masks: {len(defective_files)} defective images ({written} newly written) -> {masks_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
