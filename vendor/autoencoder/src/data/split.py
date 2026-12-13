#!/usr/bin/env python3
"""Build plate-based train/val/test manifests (PLAN.md Phase 1.3).

Splits the Steel Plates Dual Dataset **by plate** (the source object), never by
image or patch, because the ~12 viewpoints of one plate overlap and an
image-level split would leak. Only ``Real_clean`` images are eligible for
``train``/``val``; ``test`` is the held-out clean plates plus every
``Real_defected`` image (reserved for later AUROC, never used in training).

Plate identity: the split unit is the physical plate - the dataset
``object_name`` (e.g. ``plate_5_a``) with its side suffix (``_a``/``_b``, see
``--side-pattern``) stripped, scoped to its subset. Both sides of a plate
therefore always land in the same split, and ``val_plates``/``test_plates``
count plates rather than objects.

The subset is part of the key on purpose. ``Real_clean`` and ``Real_defected``
are separate physical plates that reuse the same index names (10 clean + 8
defected = the 18 plates of the paper), so ``Real_clean/plate_5`` and
``Real_defected/plate_5`` are different plates and a shared index is not a
leak.

Writes (into ``--out``, default ``$DATA_ROOT/processed/splits`` when ``DATA_ROOT``
is set, else ``<repo>/data/processed/splits``):

* ``train.csv``, ``val.csv``, ``test.csv`` - manifests with columns
  ``path,label,subset,object_name,filename,split`` (``path`` is relative to the
  data root, POSIX separators).
* ``split.json`` - seed, plate->split map, counts and provenance.

Usage:
    python -m src.data.split
    python -m src.data.split --val-plates 2 --test-plates 1 --seed 42
    python -m src.data.split --data-root /content/data/raw --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

GOOD_SUBSET = "Real_clean"
DEFECTED_SUBSET = "Real_defected"
# subset -> label
SUBSET_LABELS = {GOOD_SUBSET: 0, DEFECTED_SUBSET: 1}
IMAGE_DIRNAME = "images"
SPLITS = ("train", "val", "test")
MANIFEST_COLUMNS = ("path", "label", "subset", "object_name", "filename", "split")
DEFAULT_SIDE_PATTERN = r"_[abAB]$"


class SplitError(RuntimeError):
    """The dataset layout is wrong or the requested split is impossible."""


@dataclass(frozen=True)
class ImageRecord:
    subset: str
    label: int
    object_name: str
    filename: str
    relative_path: str
    plate_key: str


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: int
    subset: str
    object_name: str
    filename: str
    split: str
    plate_key: str


def resolve_data_root(explicit: Path | None) -> Path:
    """Return the raw-data root, mirroring ``scripts/download_data.py``."""
    if explicit is not None:
        return explicit.expanduser().resolve()
    data_root = os.environ.get("DATA_ROOT")
    if data_root:
        return (Path(data_root).expanduser() / "raw").resolve()
    return (Path(__file__).resolve().parents[2] / "data" / "raw").resolve()


def resolve_out(explicit: Path | None) -> Path:
    """Return the manifest directory, mirroring ``config.resolve_processed_root``.

    ``$DATA_ROOT/processed/splits`` when ``DATA_ROOT`` is set (so manifests land
    next to where ``src.train`` reads them), else ``<repo>/data/processed/splits``.
    """
    if explicit is not None:
        return explicit.expanduser().resolve()
    data_root = os.environ.get("DATA_ROOT")
    if data_root:
        return (Path(data_root).expanduser() / "processed" / "splits").resolve()
    return (Path(__file__).resolve().parents[2] / "data" / "processed" / "splits").resolve()


def plate_key(object_name: str, side_pattern: re.Pattern[str]) -> str:
    """Return the physical-plate id: the object name without its side suffix.

    Callers scope the result to the subset (``Real_clean/plate_5``), because the
    two subsets reuse index names for unrelated plates.
    """
    key = side_pattern.sub("", object_name)
    return key or object_name


def _png_files(directory: Path) -> list[Path]:
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.name.casefold(),
    )


def load_inventory(
    data_root: Path,
    *,
    side_pattern: re.Pattern[str] | None = None,
    subsets: dict[str, int] | None = None,
) -> dict[str, list[ImageRecord]]:
    """List every image of each subset, grouped by subset, in a stable order."""
    root = Path(data_root).resolve()
    pattern = side_pattern or re.compile(DEFAULT_SIDE_PATTERN)
    wanted = subsets if subsets is not None else SUBSET_LABELS

    inventory: dict[str, list[ImageRecord]] = {}
    for subset, label in wanted.items():
        images_dir = root / subset / IMAGE_DIRNAME
        if not images_dir.is_dir():
            raise SplitError(
                f"{images_dir} is missing; run scripts/download_data.py first"
            )

        records: list[ImageRecord] = []
        for object_dir in sorted(
            (p for p in images_dir.iterdir() if p.is_dir()),
            key=lambda p: p.name.casefold(),
        ):
            key = f"{subset}/{plate_key(object_dir.name, pattern)}"
            for image_path in _png_files(object_dir):
                records.append(
                    ImageRecord(
                        subset=subset,
                        label=label,
                        object_name=object_dir.name,
                        filename=image_path.name,
                        relative_path=image_path.relative_to(root).as_posix(),
                        plate_key=key,
                    )
                )

        if not records:
            raise SplitError(f"no PNG images found under {images_dir}")
        inventory[subset] = records

    return inventory


def plan_split(
    clean_objects: list[str],
    plate_keys: Mapping[str, str],
    *,
    seed: int,
    val_plates: int,
    test_plates: int,
) -> dict[str, list[str]]:
    """Assign whole clean plates to train/val/test with a fixed seed.

    ``plate_keys`` maps every clean object name to its physical-plate key, so the
    two sides of a plate (``plate_5_a`` / ``plate_5_b``) always move together and
    ``val_plates``/``test_plates`` count plates, not objects.
    """
    if val_plates < 0 or test_plates < 0:
        raise SplitError("val_plates and test_plates must be non-negative")
    if test_plates < 1:
        raise SplitError("test_plates must be at least 1 to hold out good images")
    if val_plates == 0:
        print("warning: val_plates=0 leaves no good validation plates", file=sys.stderr)

    groups: dict[str, list[str]] = defaultdict(list)
    for name in sorted(set(clean_objects), key=str.casefold):
        if name not in plate_keys:
            raise SplitError(f"no plate key for clean object {name}")
        groups[plate_keys[name]].append(name)

    plates = sorted(groups, key=str.casefold)
    needed = val_plates + test_plates
    if len(plates) <= needed:
        raise SplitError(
            f"need more than {needed} Real_clean plates for train+val+test, "
            f"found {len(plates)}"
        )

    shuffled = list(plates)
    random.Random(seed).shuffle(shuffled)

    test_keys = shuffled[:test_plates]
    val_keys = shuffled[test_plates : test_plates + val_plates]
    train_keys = shuffled[test_plates + val_plates :]

    plan: dict[str, list[str]] = {}
    for split, chosen in (
        ("train", train_keys),
        ("val", val_keys),
        ("test", test_keys),
    ):
        plan[split] = sorted(
            (name for key in chosen for name in groups[key]), key=str.casefold
        )
    return plan


def build_rows(
    inventory: dict[str, list[ImageRecord]], plan: dict[str, list[str]]
) -> list[ManifestRow]:
    """Turn a plate plan into one manifest row per image."""
    assigned = {name: split for split, names in plan.items() for name in names}
    rows: list[ManifestRow] = []
    for subset, records in inventory.items():
        for record in records:
            if subset == DEFECTED_SUBSET:
                split = "test"
            else:
                split = assigned.get(record.object_name)
                if split is None:
                    raise SplitError(
                        f"clean object {record.object_name} has no assigned split"
                    )
            rows.append(
                ManifestRow(
                    path=record.relative_path,
                    label=record.label,
                    subset=record.subset,
                    object_name=record.object_name,
                    filename=record.filename,
                    split=split,
                    plate_key=record.plate_key,
                )
            )
    return rows


def check_leakage(rows: list[ManifestRow]) -> None:
    """Raise :class:`SplitError` if any data-rule (PLAN.md 2.3) is broken."""
    for row in rows:
        if row.label == 1 and row.split != "test":
            raise SplitError(
                f"defective image outside test ({row.split}): {row.path}"
            )

    object_splits: dict[str, set[str]] = defaultdict(set)
    plate_splits: dict[str, set[str]] = defaultdict(set)
    path_counts: Counter[str] = Counter()
    for row in rows:
        # Object identity is subset-scoped: the two subsets reuse object names
        # (Real_clean/plate_0_a and Real_defected/plate_0_a are different plates).
        object_splits[f"{row.subset}/{row.object_name}"].add(row.split)
        plate_splits[row.plate_key].add(row.split)
        path_counts[row.path] += 1

    for name, splits in object_splits.items():
        if len(splits) > 1:
            raise SplitError(f"object {name} appears in multiple splits: {sorted(splits)}")
    for key, splits in plate_splits.items():
        if len(splits) > 1:
            raise SplitError(f"plate {key} appears in multiple splits: {sorted(splits)}")

    duplicates = sorted(path for path, count in path_counts.items() if count > 1)
    if duplicates:
        raise SplitError(f"images appear in more than one manifest: {duplicates[:5]}")

    for split in ("train", "val"):
        defective = [r for r in rows if r.split == split and r.label == 1]
        if defective:
            raise SplitError(f"{split} contains {len(defective)} defective image(s)")


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def build_meta(
    rows: list[ManifestRow],
    plan: dict[str, list[str]],
    *,
    seed: int,
    val_plates: int,
    test_plates: int,
    side_pattern: str,
    data_root: Path,
) -> dict:
    counts: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        subset_rows = [r for r in rows if r.split == split]
        counts[split] = {
            "images": len(subset_rows),
            "objects": len({(r.subset, r.object_name) for r in subset_rows}),
            "good": sum(r.label == 0 for r in subset_rows),
            "defective": sum(r.label == 1 for r in subset_rows),
        }
    return {
        "seed": seed,
        "val_plates": val_plates,
        "test_plates": test_plates,
        "side_pattern": side_pattern,
        "data_root": str(data_root),
        "git_commit": _git_commit(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "counts": counts,
        "object_map": {
            f"{GOOD_SUBSET}/{name}": split
            for split, names in plan.items()
            for name in names
        },
    }


def write_manifests(out_dir: Path, rows: list[ManifestRow], meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        subset_rows = [r for r in rows if r.split == split]
        with (out_dir / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()
            for row in subset_rows:
                writer.writerow({column: getattr(row, column) for column in MANIFEST_COLUMNS})
    (out_dir / "split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _print_plan(plan: dict[str, list[str]], rows: list[ManifestRow]) -> None:
    for split in SPLITS:
        subset_rows = [r for r in rows if r.split == split]
        good = sum(r.label == 0 for r in subset_rows)
        defective = sum(r.label == 1 for r in subset_rows)
        plates = len({r.plate_key for r in subset_rows})
        objects = sorted(
            {(r.subset, r.object_name) for r in subset_rows},
            key=lambda pair: (pair[1].casefold(), pair[0]),
        )
        names = ", ".join(f"{subset}/{name}" for subset, name in objects)
        print(
            f"{split:>5}: {plates} plates, {len(objects)} objects, {len(subset_rows)} images "
            f"({good} good, {defective} defective) -> {names or '-'}"
        )


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument(
        "--dataset",
        choices=("fraunhofer", "severstal"),
        default="fraunhofer",
        help="dataset layout to split (default: fraunhofer)",
    )
    pre_args, remaining = pre.parse_known_args(argv)
    if pre_args.dataset == "severstal":
        from src.data.split_severstal import main as severstal_main

        return severstal_main(remaining)

    parser = argparse.ArgumentParser(
        description="Build plate-based train/val/test manifests (PLAN.md Phase 1.3)."
    )
    parser.add_argument(
        "--dataset",
        choices=("fraunhofer", "severstal"),
        default="fraunhofer",
        help="dataset layout to split (default: fraunhofer)",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="raw data root (default: $DATA_ROOT/raw or <repo>/data/raw)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=(
            "manifest directory "
            "(default: $DATA_ROOT/processed/splits or <repo>/data/processed/splits)"
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="split seed")
    parser.add_argument(
        "--val-plates", type=int, default=2, help="Real_clean plates held out for validation"
    )
    parser.add_argument(
        "--test-plates", type=int, default=1, help="Real_clean plates held out for test"
    )
    parser.add_argument(
        "--side-pattern",
        default=DEFAULT_SIDE_PATTERN,
        help=f"regex stripped from object names to get the plate id (default: {DEFAULT_SIDE_PATTERN})",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the plan without writing manifests"
    )
    args = parser.parse_args(argv)

    try:
        side_re = re.compile(args.side_pattern)
    except re.error as exc:
        print(f"error: invalid --side-pattern: {exc}", file=sys.stderr)
        return 1

    data_root = resolve_data_root(args.data_root)
    out_dir = resolve_out(args.out)
    print(f"data root: {data_root}")
    print(f"output:    {out_dir if not args.dry_run else '(dry run)'}")

    try:
        inventory = load_inventory(data_root, side_pattern=side_re)
        clean_records = inventory[GOOD_SUBSET]
        clean_objects = sorted(
            {r.object_name for r in clean_records}, key=str.casefold
        )
        plate_keys = {r.object_name: r.plate_key for r in clean_records}

        plan = plan_split(
            clean_objects,
            plate_keys,
            seed=args.seed,
            val_plates=args.val_plates,
            test_plates=args.test_plates,
        )
        rows = build_rows(inventory, plan)
        check_leakage(rows)
    except SplitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    _print_plan(plan, rows)

    if args.dry_run:
        print("dry run: no manifests written")
        return 0

    meta = build_meta(
        rows,
        plan,
        seed=args.seed,
        val_plates=args.val_plates,
        test_plates=args.test_plates,
        side_pattern=args.side_pattern,
        data_root=data_root,
    )
    write_manifests(out_dir, rows, meta)
    print(f"wrote train.csv, val.csv, test.csv, split.json to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
