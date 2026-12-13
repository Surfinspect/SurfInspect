"""Patch dataset and DataLoader factory (PLAN.md Phase 1.5, contract in 2.2).

Images are tiled once into a deterministic **patch index** (CSV of kept tiles)
under ``data/processed/patch_index/`` so training does not re-decode the
2448x2050 PNGs for every patch. The index is built lazily on first use and
reused afterwards. Each index row is one training sample.

Batch format (also documented in PLAN.md 2.2):

* ``train`` / ``val``: ``image`` tensor, or ``(image, valid_mask)`` when masking
  is enabled.
* ``test``: ``(image, label, path)``, or ``(image, valid_mask, label, path)``
  when masking is enabled.

``image`` is ``[B, 1, H, W]`` float32 in ``[0, 1]``; ``valid_mask`` is
``[B, 1, H, W]`` float32 (1 = usable pixel); ``label`` is ``[B]`` int64;
``path`` is a list of source-image paths relative to the data root.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from src.data import transforms
from src.utils.config import (
    resolve_data_root,
    resolve_manifests_dir,
    resolve_patch_index_dir,
)
from src.utils.seed import make_generator, seed_worker

PATCH_INDEX_COLUMNS = (
    "path",
    "label",
    "subset",
    "object_name",
    "filename",
    "tile_y",
    "tile_x",
    "split",
)
SPLITS = ("train", "val", "test")


class DatasetError(RuntimeError):
    """Manifests are missing or no usable patches were produced."""


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def manifest_path(split: str, config: dict) -> Path:
    return resolve_manifests_dir(config) / f"{split}.csv"


def patch_index_path(split: str, config: dict) -> Path:
    return resolve_patch_index_dir(config) / f"{split}.csv"


def build_patch_index(split: str, config: dict, *, force: bool = False) -> Path:
    """Tile every manifest image and write the kept-tile index for ``split``."""
    index_path = patch_index_path(split, config)
    if index_path.is_file() and not force:
        return index_path

    manifest = manifest_path(split, config)
    if not manifest.is_file():
        raise DatasetError(
            f"{manifest} is missing; run `python -m src.data.split` first"
        )

    data = config["data"]
    data_root = resolve_data_root(config)
    tile_size = int(data["image_size"])
    stride = int(data.get("tile_stride") or tile_size)
    masking = bool(data["masking"])
    max_invalid = float(data["max_invalid_fraction"])

    rows = _read_csv(manifest)
    kept: list[dict] = []
    small_images: list[str] = []
    total_tiles = 0

    for row in tqdm(rows, desc=f"index {split}", unit="img", leave=True):
        image_path = data_root / row["path"]
        try:
            gray = transforms.read_grayscale(image_path)
        except transforms.TransformError as exc:
            raise DatasetError(f"failed to read {image_path}: {exc}") from exc

        mask = transforms.valid_mask(gray) if masking else None
        coords = transforms.tile_coords(
            gray.shape[0], gray.shape[1], tile_size, stride
        )
        if not coords:
            small_images.append(row["path"])
            continue

        total_tiles += len(coords)
        for y, x in coords:
            if masking and not transforms.patch_is_usable(
                mask[y : y + tile_size, x : x + tile_size], max_invalid
            ):
                continue
            kept.append(
                {
                    "path": row["path"],
                    "label": row["label"],
                    "subset": row["subset"],
                    "object_name": row["object_name"],
                    "filename": row["filename"],
                    "tile_y": y,
                    "tile_x": x,
                    "split": split,
                }
            )

    if small_images:
        print(
            f"warning: {len(small_images)} image(s) smaller than the {tile_size}px "
            f"tile were skipped, e.g. {small_images[0]}"
        )
    if not kept:
        raise DatasetError(
            f"no usable {tile_size}px patches for split {split}; "
            "check image_size and max_invalid_fraction"
        )

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PATCH_INDEX_COLUMNS)
        writer.writeheader()
        writer.writerows(kept)

    dropped = 1.0 - len(kept) / max(total_tiles, 1)
    print(
        f"{split}: {len(rows)} images -> {len(kept)}/{total_tiles} tiles kept "
        f"({dropped:.1%} filtered) -> {index_path}"
    )
    return index_path


class ImageGroupedSampler(Sampler[int]):
    """Shuffle patches grouped by source image.

    Decoding a 2448x2050 PNG dominates the per-patch cost, so consecutive
    samples share the dataset's image cache instead of thrashing it. The image
    order and the order inside each image change every epoch (seed + epoch) but
    are reproducible for a fixed seed.
    """

    def __init__(self, paths: list[str], seed: int):
        self._groups: dict[str, list[int]] = defaultdict(list)
        for index, path in enumerate(paths):
            self._groups[path].append(index)
        self._keys = sorted(self._groups)
        self._seed = int(seed)
        self._length = len(paths)
        self._epoch = 0

    def __len__(self) -> int:
        return self._length

    def __iter__(self):
        self._epoch += 1
        rng = random.Random(self._seed + self._epoch)
        keys = list(self._keys)
        rng.shuffle(keys)
        for key in keys:
            indices = list(self._groups[key])
            rng.shuffle(indices)
            yield from indices


def collate_patches(batch):
    """Stack tensor columns, keep ``path`` (and other strings) as a list."""
    first = batch[0]
    if isinstance(first, torch.Tensor):
        return [torch.stack(list(batch))]
    columns = list(zip(*batch))
    result = []
    for column in columns:
        if isinstance(column[0], torch.Tensor):
            result.append(torch.stack(list(column)))
        else:
            result.append(list(column))
    return result


class PatchDataset(Dataset):
    """One tile = one sample, read from the cached patch index."""

    def __init__(
        self,
        split: str,
        config: dict,
        *,
        rebuild: bool = False,
        limit_images: int = 0,
        limit_patches: int = 0,
    ):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.split = split
        self.config = config
        self.data = config["data"]
        self.data_root = resolve_data_root(config)
        self.tile_size = int(self.data["image_size"])
        self.masking = bool(self.data["masking"])
        self.train = split == "train"

        index_path = build_patch_index(split, config, force=rebuild)
        rows = _read_csv(index_path)

        if limit_images > 0:
            wanted = []
            seen = set()
            for row in rows:
                if row["path"] not in seen:
                    if len(seen) >= limit_images:
                        break
                    seen.add(row["path"])
                wanted.append(row)
            rows = wanted
        if limit_patches > 0:
            rows = rows[:limit_patches]
        if not rows:
            raise DatasetError(f"patch index for {split} is empty")

        self.rows = rows
        self._cache: dict[str, np.ndarray] = {}
        self._cache_order: list[str] = []
        self._cache_size = max(1, int(self.data.get("image_cache", 4)))
        self._rng: np.random.Generator | None = None

    def __len__(self) -> int:
        return len(self.rows)

    def _load_image(self, relative_path: str) -> np.ndarray:
        cached = self._cache.get(relative_path)
        if cached is not None:
            return cached
        gray = transforms.read_grayscale(self.data_root / relative_path)
        self._cache[relative_path] = gray
        self._cache_order.append(relative_path)
        if len(self._cache_order) > self._cache_size:
            self._cache.pop(self._cache_order.pop(0), None)
        return gray

    def _generator(self) -> np.random.Generator:
        if self._rng is None:
            seed = torch.initial_seed() % 2**32
            self._rng = np.random.default_rng(seed)
        return self._rng

    def __getitem__(self, index: int):
        row = self.rows[index]
        gray = self._load_image(row["path"])
        y, x = int(row["tile_y"]), int(row["tile_x"])
        patch = transforms.crop_tile(gray, y, x, self.tile_size)

        mask_patch = None
        if self.masking:
            mask_patch = transforms.valid_mask(patch)
        if self.data.get("denoise"):
            patch = transforms.denoise(patch)

        patch = transforms.local_normalize(
            patch,
            str(self.data.get("local_normalization", "none")),
            float(self.data.get("gaussian_sigma", 32.0)),
        )
        if self.train and self.data.get("augment"):
            patch, mask_patch = transforms.augment_patch(
                patch, mask_patch, self._generator()
            )

        image = torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0)
        if self.masking:
            mask_tensor = torch.from_numpy(
                np.ascontiguousarray(mask_patch)
            ).unsqueeze(0).float()

        if self.split == "test":
            label = torch.tensor(int(row["label"]), dtype=torch.long)
            if self.masking:
                return image, mask_tensor, label, row["path"]
            return image, label, row["path"]
        if self.masking:
            return image, mask_tensor
        return image


def get_dataloader(
    split: str,
    config: dict,
    *,
    rebuild_index: bool = False,
) -> DataLoader:
    """Return the DataLoader for ``split`` per the PLAN.md 2.2 contract."""
    train_cfg = config["train"]
    limit_images = int(train_cfg.get("overfit_images", 0)) if split == "train" else 0
    limit_patches = (
        int(train_cfg.get("limit_train_patches", 0)) if split == "train" else 0
    )

    dataset = PatchDataset(
        split,
        config,
        rebuild=rebuild_index,
        limit_images=limit_images,
        limit_patches=limit_patches,
    )
    data = config["data"]
    common = dict(
        batch_size=int(data["batch_size"]),
        num_workers=int(data["num_workers"]),
        pin_memory=bool(data["pin_memory"]) and torch.cuda.is_available(),
        worker_init_fn=seed_worker,
        collate_fn=collate_patches,
        persistent_workers=int(data["num_workers"]) > 0,
    )

    if split == "train":
        sampler = ImageGroupedSampler(
            [row["path"] for row in dataset.rows], int(config["seed"])
        )
        return DataLoader(dataset, sampler=sampler, **common)
    return DataLoader(
        dataset,
        shuffle=False,
        generator=make_generator(int(config["seed"])),
        **common,
    )
