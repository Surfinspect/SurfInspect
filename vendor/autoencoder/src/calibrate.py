"""Clean-split error statistics -> checkpoint calibration (PLAN.md 2.2/3.3).

The reconstruction error of a *clean* image is the reference the heatmaps are
scaled against. This module measures that distribution once, over the good-only
validation split, and stores it in the checkpoint as ``ckpt["calibration"]``
together with ``vmax_default`` (the 99.5th percentile). ``src.infer`` then uses a
*fixed* colour scale, so a clean image cannot be stretched to look defective.

Everything is computed exactly from a streamed histogram, so memory stays flat
regardless of the number of validation pixels.

Usage:
    python -m src.calibrate --checkpoint runs/<run_id>/best.pt
    python -m src.calibrate --checkpoint runs/<run_id>          # dir -> best.pt
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import get_dataloader  # noqa: E402
from src.models.autoencoder import reconstruct  # noqa: E402
from src.utils.checkpoint import (  # noqa: E402
    CALIBRATION_FILE,
    CALIBRATION_QUANTILES,
    DEFAULT_VMAX_PERCENTILE,
    CheckpointError,
    build_model,
    load_checkpoint,
    migrate_inference_config,
    quantile_key,
    resolve_checkpoint_path,
    save_checkpoint_atomic,
    validate_inference_config,
)
from src.utils.config import CONFIG_VERSION, pick_device  # noqa: E402
from src.utils.logging import git_commit  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

#: Clean split whose error distribution defines "normal" (PLAN.md 2.3: val = good only).
DEFAULT_SPLIT = "val"
#: Squared errors of ``[0, 1]`` tensors live in ``[0, 1]``, so this is exact.
MAX_SQUARED_ERROR = 1.0
#: Histogram resolution: 1e-6 absolute, ~8 MB - cheap and far finer than needed.
HISTOGRAM_BINS = 1_000_000


def _quantile_from_histogram(histogram: np.ndarray, edges: np.ndarray, percentile: float) -> float:
    """Interpolated percentile from a pre-binned histogram."""
    total = float(histogram.sum())
    if total <= 0:
        raise CheckpointError("cannot take a percentile of an empty histogram")
    target = float(percentile) / 100.0 * total
    cumulative = np.cumsum(histogram)
    index = int(np.searchsorted(cumulative, target, side="left"))
    index = min(index, len(histogram) - 1)
    below = float(cumulative[index - 1]) if index > 0 else 0.0
    count = float(histogram[index])
    fraction = 0.0 if count <= 0 else (target - below) / count
    return float(edges[index] + fraction * (edges[index + 1] - edges[index]))


def _unpack(batch, masking: bool):
    """Split a val-style batch into ``(images, masks)`` (see PLAN.md 2.2)."""
    items = list(batch)
    images = items.pop(0)
    masks = items.pop(0) if masking else None
    return images, masks


def compute_error_stats(
    model: torch.nn.Module,
    loader,
    device,
    masking: bool,
    *,
    split: str,
    quantiles: tuple[float, ...] = CALIBRATION_QUANTILES,
) -> dict:
    """Stream the clean error distribution and summarise it.

    Per-pixel errors are collected on valid pixels only (mask == 1), matching the
    masked reconstruction loss the model was trained with.
    """
    edges = np.linspace(0.0, MAX_SQUARED_ERROR, HISTOGRAM_BINS + 1)
    histogram = np.zeros(HISTOGRAM_BINS, dtype=np.float64)
    total = 0
    total_sum = 0.0
    total_sq = 0.0
    max_error = 0.0
    tile_errors: list[float] = []
    patches = 0

    rows = getattr(loader.dataset, "rows", None)
    images = len({row["path"] for row in rows}) if rows else 0

    model.eval()
    for batch in tqdm(loader, desc=f"calibrate {split}", leave=False):
        batch_images, batch_masks = _unpack(batch, masking)
        batch_images = batch_images.to(device)
        with torch.no_grad():
            _, error = reconstruct(model, batch_images)
        if masking and batch_masks is not None:
            weight = batch_masks.to(device)
            selected = weight > 0.5
            flat = (error * weight)[selected]
            per_tile = (error * weight).flatten(1).sum(1) / weight.flatten(1).sum(1).clamp(min=1.0)
        else:
            flat = error.flatten()
            per_tile = error.flatten(1).mean(1)

        values = (
            flat.clamp(0.0, MAX_SQUARED_ERROR).detach().cpu().numpy().astype(np.float64)
        )
        if values.size == 0:
            continue
        histogram += np.histogram(values, bins=edges)[0]
        total += int(values.size)
        total_sum += float(values.sum())
        total_sq += float((values**2).sum())
        max_error = max(max_error, float(values.max()))
        tile_errors.extend(float(value) for value in per_tile.detach().cpu().tolist())
        patches += int(batch_images.shape[0])

    if total <= 0:
        raise CheckpointError(
            f"no valid pixels found while calibrating on the {split!r} split"
        )

    mean = total_sum / total
    variance = max(total_sq / total - mean * mean, 0.0)
    quantile_values = {
        quantile_key(q): _quantile_from_histogram(histogram, edges, q) for q in quantiles
    }
    vmax_key = quantile_key(DEFAULT_VMAX_PERCENTILE)
    if vmax_key not in quantile_values:
        raise CheckpointError(
            f"quantiles {quantiles} must include the default {DEFAULT_VMAX_PERCENTILE}"
        )

    return {
        "split": split,
        "images": images,
        "patches": patches,
        "valid_pixels": total,
        "histogram_bins": HISTOGRAM_BINS,
        "histogram_max": MAX_SQUARED_ERROR,
        "pixel_error_mean": mean,
        "pixel_error_std": math.sqrt(variance),
        "pixel_error_max": max_error,
        "pixel_error_quantiles": quantile_values,
        "tile_error_mean": float(np.mean(tile_errors)) if tile_errors else None,
        "tile_error_p99": float(np.percentile(tile_errors, 99)) if tile_errors else None,
        "vmax_percentile": DEFAULT_VMAX_PERCENTILE,
        "vmax_default": quantile_values[vmax_key],
        "git_commit": git_commit(),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def write_calibration(
    checkpoint_path: str | Path,
    stats: dict,
    *,
    config: dict | None = None,
    force: bool = False,
    write_json: bool = True,
) -> None:
    """Attach ``stats`` to ``ckpt["calibration"]`` with an atomic, verified re-save."""
    path = Path(checkpoint_path).expanduser()
    checkpoint = load_checkpoint(path)
    if "calibration" in checkpoint and not force:
        raise CheckpointError(
            f"{path} already has a calibration; pass --force to overwrite it"
        )
    payload = dict(checkpoint)
    payload["calibration"] = stats
    if config is None:
        config = dict(payload.get("config") or {})
        config.setdefault("config_version", CONFIG_VERSION)
    payload["config"] = dict(config)
    save_checkpoint_atomic(path, payload, reference=checkpoint)
    if write_json:
        (path.parent / CALIBRATION_FILE).write_text(
            json.dumps(stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def calibrate_checkpoint(
    checkpoint_path: str | Path,
    *,
    split: str = DEFAULT_SPLIT,
    force: bool = True,
    loader=None,
    device=None,
    quantiles: tuple[float, ...] = CALIBRATION_QUANTILES,
) -> dict:
    """Calibrate the checkpoint whose *stored weights* are loaded from disk."""
    path = Path(checkpoint_path).expanduser()
    checkpoint = load_checkpoint(path)
    state = checkpoint.get("model")
    if not isinstance(state, dict) or not state:
        raise CheckpointError("checkpoint has no 'model' state dict")
    raw_config = checkpoint.get("config")
    if not isinstance(raw_config, dict):
        raise CheckpointError("checkpoint has no 'config' mapping")
    # Pre-contract checkpoints lack config_version / model.in_channels; fill only
    # what is unambiguous from the weights, then demand everything else.
    config = migrate_inference_config(raw_config, state)
    validate_inference_config(config, require_version=False)

    masking = bool(config["data"]["masking"])
    resolved_device = pick_device(config, device)
    model = build_model(config, resolved_device)
    model.load_state_dict(state)
    model.eval()
    if loader is None:
        loader = get_dataloader(split, config)
    stats = compute_error_stats(
        model, loader, resolved_device, masking, split=split, quantiles=quantiles
    )
    write_calibration(path, stats, config=config, force=force)
    return stats


def resolve_checkpoint(value: str | Path, which: str) -> Path:
    """Resolve ``--checkpoint`` and refuse a silent last-epoch calibration."""
    path = resolve_checkpoint_path(value, which)
    if path.name == "last.pt" and which != "last":
        raise CheckpointError(
            f"{path} is the last-epoch checkpoint; calibration uses best.pt by "
            "default. Pass --which last to calibrate it explicitly."
        )
    return path


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate a checkpoint against the clean validation split."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="path to best.pt, or a run directory (see --which)",
    )
    parser.add_argument(
        "--which",
        choices=("best", "last"),
        default="best",
        help="checkpoint to use when --checkpoint is a directory (default: best)",
    )
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="clean split (default: val)")
    parser.add_argument("--device", default=None, help="auto (default), cpu or cuda")
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing calibration"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = resolve_checkpoint(args.checkpoint, args.which)
    set_seed(0)

    stats = calibrate_checkpoint(
        path, split=args.split, force=args.force, device=args.device
    )

    print(f"calibrated {path}")
    print(
        f"  split={stats['split']} images={stats['images']} "
        f"patches={stats['patches']} valid_pixels={stats['valid_pixels']:,}"
    )
    print(
        f"  mean={stats['pixel_error_mean']:.6g} "
        f"std={stats['pixel_error_std']:.6g} max={stats['pixel_error_max']:.6g}"
    )
    for key, value in stats["pixel_error_quantiles"].items():
        print(f"  p{key:<5} {value:.6g}")
    print(
        f"  vmax_default (p{stats['vmax_percentile']}) = {stats['vmax_default']:.6g}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
