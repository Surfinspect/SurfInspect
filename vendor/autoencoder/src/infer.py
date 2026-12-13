"""Reconstruction-error heatmaps for a single uploaded image (PLAN.md 3.3).

Turns one plate photo into a stitched per-pixel error map and a figure:

    input | reconstruction | error heatmap        (+ ground truth, when known)

Design rules (PLAN.md 2.2):

* the model, tile size, stride, mask threshold, normalization and denoise flag
  all come from ``ckpt["config"]`` - never from the code-level defaults - so an
  old checkpoint is always preprocessed the way it was trained;
* preprocessing reuses :mod:`src.data.transforms` in exactly the
  ``PatchDataset`` order (mask on the raw tile, then denoise, then local
  normalization, no augmentation), and tiles above ``max_invalid_fraction`` are
  dropped exactly as ``build_patch_index`` does;
* the colour scale is the *fixed* ``ckpt["calibration"]["vmax_default"]`` from
  the clean-val distribution, so a clean image cannot be stretched to look
  defective.

Usage:
    python -m src.infer --checkpoint runs/<run_id>/best.pt --image plate.png
    python -m src.infer --checkpoint runs/<run_id> --image a.png --image b.png \
        --stride 128 --out runs/<run_id>/infer
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import transforms  # noqa: E402
from src.models.autoencoder import reconstruct  # noqa: E402
from src.utils.checkpoint import (  # noqa: E402
    CheckpointError,
    checkpoint_config,
    load_checkpoint,
    model_from_checkpoint,
    quantile_key,
    resolve_checkpoint_path,
)
from src.utils.config import (  # noqa: E402
    pick_device,
    resolve_data_root,
    resolve_processed_root,
)

DEFAULT_CMAP = "magma"
DEFAULT_OVERLAY_ALPHA = 0.6


class InferError(RuntimeError):
    """The uploaded image or the inference request cannot be satisfied."""


@dataclass
class ScoreResult:
    """Stitched maps for one image; ``NaN`` marks pixels that were not scored."""

    error_map: np.ndarray
    reconstruction: np.ndarray
    coverage: np.ndarray
    tile_errors: list[float]
    tiles_scored: int
    tiles_dropped: int
    shape: tuple[int, int]

    @property
    def scored_pixels(self) -> int:
        return int(np.count_nonzero(self.coverage > 0))

    def summary(self) -> str:
        covered = np.isfinite(self.error_map)
        if not covered.any():
            return f"{self.shape[0]}x{self.shape[1]} image: no scoreable pixels"
        values = self.error_map[covered]
        return (
            f"{self.shape[0]}x{self.shape[1]} image: "
            f"{self.tiles_scored} tiles scored, {self.tiles_dropped} dropped, "
            f"error mean={values.mean():.4g} p99={np.percentile(values, 99):.4g} "
            f"max={values.max():.4g}"
        )


def preprocess_tile(raw_patch: np.ndarray, data: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one raw ``uint8`` tile exactly as ``PatchDataset`` does.

    Order matters and mirrors ``src/data/dataset.py``: the valid mask is taken on
    the *raw* tile, then denoise, then local normalization. Training never
    augments val/test tiles, so neither does inference.
    """
    mask = transforms.valid_mask(raw_patch)
    patch = raw_patch
    if data.get("denoise"):
        patch = transforms.denoise(patch)
    patch = transforms.local_normalize(
        patch,
        str(data["local_normalization"]),
        float(data["gaussian_sigma"]),
    )
    image = torch.from_numpy(np.ascontiguousarray(patch)).unsqueeze(0)
    mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).float()
    return image, mask_tensor


def score_image(
    model: torch.nn.Module,
    gray: np.ndarray,
    config: dict,
    device,
    *,
    tile_stride: int | None = None,
    keep_all_tiles: bool = False,
) -> ScoreResult:
    """Tile ``gray``, reconstruct each tile and stitch the error into one map."""
    data = config["data"]
    tile_size = int(data["image_size"])
    stride = int(data["tile_stride"]) if tile_stride is None else int(tile_stride)
    masking = bool(data["masking"])
    max_invalid = float(data["max_invalid_fraction"])

    height, width = gray.shape
    coords = transforms.tile_coords(height, width, tile_size, stride)
    if not coords:
        raise InferError(
            f"image {width}x{height} is smaller than the {tile_size}px tile; "
            "prepare_image() upscales such inputs before scoring"
        )

    error_sum = np.zeros((height, width), dtype=np.float32)
    recon_sum = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    tile_errors: list[float] = []
    dropped = 0
    scored = 0

    model.eval()
    with torch.no_grad():
        for y, x in coords:
            raw_patch = transforms.crop_tile(gray, y, x, tile_size)
            image, mask_tensor = preprocess_tile(raw_patch, data)

            if masking:
                if not keep_all_tiles and not transforms.patch_is_usable(
                    mask_tensor[0].numpy(), max_invalid
                ):
                    dropped += 1
                    continue
                weight = mask_tensor[0].numpy()
            else:
                weight = np.ones((tile_size, tile_size), dtype=np.float32)

            x_hat = model(image.unsqueeze(0).to(device))
            difference = (x_hat[0] - image.to(device)) ** 2
            tile_error = difference[0].cpu().numpy().astype(np.float32)
            tile_recon = x_hat[0, 0].cpu().numpy().astype(np.float32)

            error_sum[y : y + tile_size, x : x + tile_size] += tile_error * weight
            recon_sum[y : y + tile_size, x : x + tile_size] += tile_recon * weight
            coverage[y : y + tile_size, x : x + tile_size] += weight
            scored += 1

            valid = float(weight.sum())
            if valid > 0:
                tile_errors.append(float((tile_error * weight).sum() / valid))

    error_map = np.full((height, width), np.nan, dtype=np.float32)
    reconstruction = np.full((height, width), np.nan, dtype=np.float32)
    covered = coverage > 0
    np.divide(error_sum, coverage, out=error_map, where=covered)
    np.divide(recon_sum, coverage, out=reconstruction, where=covered)

    return ScoreResult(
        error_map=error_map,
        reconstruction=reconstruction,
        coverage=coverage,
        tile_errors=tile_errors,
        tiles_scored=scored,
        tiles_dropped=dropped,
        shape=(height, width),
    )


def resolve_vmax(
    calibration: dict, *, vmax: float | None = None, percentile: float | None = None
) -> float:
    """Pick the fixed colour scale from the checkpoint calibration."""
    if vmax is not None:
        return float(vmax)
    if percentile is None:
        if calibration.get("vmax_default") is None:
            raise CheckpointError(
                "checkpoint calibration has no vmax_default; re-run src.calibrate"
            )
        return float(calibration["vmax_default"])
    quantiles = calibration.get("pixel_error_quantiles") or {}
    key = quantile_key(percentile)
    if key not in quantiles:
        raise CheckpointError(
            f"calibration has no p{key} quantile; stored: {sorted(quantiles)}"
        )
    return float(quantiles[key])


def load_for_inference(checkpoint_path, device=None):
    """Load the model, config and calibration the inference path needs.

    ``checkpoint_path`` may be a ``best.pt`` file or a run directory.
    """
    resolved = resolve_checkpoint_path(checkpoint_path)
    checkpoint = load_checkpoint(resolved)
    config = checkpoint_config(checkpoint)
    calibration = checkpoint.get("calibration")
    if not isinstance(calibration, dict):
        raise CheckpointError(
            f"{resolved} has no calibration; run "
            f"`python -m src.calibrate --checkpoint {resolved}` first"
        )
    resolved_device = pick_device(config, device)
    model, _ = model_from_checkpoint(checkpoint, resolved_device)
    return model, config, calibration, resolved_device


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Map a non-8-bit upload onto the 8-bit range the model was trained on."""
    print(f"warning: converting {image.dtype} image to 8-bit like the training data")
    values = image.astype(np.float32)
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    scaled = (values - low) / (high - low) * 255.0
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def read_uploaded_image(path: str | Path) -> np.ndarray:
    """Read any grayscale/RGB/16-bit file as ``uint8`` grayscale."""
    source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if source is None:
        raise InferError(f"could not read image: {path}")
    if source.ndim == 3:
        if source.shape[2] == 4:
            source = cv2.cvtColor(source, cv2.COLOR_BGRA2GRAY)
        elif source.shape[2] == 3:
            source = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        elif source.shape[2] == 1:
            source = source[:, :, 0]
        else:
            raise InferError(f"unsupported channel count {source.shape[2]} in {path}")
    if source.ndim != 2:
        raise InferError(f"unsupported image shape {source.shape} in {path}")
    if source.dtype != np.uint8:
        source = _to_uint8(source)
    return np.ascontiguousarray(source)


def prepare_image(
    path: str | Path, *, tile_size: int, max_size: int | None = None
) -> np.ndarray:
    """Read an upload and resize it only as far as tiling requires."""
    gray = read_uploaded_image(path)
    height, width = gray.shape

    if max_size and max(height, width) > int(max_size):
        scale = int(max_size) / max(height, width)
        gray = cv2.resize(
            gray,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        print(
            f"note: downscaled {width}x{height} -> "
            f"{gray.shape[1]}x{gray.shape[0]} (max_size={max_size})"
        )

    if min(gray.shape) < tile_size:
        scale = tile_size / min(gray.shape)
        gray = cv2.resize(
            gray,
            (
                max(tile_size, round(gray.shape[1] * scale)),
                max(tile_size, round(gray.shape[0] * scale)),
            ),
            interpolation=cv2.INTER_CUBIC,
        )
        print(
            f"note: upscaled to {gray.shape[1]}x{gray.shape[0]} so it can be "
            f"tiled into {tile_size}px tiles"
        )
    return np.ascontiguousarray(gray)


def load_ground_truth_mask(
    image_path: str | Path,
    data_root: str | Path | None = None,
    processed_root: str | Path | None = None,
) -> np.ndarray | None:
    """Return the ground-truth mask for an image, if one exists.

    Checks:
    1. Fraunhofer layout (``.../Real_defected/segmentation_masks/<object>/<file>``)
    2. Severstal decoded masks (``<processed_root>/masks/<stem>.png``)
    """
    path = Path(image_path)
    parts = list(path.parts)
    if "Real_defected" in parts:
        index = len(parts) - 1 - parts[::-1].index("Real_defected")
        if index + 1 < len(parts) and parts[index + 1] == "images":
            candidate = Path(
                *parts[: index + 1], "segmentation_masks", *parts[index + 2 :]
            )
            if candidate.is_file():
                return cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)

    if data_root:
        candidate = (
            Path(data_root)
            / "Real_defected"
            / "segmentation_masks"
            / path.parent.name
            / path.name
        )
        if candidate.is_file():
            return cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)

    mask_candidates: list[Path] = []
    if processed_root:
        mask_candidates.append(Path(processed_root) / "masks" / f"{path.stem}.png")
    if data_root:
        mask_candidates.append(Path(data_root).parent / "processed" / "masks" / f"{path.stem}.png")
    for candidate in mask_candidates:
        if candidate.is_file():
            return cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)
    return None


def _align_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.shape != shape:
        mask = cv2.resize(
            mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return mask


def render_figure(
    gray: np.ndarray,
    result: ScoreResult,
    *,
    vmax: float,
    gt_mask: np.ndarray | None = None,
    cmap: str = DEFAULT_CMAP,
    overlay_alpha: float = DEFAULT_OVERLAY_ALPHA,
    log_scale: bool = False,
    title: str | None = None,
):
    """Build ``input | reconstruction | heatmap (+ ground truth)``."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize

    panels = 3 + (1 if gt_mask is not None else 0)
    figure, axes = plt.subplots(1, panels, figsize=(4.2 * panels, 4.6), squeeze=False)
    axes = axes[0]

    axes[0].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("input")

    axes[1].imshow(result.reconstruction, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("reconstruction")

    heat_axis = axes[2]
    heat_axis.imshow(gray, cmap="gray", vmin=0, vmax=255)
    heatmap = np.ma.masked_invalid(result.error_map)
    # fully transparent where a pixel could not be scored (ring light / padding)
    color_map = plt.get_cmap(cmap).with_extremes(bad=(0.0, 0.0, 0.0, 0.0))
    if log_scale:
        norm = LogNorm(vmin=max(vmax * 1e-4, 1e-8), vmax=vmax)
    else:
        norm = Normalize(vmin=0.0, vmax=vmax)
    image = heat_axis.imshow(heatmap, cmap=color_map, norm=norm, alpha=overlay_alpha)
    heat_axis.set_title(f"error heatmap\nvmax={vmax:.4g}" + (" (log)" if log_scale else ""))
    figure.colorbar(image, ax=heat_axis, fraction=0.046, pad=0.04)

    if gt_mask is not None:
        truth = _align_mask(gt_mask, gray.shape)
        axes[3].imshow(gray, cmap="gray", vmin=0, vmax=255)
        overlay = np.ma.masked_where(truth <= 0, truth.astype(np.float32))
        axes[3].imshow(
            overlay,
            cmap="autumn",
            alpha=0.5,
            vmin=0.0,
            vmax=max(1.0, float(truth.max())),
        )
        axes[3].set_title("ground truth")

    for axis in axes:
        axis.axis("off")
    if title:
        figure.suptitle(title)
    figure.tight_layout()
    return figure


def save_figure(figure, path: str | Path) -> Path:
    import matplotlib.pyplot as plt

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return output


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a reconstruction-error heatmap for a plate image."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="path to best.pt, or a run directory",
    )
    parser.add_argument(
        "--image",
        action="append",
        required=True,
        help="image to score; repeat for several",
    )
    parser.add_argument("--out", default=None, help="output directory for the PNGs")
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="override the checkpoint tile stride (e.g. 128 for a smoother map)",
    )
    parser.add_argument("--vmax", type=float, default=None, help="fixed colour scale")
    parser.add_argument(
        "--vmax-percentile",
        type=float,
        default=None,
        help="use a different stored clean-val quantile (default: vmax_default)",
    )
    parser.add_argument("--cmap", default=DEFAULT_CMAP)
    parser.add_argument("--alpha", type=float, default=DEFAULT_OVERLAY_ALPHA)
    parser.add_argument("--log", action="store_true", help="log-scaled colour norm")
    parser.add_argument(
        "--keep-all-tiles",
        action="store_true",
        help="score tiles the training pipeline would have dropped",
    )
    parser.add_argument(
        "--ground-truth", default=None, help="path to a ground-truth mask"
    )
    parser.add_argument(
        "--max-size", type=int, default=None, help="downscale uploads larger than this"
    )
    parser.add_argument("--device", default=None, help="auto (default), cpu or cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    import matplotlib

    matplotlib.use("Agg")  # headless: the CLI only writes PNGs

    args = parse_args(argv)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    model, config, calibration, device = load_for_inference(
        checkpoint_path, args.device
    )
    vmax = resolve_vmax(
        calibration, vmax=args.vmax, percentile=args.vmax_percentile
    )
    if args.stride is not None and args.stride != int(config["data"]["tile_stride"]):
        print(
            f"warning: stride {args.stride} deviates from the checkpoint's "
            f"{config['data']['tile_stride']}"
        )

    tile_size = int(config["data"]["image_size"])
    data_root = resolve_data_root(config)
    processed_root = resolve_processed_root(config)
    out_dir = (
        Path(args.out).expanduser()
        if args.out
        else checkpoint_path.parent / "infer"
    )

    print(f"checkpoint: {checkpoint_path}")
    print(f"device:     {device}")
    print(f"vmax:       {vmax:.6g} (fixed, from the clean-val calibration)")

    for image_arg in args.image:
        gray = prepare_image(image_arg, tile_size=tile_size, max_size=args.max_size)
        result = score_image(
            model,
            gray,
            config,
            device,
            tile_stride=args.stride,
            keep_all_tiles=args.keep_all_tiles,
        )
        if args.ground_truth:
            gt_mask = read_uploaded_image(args.ground_truth)
        else:
            gt_mask = load_ground_truth_mask(
                image_arg, data_root, processed_root=processed_root
            )
        figure = render_figure(
            gray,
            result,
            vmax=vmax,
            gt_mask=gt_mask,
            cmap=args.cmap,
            overlay_alpha=args.alpha,
            log_scale=args.log,
            title=Path(image_arg).name,
        )
        output = save_figure(
            figure, out_dir / f"{Path(image_arg).stem}_heatmap.png"
        )
        print(f"{result.summary()}\n  -> {output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
