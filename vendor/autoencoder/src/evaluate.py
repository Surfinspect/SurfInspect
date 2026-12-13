#!/usr/bin/env python3
"""Quantitative evaluation on the held-out test split.

Evaluates a calibrated autoencoder checkpoint against the plate-based ``test``
manifest (held-out ``Real_clean`` plates + ``Real_defected`` plates):

* Preprocessing and tile filtering come strictly from ``ckpt["config"]`` via
  :func:`src.infer.preprocess_tile`, mirroring training and heatmap inference.
* Multiple image-level anomaly score aggregations are computed per image
  (``tile_max``, ``tile_p95``, ``tile_mean``, ``pixel_max``, ``pixel_p995``,
  ``pixel_p99``, ``pixel_mean``), with ``tile_max`` as the default primary score.
* Image-level AUROC, PR-AUC (average precision), FPR@95%TPR, and confusion
  metrics at a leak-free clean-validation quantile threshold (plus an explicit
  ``oracle_best_f1`` upper bound for diagnostics) are saved to
  ``eval_summary.json``, ``per_image_scores.csv``, and ``eval_report.png``.
* Optional streamed pixel-level AUROC/PR-AUC is available via ``--pixel-metrics``
  using a fixed-memory histogram over ``Real_defected`` segmentation masks.

Usage:
    python -m src.evaluate --checkpoint runs/<run_id>/best.pt
    python -m src.evaluate --checkpoint runs/<run_id> --stride 128 --pixel-metrics
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from tqdm import tqdm

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import infer  # noqa: E402
from src.data import split as split_utils  # noqa: E402
from src.data import transforms  # noqa: E402
from src.data.dataset import _read_csv  # noqa: E402
from src.utils.checkpoint import resolve_checkpoint_path  # noqa: E402
from src.utils.config import (  # noqa: E402
    resolve_data_root,
    resolve_manifests_dir,
    resolve_processed_root,
)
from src.utils.logging import git_commit  # noqa: E402

SCORE_METHODS: tuple[str, ...] = (
    "tile_max",
    "tile_p95",
    "tile_mean",
    "pixel_max",
    "pixel_p995",
    "pixel_p99",
    "pixel_mean",
)
DEFAULT_SCORE_METHOD = "tile_max"
DEFAULT_VAL_PERCENTILE = 95.0
PIXEL_HIST_BINS = 100_000
PIXEL_HIST_MAX = 1.0


class EvalError(RuntimeError):
    """Evaluation prerequisites, manifests or label distributions are invalid."""


@dataclass
class ImageEvaluation:
    """Scored metrics and metadata for a single manifest image."""

    split: str
    path: str
    subset: str
    object_name: str
    plate_key: str
    filename: str
    label: int
    tiles_scored: int
    tiles_dropped: int
    scored_fraction: float
    scores: dict[str, float]


def summarize_image_scores(
    tile_errors: list[float], pixel_values: np.ndarray
) -> dict[str, float]:
    """Aggregate per-tile and per-pixel errors into candidate image scores."""
    if not tile_errors or pixel_values.size == 0:
        return {method: float("nan") for method in SCORE_METHODS}

    tiles = np.asarray(tile_errors, dtype=np.float64)
    pixels = np.asarray(pixel_values, dtype=np.float64)
    return {
        "tile_max": float(np.max(tiles)),
        "tile_p95": float(np.percentile(tiles, 95)),
        "tile_mean": float(np.mean(tiles)),
        "pixel_max": float(np.max(pixels)),
        "pixel_p995": float(np.percentile(pixels, 99.5)),
        "pixel_p99": float(np.percentile(pixels, 99)),
        "pixel_mean": float(np.mean(pixels)),
    }


def score_image_batched(
    model: torch.nn.Module,
    gray: np.ndarray,
    config: dict,
    device,
    *,
    tile_stride: int | None = None,
    keep_all_tiles: bool = False,
    batch_size: int | None = None,
) -> infer.ScoreResult:
    """Batched equivalent of :func:`src.infer.score_image` for fast evaluation."""
    data = config["data"]
    tile_size = int(data["image_size"])
    stride = int(data["tile_stride"]) if tile_stride is None else int(tile_stride)
    masking = bool(data["masking"])
    max_invalid = float(data["max_invalid_fraction"])
    effective_batch = int(batch_size or data.get("batch_size") or 32)
    effective_batch = max(1, effective_batch)

    height, width = gray.shape
    coords = transforms.tile_coords(height, width, tile_size, stride)
    if not coords:
        raise infer.InferError(
            f"image {width}x{height} is smaller than the {tile_size}px tile"
        )

    kept_coords: list[tuple[int, int]] = []
    kept_tensors: list[torch.Tensor] = []
    kept_weights: list[np.ndarray] = []
    dropped = 0

    for y, x in coords:
        raw_patch = transforms.crop_tile(gray, y, x, tile_size)
        image, mask_tensor = infer.preprocess_tile(raw_patch, data)
        if masking:
            weight = mask_tensor[0].numpy()
            if not keep_all_tiles and not transforms.patch_is_usable(
                weight, max_invalid
            ):
                dropped += 1
                continue
        else:
            weight = np.ones((tile_size, tile_size), dtype=np.float32)

        kept_coords.append((y, x))
        kept_tensors.append(image)
        kept_weights.append(weight)

    error_sum = np.zeros((height, width), dtype=np.float32)
    recon_sum = np.zeros((height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    tile_errors: list[float] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(kept_tensors), effective_batch):
            stop = start + effective_batch
            batch_x = torch.stack(kept_tensors[start:stop], dim=0).to(device)
            batch_hat = model(batch_x)
            batch_err = ((batch_hat - batch_x) ** 2)[:, 0].cpu().numpy().astype(
                np.float32
            )
            batch_rec = batch_hat[:, 0].cpu().numpy().astype(np.float32)

            for offset in range(len(batch_err)):
                idx = start + offset
                y, x = kept_coords[idx]
                weight = kept_weights[idx]
                tile_error = batch_err[offset]
                tile_recon = batch_rec[offset]

                error_sum[y : y + tile_size, x : x + tile_size] += tile_error * weight
                recon_sum[y : y + tile_size, x : x + tile_size] += tile_recon * weight
                coverage[y : y + tile_size, x : x + tile_size] += weight

                valid = float(weight.sum())
                if valid > 0:
                    tile_errors.append(float((tile_error * weight).sum() / valid))

    error_map = np.full((height, width), np.nan, dtype=np.float32)
    reconstruction = np.full((height, width), np.nan, dtype=np.float32)
    covered = coverage > 0
    np.divide(error_sum, coverage, out=error_map, where=covered)
    np.divide(recon_sum, coverage, out=reconstruction, where=covered)

    return infer.ScoreResult(
        error_map=error_map,
        reconstruction=reconstruction,
        coverage=coverage,
        tile_errors=tile_errors,
        tiles_scored=len(kept_coords),
        tiles_dropped=dropped,
        shape=(height, width),
    )


def _align_binary_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    aligned = infer._align_mask(mask, shape)
    return aligned > 0


def compute_threshold_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict:
    """Compute binary classification metrics at a fixed score threshold."""
    y_pred = (scores >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = (
        int(v)
        for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    )
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "f1": float(f1),
    }


def fpr_at_target_tpr(
    y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95
) -> float:
    """Return the lowest false-positive rate reaching ``target_tpr``."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    hits = np.where(tpr >= target_tpr)[0]
    if hits.size == 0:
        return 1.0
    return float(fpr[hits[0]])


def oracle_best_f1(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Compute the upper-bound F1 threshold directly on test (diagnostic only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    if thresholds.size == 0:
        return compute_threshold_metrics(y_true, scores, float(np.median(scores)))
    p = precision[:-1]
    r = recall[:-1]
    denom = p + r
    f1_scores = np.where(denom > 0, 2.0 * p * r / np.where(denom > 0, denom, 1.0), 0.0)
    best_idx = int(np.argmax(f1_scores))
    return compute_threshold_metrics(y_true, scores, float(thresholds[best_idx]))


def distribution_stats(values: np.ndarray) -> dict[str, float] | None:
    """Summarise a 1D array of finite anomaly scores."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "p50": float(np.percentile(finite, 50)),
        "p95": float(np.percentile(finite, 95)),
        "max": float(np.max(finite)),
    }


def histogram_roc_pr(
    pos_hist: np.ndarray, neg_hist: np.ndarray
) -> dict[str, float] | None:
    """Compute AUROC and PR-AUC from streamed positive/negative histograms."""
    total_pos = float(pos_hist.sum())
    total_neg = float(neg_hist.sum())
    if total_pos <= 0 or total_neg <= 0:
        return None

    pos_desc = pos_hist[::-1]
    neg_desc = neg_hist[::-1]
    tp = np.cumsum(pos_desc)
    fp = np.cumsum(neg_desc)

    tpr = np.concatenate(([0.0], tp / total_pos))
    fpr = np.concatenate(([0.0], fp / total_neg))
    auroc = float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))

    denom = tp + fp
    precision = np.where(denom > 0, tp / np.where(denom > 0, denom, 1.0), 0.0)
    ap = float(np.sum(precision * (pos_desc / total_pos)))
    return {
        "pixel_auroc": auroc,
        "pixel_ap": ap,
        "positive_pixels": int(total_pos),
        "negative_pixels": int(total_neg),
    }


def _evaluate_split_rows(
    rows: list[dict],
    split_name: str,
    model: torch.nn.Module,
    config: dict,
    device,
    data_root: Path,
    *,
    processed_root: Path | None = None,
    tile_stride: int | None = None,
    keep_all_tiles: bool = False,
    batch_size: int | None = None,
    collect_pixel_hist: bool = False,
) -> tuple[list[ImageEvaluation], np.ndarray | None, np.ndarray | None]:
    """Score every image row in a manifest."""
    side_pattern = re.compile(split_utils.DEFAULT_SIDE_PATTERN)
    tile_size = int(config["data"]["image_size"])
    pos_hist = (
        np.zeros(PIXEL_HIST_BINS, dtype=np.float64) if collect_pixel_hist else None
    )
    neg_hist = (
        np.zeros(PIXEL_HIST_BINS, dtype=np.float64) if collect_pixel_hist else None
    )
    edges = (
        np.linspace(0.0, PIXEL_HIST_MAX, PIXEL_HIST_BINS + 1)
        if collect_pixel_hist
        else None
    )

    evaluations: list[ImageEvaluation] = []
    for row in tqdm(rows, desc=f"evaluate {split_name}", unit="img", leave=True):
        rel_path = row["path"]
        image_path = data_root / rel_path
        if not image_path.is_file():
            raise EvalError(f"image listed in {split_name} manifest not found: {image_path}")

        gray = infer.prepare_image(image_path, tile_size=tile_size)
        result = score_image_batched(
            model,
            gray,
            config,
            device,
            tile_stride=tile_stride,
            keep_all_tiles=keep_all_tiles,
            batch_size=batch_size,
        )

        covered = np.isfinite(result.error_map)
        valid_pixels = result.error_map[covered]
        scores = summarize_image_scores(result.tile_errors, valid_pixels)
        scored_fraction = float(covered.mean()) if covered.size > 0 else 0.0

        subset = row.get("subset", "")
        object_name = row.get("object_name", "")
        plate_id = split_utils.plate_key(object_name, side_pattern) if object_name else ""
        full_plate_key = f"{subset}/{plate_id}" if subset and plate_id else object_name

        label = int(row["label"])
        evaluations.append(
            ImageEvaluation(
                split=split_name,
                path=rel_path,
                subset=subset,
                object_name=object_name,
                plate_key=full_plate_key,
                filename=row.get("filename", Path(rel_path).name),
                label=label,
                tiles_scored=result.tiles_scored,
                tiles_dropped=result.tiles_dropped,
                scored_fraction=scored_fraction,
                scores=scores,
            )
        )

        if collect_pixel_hist and covered.any():
            if label == 0:
                gt_mask = np.zeros(gray.shape, dtype=bool)
            else:
                loaded_mask = infer.load_ground_truth_mask(
                    image_path, data_root, processed_root=processed_root
                )
                if loaded_mask is None:
                    continue
                gt_mask = _align_binary_mask(loaded_mask, gray.shape)

            pos_vals = np.clip(
                result.error_map[covered & gt_mask], 0.0, PIXEL_HIST_MAX
            )
            neg_vals = np.clip(
                result.error_map[covered & (~gt_mask)], 0.0, PIXEL_HIST_MAX
            )
            if pos_vals.size > 0:
                pos_hist += np.histogram(pos_vals, bins=edges)[0]
            if neg_vals.size > 0:
                neg_hist += np.histogram(neg_vals, bins=edges)[0]

    return evaluations, pos_hist, neg_hist


def compute_method_metrics(
    y_true: np.ndarray, scores: np.ndarray
) -> dict[str, float]:
    """Compute threshold-free ranking metrics for one scoring method."""
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "ap": float(average_precision_score(y_true, scores)),
        "fpr_at_95_tpr": fpr_at_target_tpr(y_true, scores, 0.95),
    }


def _plate_level_summary(
    evaluations: list[ImageEvaluation], score_method: str
) -> dict | None:
    """Aggregate view-level scores to physical plates (max view score)."""
    grouped: dict[tuple[int, str], list[float]] = defaultdict(list)
    for item in evaluations:
        value = item.scores[score_method]
        if np.isfinite(value):
            grouped[(item.label, item.plate_key)].append(value)

    if not grouped or len(grouped) == len(evaluations):
        return None
    plate_labels = np.array([label for label, _ in grouped], dtype=np.int64)
    plate_scores = np.array([max(vals) for vals in grouped.values()], dtype=np.float64)
    if np.unique(plate_labels).size < 2:
        return None
    return {
        "plates_total": int(plate_labels.size),
        "plates_good": int((plate_labels == 0).sum()),
        "plates_defected": int((plate_labels == 1).sum()),
        "auroc_max_view": float(roc_auc_score(plate_labels, plate_scores)),
        "ap_max_view": float(average_precision_score(plate_labels, plate_scores)),
    }


def render_eval_report(
    y_true: np.ndarray,
    primary_scores: np.ndarray,
    method_metrics: dict[str, dict[str, float]],
    *,
    primary_method: str,
    val_threshold_info: dict | None = None,
    title: str | None = None,
):
    """Build a 4-panel evaluation figure (ROC, PR, distributions, method comparison)."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))
    ax_roc, ax_pr, ax_dist, ax_methods = axes.ravel()

    # 1. ROC Curve
    fpr, tpr, _ = roc_curve(y_true, primary_scores)
    auroc = method_metrics[primary_method]["auroc"]
    ax_roc.plot(fpr, tpr, linewidth=2.0, label=f"{primary_method} (AUROC = {auroc:.4f})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="random")
    if val_threshold_info is not None:
        ax_roc.scatter(
            [val_threshold_info["fpr"]],
            [val_threshold_info["recall"]],
            color="crimson",
            zorder=5,
            label=f"{val_threshold_info['source']} op point",
        )
    ax_roc.set_title("Image-level ROC Curve")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.grid(alpha=0.25)
    ax_roc.legend(loc="lower right", fontsize=9)

    # 2. Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_true, primary_scores)
    ap = method_metrics[primary_method]["ap"]
    baseline_rate = float(np.mean(y_true))
    ax_pr.plot(recall, precision, linewidth=2.0, label=f"{primary_method} (AP = {ap:.4f})")
    ax_pr.axhline(
        baseline_rate,
        linestyle="--",
        color="gray",
        linewidth=1.0,
        label=f"positive rate = {baseline_rate:.2f}",
    )
    if val_threshold_info is not None:
        ax_pr.scatter(
            [val_threshold_info["recall"]],
            [val_threshold_info["precision"]],
            color="crimson",
            zorder=5,
            label="val op point",
        )
    ax_pr.set_title("Image-level Precision-Recall Curve")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.grid(alpha=0.25)
    ax_pr.legend(loc="lower left", fontsize=9)

    # 3. Good vs Defective Score Distribution
    good_scores = primary_scores[y_true == 0]
    bad_scores = primary_scores[y_true == 1]
    bins = np.histogram_bin_edges(primary_scores, bins=25)
    ax_dist.hist(
        good_scores,
        bins=bins,
        alpha=0.65,
        color="steelblue",
        density=True,
        label=f"good (n={good_scores.size})",
    )
    ax_dist.hist(
        bad_scores,
        bins=bins,
        alpha=0.65,
        color="darkorange",
        density=True,
        label=f"defected (n={bad_scores.size})",
    )
    if val_threshold_info is not None:
        ax_dist.axvline(
            val_threshold_info["threshold"],
            color="crimson",
            linestyle="--",
            linewidth=1.5,
            label=f"threshold = {val_threshold_info['threshold']:.4g}",
        )
    ax_dist.set_title(f"Score Distribution ({primary_method})")
    ax_dist.set_xlabel("Anomaly Score")
    ax_dist.set_ylabel("Density")
    ax_dist.grid(alpha=0.25)
    ax_dist.legend(fontsize=9)

    # 4. Aggregation Method Comparison
    methods = list(method_metrics.keys())
    aurocs = [method_metrics[m]["auroc"] for m in methods]
    aps = [method_metrics[m]["ap"] for m in methods]
    positions = np.arange(len(methods))
    width = 0.38
    ax_methods.bar(positions - width / 2, aurocs, width, label="AUROC", color="steelblue")
    ax_methods.bar(positions + width / 2, aps, width, label="AP", color="darkorange")
    ax_methods.set_xticks(positions)
    ax_methods.set_xticklabels(methods, rotation=30, ha="right", fontsize=8.5)
    ax_methods.set_ylim(0.0, 1.08)
    ax_methods.axhline(0.5, linestyle=":", color="gray", linewidth=1.0)
    ax_methods.set_title("Aggregation Method Comparison")
    ax_methods.set_ylabel("Score")
    ax_methods.grid(axis="y", alpha=0.25)
    ax_methods.legend(fontsize=9)

    if title:
        figure.suptitle(title, fontsize=12)
    figure.tight_layout()
    return figure


def _write_per_image_csv(
    path: Path,
    evaluations: list[ImageEvaluation],
    *,
    primary_method: str,
    threshold: float | None,
) -> None:
    fieldnames = [
        "split",
        "path",
        "subset",
        "object_name",
        "plate_key",
        "filename",
        "label",
        "tiles_scored",
        "tiles_dropped",
        "scored_fraction",
        *SCORE_METHODS,
        "pred_val_thresh",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in evaluations:
            score_val = item.scores[primary_method]
            pred = (
                ""
                if threshold is None or not np.isfinite(score_val)
                else int(score_val >= threshold)
            )
            row = {
                "split": item.split,
                "path": item.path,
                "subset": item.subset,
                "object_name": item.object_name,
                "plate_key": item.plate_key,
                "filename": item.filename,
                "label": item.label,
                "tiles_scored": item.tiles_scored,
                "tiles_dropped": item.tiles_dropped,
                "scored_fraction": f"{item.scored_fraction:.6f}",
                **{
                    m: (
                        ""
                        if not np.isfinite(item.scores[m])
                        else f"{item.scores[m]:.8g}"
                    )
                    for m in SCORE_METHODS
                },
                "pred_val_thresh": pred,
            }
            writer.writerow(row)


def _save_error_examples(
    evaluations: list[ImageEvaluation],
    *,
    primary_method: str,
    count: int,
    model: torch.nn.Module,
    config: dict,
    calibration: dict,
    device,
    data_root: Path,
    processed_root: Path | None,
    out_dir: Path,
    tile_stride: int | None,
    keep_all_tiles: bool,
) -> dict[str, list[str]]:
    """Save heatmaps for top false positives (good) and lowest-error defects."""
    if count <= 0:
        return {}
    vmax = infer.resolve_vmax(calibration)
    tile_size = int(config["data"]["image_size"])

    good = sorted(
        (e for e in evaluations if e.label == 0 and np.isfinite(e.scores[primary_method])),
        key=lambda e: e.scores[primary_method],
        reverse=True,
    )[:count]
    hard_defected = sorted(
        (e for e in evaluations if e.label == 1 and np.isfinite(e.scores[primary_method])),
        key=lambda e: e.scores[primary_method],
    )[:count]
    top_defected = sorted(
        (e for e in evaluations if e.label == 1 and np.isfinite(e.scores[primary_method])),
        key=lambda e: e.scores[primary_method],
        reverse=True,
    )[:count]

    saved: dict[str, list[str]] = defaultdict(list)
    groups = (
        ("top_false_positives_good", good),
        ("lowest_score_defected", hard_defected),
        ("highest_score_defected", top_defected),
    )
    for group_name, items in groups:
        group_dir = out_dir / "examples" / group_name
        for rank, item in enumerate(items, start=1):
            image_path = data_root / item.path
            gray = infer.prepare_image(image_path, tile_size=tile_size)
            result = score_image_batched(
                model,
                gray,
                config,
                device,
                tile_stride=tile_stride,
                keep_all_tiles=keep_all_tiles,
            )
            gt_mask = infer.load_ground_truth_mask(
                image_path, data_root, processed_root=processed_root
            )
            title = (
                f"{group_name} #{rank} | {item.object_name}/{item.filename} | "
                f"{primary_method}={item.scores[primary_method]:.4g}"
            )
            fig = infer.render_figure(
                gray, result, vmax=vmax, gt_mask=gt_mask, title=title
            )
            target = group_dir / f"{rank:02d}_{item.object_name}_{Path(item.filename).stem}.png"
            saved[group_name].append(str(infer.save_figure(fig, target)))
    return dict(saved)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    split: str = "test",
    val_split: str | None = "val",
    data_root: str | Path | None = None,
    processed_root: str | Path | None = None,
    manifests_dir: str | Path | None = None,
    score_method: str = DEFAULT_SCORE_METHOD,
    val_percentile: float = DEFAULT_VAL_PERCENTILE,
    threshold: float | None = None,
    tile_stride: int | None = None,
    keep_all_tiles: bool = False,
    batch_size: int | None = None,
    pixel_metrics: bool = False,
    save_examples: int = 0,
    device: str | None = None,
) -> dict:
    """Run full quantitative evaluation on a calibrated checkpoint and save reports."""
    if score_method not in SCORE_METHODS:
        raise EvalError(
            f"unknown score_method {score_method!r}; choose from {SCORE_METHODS}"
        )

    resolved_ckpt = resolve_checkpoint_path(checkpoint_path)
    model, config, calibration, resolved_device = infer.load_for_inference(
        resolved_ckpt, device
    )

    eff_data_root = (
        Path(data_root).expanduser().resolve()
        if data_root is not None
        else resolve_data_root(config)
    )
    eff_processed_root = (
        Path(processed_root).expanduser().resolve()
        if processed_root is not None
        else resolve_processed_root(config)
    )
    eff_manifests_dir = (
        Path(manifests_dir).expanduser().resolve()
        if manifests_dir is not None
        else resolve_manifests_dir(config)
    )
    eval_out = (
        Path(out_dir).expanduser().resolve()
        if out_dir is not None
        else resolved_ckpt.parent / "eval"
    )
    eval_out.mkdir(parents=True, exist_ok=True)

    test_manifest = eff_manifests_dir / f"{split}.csv"
    if not test_manifest.is_file():
        raise EvalError(
            f"manifest not found: {test_manifest}; run `python -m src.data.split` first"
        )
    test_rows = _read_csv(test_manifest)
    if not test_rows:
        raise EvalError(f"manifest is empty: {test_manifest}")

    test_evals, pos_hist, neg_hist = _evaluate_split_rows(
        test_rows,
        split,
        model,
        config,
        resolved_device,
        eff_data_root,
        processed_root=eff_processed_root,
        tile_stride=tile_stride,
        keep_all_tiles=keep_all_tiles,
        batch_size=batch_size,
        collect_pixel_hist=pixel_metrics,
    )

    valid_evals = [
        item for item in test_evals if np.isfinite(item.scores[score_method])
    ]
    unscored_count = len(test_evals) - len(valid_evals)
    if not valid_evals:
        raise EvalError(
            f"no images in {split!r} produced scoreable tiles (all tiles dropped)"
        )

    y_true = np.array([item.label for item in valid_evals], dtype=np.int64)
    if np.unique(y_true).size < 2:
        raise EvalError(
            f"{split!r} must contain both good (label=0) and defected (label=1) images; "
            f"found labels={sorted(set(y_true.tolist()))}"
        )

    method_metrics: dict[str, dict[str, float]] = {}
    for method in SCORE_METHODS:
        vals = np.array([item.scores[method] for item in valid_evals], dtype=np.float64)
        method_metrics[method] = compute_method_metrics(y_true, vals)

    primary_scores = np.array(
        [item.scores[score_method] for item in valid_evals], dtype=np.float64
    )

    val_evals: list[ImageEvaluation] = []
    val_threshold_info: dict | None = None
    if threshold is not None:
        val_threshold_info = {
            **compute_threshold_metrics(y_true, primary_scores, float(threshold)),
            "source": "explicit",
        }
    elif val_split:
        val_manifest = eff_manifests_dir / f"{val_split}.csv"
        if val_manifest.is_file():
            val_rows = _read_csv(val_manifest)
            if any(int(r["label"]) != 0 for r in val_rows):
                raise EvalError(
                    f"{val_split!r} manifest contains defective labels; threshold "
                    "calibration requires a good-only split"
                )
            val_evals, _, _ = _evaluate_split_rows(
                val_rows,
                val_split,
                model,
                config,
                resolved_device,
                eff_data_root,
                tile_stride=tile_stride,
                keep_all_tiles=keep_all_tiles,
                batch_size=batch_size,
                collect_pixel_hist=False,
            )
            val_scores = np.array(
                [
                    item.scores[score_method]
                    for item in val_evals
                    if np.isfinite(item.scores[score_method])
                ],
                dtype=np.float64,
            )
            if val_scores.size > 0:
                derived_thresh = float(np.percentile(val_scores, val_percentile))
                val_threshold_info = {
                    **compute_threshold_metrics(y_true, primary_scores, derived_thresh),
                    "source": f"{val_split}_p{val_percentile:g}",
                    "val_percentile": float(val_percentile),
                    "val_images": int(val_scores.size),
                    "val_score_stats": distribution_stats(val_scores),
                }

    oracle_info = oracle_best_f1(y_true, primary_scores)
    plate_summary = _plate_level_summary(valid_evals, score_method)
    pixel_summary = (
        histogram_roc_pr(pos_hist, neg_hist)
        if pixel_metrics and pos_hist is not None and neg_hist is not None
        else None
    )

    active_threshold = (
        val_threshold_info["threshold"] if val_threshold_info is not None else None
    )
    csv_path = eval_out / "per_image_scores.csv"
    _write_per_image_csv(
        csv_path,
        val_evals + test_evals,
        primary_method=score_method,
        threshold=active_threshold,
    )

    import matplotlib

    matplotlib.use("Agg")
    report_fig = render_eval_report(
        y_true,
        primary_scores,
        method_metrics,
        primary_method=score_method,
        val_threshold_info=val_threshold_info,
        title=f"{resolved_ckpt.parent.name} ({resolved_ckpt.name}) — {split} evaluation",
    )
    report_path = infer.save_figure(report_fig, eval_out / "eval_report.png")

    example_paths = _save_error_examples(
        valid_evals,
        primary_method=score_method,
        count=save_examples,
        model=model,
        config=config,
        calibration=calibration,
        device=resolved_device,
        data_root=eff_data_root,
        processed_root=eff_processed_root,
        out_dir=eval_out,
        tile_stride=tile_stride,
        keep_all_tiles=keep_all_tiles,
    )

    summary = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "dataset": str(config["data"].get("dataset") or "fraunhofer"),
        "checkpoint": str(resolved_ckpt),
        "run_id": resolved_ckpt.parent.name,
        "split": split,
        "images_total": len(test_evals),
        "images_scored": len(valid_evals),
        "images_unscored": unscored_count,
        "images_good": int((y_true == 0).sum()),
        "images_defected": int((y_true == 1).sum()),
        "primary_method": score_method,
        "tile_stride": int(
            tile_stride if tile_stride is not None else config["data"]["tile_stride"]
        ),
        "keep_all_tiles": bool(keep_all_tiles),
        "image_auroc": method_metrics[score_method]["auroc"],
        "image_ap": method_metrics[score_method]["ap"],
        "fpr_at_95_tpr": method_metrics[score_method]["fpr_at_95_tpr"],
        "methods": method_metrics,
        "score_distributions": {
            "good": distribution_stats(primary_scores[y_true == 0]),
            "defected": distribution_stats(primary_scores[y_true == 1]),
        },
        "val_threshold_metrics": val_threshold_info,
        "oracle_best_f1_metrics": oracle_info,
        "plate_level": plate_summary,
        "pixel_level": pixel_summary,
        "calibration_vmax_default": float(calibration["vmax_default"]),
        "artifacts": {
            "summary_json": str(eval_out / "eval_summary.json"),
            "per_image_csv": str(csv_path),
            "report_png": str(report_path),
            "examples": example_paths,
        },
    }
    (eval_out / "eval_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Quantitative anomaly-detection evaluation on the test split."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="path to best.pt, or a run directory",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output directory (default: <checkpoint_dir>/eval)",
    )
    parser.add_argument("--split", default="test", help="evaluation split (default: test)")
    parser.add_argument(
        "--val-split",
        default="val",
        help="clean split used to set the operating threshold (default: val; '' disables)",
    )
    parser.add_argument(
        "--data-root",
        default=None,
        help="override raw data root (default: checkpoint config or $DATA_ROOT/raw)",
    )
    parser.add_argument(
        "--processed",
        default=None,
        help="override processed root (default: checkpoint config or $DATA_ROOT/processed)",
    )
    parser.add_argument(
        "--manifests",
        default=None,
        help="override split manifests dir (default: checkpoint config or $DATA_ROOT/processed/splits)",
    )
    parser.add_argument(
        "--score-method",
        choices=SCORE_METHODS,
        default=DEFAULT_SCORE_METHOD,
        help=f"primary image-level aggregation (default: {DEFAULT_SCORE_METHOD})",
    )
    parser.add_argument(
        "--val-percentile",
        type=float,
        default=DEFAULT_VAL_PERCENTILE,
        help=f"clean-val percentile used as threshold (default: {DEFAULT_VAL_PERCENTILE})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="explicit decision threshold (skips deriving from val)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="override checkpoint tile_stride (e.g. 128 for overlapping evaluation)",
    )
    parser.add_argument(
        "--keep-all-tiles",
        action="store_true",
        help="score tiles that exceed max_invalid_fraction",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="tile batch size during evaluation (default: checkpoint batch_size)",
    )
    parser.add_argument(
        "--pixel-metrics",
        action="store_true",
        help="also compute streamed pixel-level AUROC/AP using Real_defected masks",
    )
    parser.add_argument(
        "--save-examples",
        type=int,
        default=0,
        help="save N example heatmaps per group (top FP, lowest/highest defected)",
    )
    parser.add_argument("--device", default=None, help="auto (default), cpu or cuda")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = evaluate_checkpoint(
        args.checkpoint,
        out_dir=args.out,
        split=args.split,
        val_split=args.val_split or None,
        data_root=args.data_root,
        processed_root=args.processed,
        manifests_dir=args.manifests,
        score_method=args.score_method,
        val_percentile=args.val_percentile,
        threshold=args.threshold,
        tile_stride=args.stride,
        keep_all_tiles=args.keep_all_tiles,
        batch_size=args.batch_size,
        pixel_metrics=args.pixel_metrics,
        save_examples=args.save_examples,
        device=args.device,
    )

    print(
        f"evaluated {summary['checkpoint']} on {summary['split']} "
        f"({summary['images_good']} good, {summary['images_defected']} defected)"
    )
    print(
        f"  primary [{summary['primary_method']}]: "
        f"AUROC={summary['image_auroc']:.4f}  "
        f"AP={summary['image_ap']:.4f}  "
        f"FPR@95TPR={summary['fpr_at_95_tpr']:.4f}"
    )
    if summary["val_threshold_metrics"] is not None:
        m = summary["val_threshold_metrics"]
        print(
            f"  threshold ({m['source']} = {m['threshold']:.5g}): "
            f"acc={m['accuracy']:.4f} prec={m['precision']:.4f} "
            f"rec={m['recall']:.4f} f1={m['f1']:.4f} "
            f"[TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']}]"
        )
    o = summary["oracle_best_f1_metrics"]
    print(
        f"  oracle best-F1 (diagnostic upper bound = {o['threshold']:.5g}): "
        f"f1={o['f1']:.4f} prec={o['precision']:.4f} rec={o['recall']:.4f}"
    )
    if summary["pixel_level"] is not None:
        p = summary["pixel_level"]
        print(
            f"  pixel-level: AUROC={p['pixel_auroc']:.4f}  AP={p['pixel_ap']:.4f}"
        )
    print("  all aggregations:")
    for method, stats in summary["methods"].items():
        print(
            f"    {method:<11} AUROC={stats['auroc']:.4f}  "
            f"AP={stats['ap']:.4f}  FPR@95TPR={stats['fpr_at_95_tpr']:.4f}"
        )
    print(f"  report -> {summary['artifacts']['report_png']}")
    print(f"  scores -> {summary['artifacts']['per_image_csv']}")
    print(f"  json   -> {summary['artifacts']['summary_json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
