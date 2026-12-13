"""Decision Fusion Module combining Model A (supervised) and Model B (unsupervised).

Separates:
  1. Already-known defects identified by Model A (ResNet-34 FPN), enriched with
     Model B reconstruction-error corroboration inside each bounding box.
  2. Newly identified defects discovered by Model B (autoencoder error map)
     outside padded Model A known-defect regions via calibrated thresholding
     and connected-component extraction.
"""

from __future__ import annotations

import base64
import io
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from model_a_supervised import ModelInferenceResult
from model_b_autoencoder import AutoencoderInferenceResult


@dataclass(frozen=True)
class FusionConfig:
    """Parameters controlling anomaly extraction and Model A/B decision fusion."""

    calibration_quantile: float = 99.5
    anomaly_threshold: float | None = None
    min_region_area: int = 64
    box_margin_px: int = 8
    corroboration_min_ratio: float = 0.02
    morph_close_size: int = 3
    render_heatmap_overlay: bool = True

    def validate(self) -> None:
        if self.anomaly_threshold is not None and float(self.anomaly_threshold) <= 0:
            raise ValueError("anomaly_threshold must be positive")
        if int(self.min_region_area) < 1:
            raise ValueError("min_region_area must be >= 1")
        if int(self.box_margin_px) < 0:
            raise ValueError("box_margin_px must be >= 0")
        if not (0.0 <= float(self.corroboration_min_ratio) <= 1.0):
            raise ValueError("corroboration_min_ratio must be between 0 and 1")


@dataclass
class CombinedInferenceResult:
    """Standardized per-image output from the Combined (Model A + B + Fusion) flow."""

    model_id: str
    filename: str
    path: str
    status: str
    error: str | None
    image_size: dict[str, int] | None
    decision: str
    num_known_defects: int
    num_novel_defects: int
    num_corroborated_known: int
    known_defects: list[dict[str, Any]]
    novel_defects: list[dict[str, Any]]
    fusion_metadata: dict[str, Any]
    model_a: dict[str, Any]
    model_b: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_quantile_key(quantile: float) -> str:
    return f"{float(quantile):g}"


def resolve_anomaly_threshold(
    calibration: dict[str, Any] | None,
    vmax: float,
    config: FusionConfig,
) -> tuple[float, str]:
    """Resolve the pixel reconstruction-error threshold from override or calibration."""
    if config.anomaly_threshold is not None:
        return float(config.anomaly_threshold), "custom"

    cal = calibration or {}
    quantiles = cal.get("pixel_error_quantiles") or {}
    key = _format_quantile_key(config.calibration_quantile)
    if key in quantiles and quantiles[key] is not None:
        return float(quantiles[key]), f"calibration_p{key}"

    if cal.get("vmax_default") is not None:
        return float(cal["vmax_default"]), "calibration_vmax_default"

    return float(vmax), "vmax"


def align_error_map_to_image(
    error_map: np.ndarray | None,
    target_height: int,
    target_width: int,
) -> np.ndarray | None:
    """Resize Model B's error_map to original image (H, W) without NaN bleeding."""
    if error_map is None:
        return None
    if error_map.shape == (target_height, target_width):
        return error_map.astype(np.float32, copy=False)

    src_h, src_w = error_map.shape[:2]
    interp = (
        cv2.INTER_AREA
        if (target_height < src_h or target_width < src_w)
        else cv2.INTER_LINEAR
    )

    valid_mask = np.isfinite(error_map).astype(np.float32)
    filled = np.where(valid_mask > 0.0, error_map, 0.0).astype(np.float32)

    resized_filled = cv2.resize(filled, (target_width, target_height), interpolation=interp)
    resized_valid = cv2.resize(valid_mask, (target_width, target_height), interpolation=interp)

    aligned = np.full((target_height, target_width), np.nan, dtype=np.float32)
    keep = resized_valid > 0.5
    np.divide(resized_filled, resized_valid, out=aligned, where=keep)
    return aligned


def render_heatmap_overlay_png(
    error_map_orig: np.ndarray | None,
    vmax: float,
    anomaly_threshold: float,
    max_dim: int = 960,
) -> str | None:
    """Render an aligned transparent RGBA magma heatmap overlay for the inspector UI."""
    if error_map_orig is None or error_map_orig.size == 0:
        return None

    import matplotlib

    h, w = error_map_orig.shape[:2]
    scale = min(1.0, float(max_dim) / float(max(h, w)))
    if scale < 1.0:
        out_w = max(1, round(w * scale))
        out_h = max(1, round(h * scale))
        work_map = align_error_map_to_image(error_map_orig, out_h, out_w)
        if work_map is None:
            return None
    else:
        work_map = error_map_orig

    valid = np.isfinite(work_map)
    if not valid.any():
        return None

    cmap = matplotlib.colormaps["magma"]
    safe_vmax = max(float(vmax), float(anomaly_threshold), 1e-12)
    norm = np.zeros_like(work_map, dtype=np.float32)
    norm[valid] = np.clip(work_map[valid] / safe_vmax, 0.0, 1.0)

    rgba_float = cmap(norm)  # (H, W, 4) in [0, 1]
    # Keep background readable while highlighting pixels approaching/exceeding threshold
    above = valid & (work_map >= anomaly_threshold)
    alpha = np.zeros_like(work_map, dtype=np.float32)
    alpha[valid] = 0.30 * np.power(norm[valid], 0.75)
    alpha[above] = 0.72
    rgba_float[..., 3] = alpha

    rgba_u8 = np.clip(rgba_float * 255.0, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgba_u8, mode="RGBA").save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _clamp_box_coords(
    bbox: list[float], width: int, height: int, margin: int = 0
) -> tuple[int, int, int, int]:
    x1 = max(0, int(np.floor(float(bbox[0]))) - margin)
    y1 = max(0, int(np.floor(float(bbox[1]))) - margin)
    x2 = min(width, int(np.ceil(float(bbox[2]))) + margin)
    y2 = min(height, int(np.ceil(float(bbox[3]))) + margin)
    return x1, y1, max(x1, x2), max(y1, y2)


def _enrich_known_defects(
    model_a_detections: list[dict[str, Any]],
    error_map_orig: np.ndarray | None,
    anomaly_mask: np.ndarray | None,
    width: int,
    height: int,
    corroboration_min_ratio: float,
) -> tuple[list[dict[str, Any]], int]:
    """Attach Model B reconstruction-error corroboration metrics to Model A boxes."""
    known_defects: list[dict[str, Any]] = []
    corroborated_count = 0

    for det in model_a_detections:
        item = dict(det)
        item["fusion_label"] = "known_defect"

        if error_map_orig is None or anomaly_mask is None:
            item["corroborated_by_model_b"] = False
            item["model_b_error_mean"] = None
            item["model_b_error_max"] = None
            item["model_b_anomaly_ratio"] = None
            item["model_b_anomalous_pixels"] = 0
            known_defects.append(item)
            continue

        x1, y1, x2, y2 = _clamp_box_coords(det["bbox"], width, height, margin=0)
        if x2 <= x1 or y2 <= y1:
            item["corroborated_by_model_b"] = False
            item["model_b_error_mean"] = None
            item["model_b_error_max"] = None
            item["model_b_anomaly_ratio"] = None
            item["model_b_anomalous_pixels"] = 0
            known_defects.append(item)
            continue

        roi_err = error_map_orig[y1:y2, x1:x2]
        roi_valid = np.isfinite(roi_err)
        valid_count = int(np.count_nonzero(roi_valid))
        if valid_count == 0:
            item["corroborated_by_model_b"] = False
            item["model_b_error_mean"] = None
            item["model_b_error_max"] = None
            item["model_b_anomaly_ratio"] = None
            item["model_b_anomalous_pixels"] = 0
            known_defects.append(item)
            continue

        valid_vals = roi_err[roi_valid]
        roi_anom = anomaly_mask[y1:y2, x1:x2] & roi_valid
        anom_count = int(np.count_nonzero(roi_anom))
        anom_ratio = float(anom_count) / float(valid_count)
        corroborated = anom_count > 0 and (
            anom_ratio >= corroboration_min_ratio or anom_count >= 16
        )
        if corroborated:
            corroborated_count += 1

        item["corroborated_by_model_b"] = bool(corroborated)
        item["model_b_error_mean"] = round(float(valid_vals.mean()), 6)
        item["model_b_error_max"] = round(float(valid_vals.max()), 6)
        item["model_b_anomaly_ratio"] = round(anom_ratio, 4)
        item["model_b_anomalous_pixels"] = anom_count
        known_defects.append(item)

    return known_defects, corroborated_count


def _extract_novel_defects(
    novel_mask: np.ndarray,
    error_map_orig: np.ndarray,
    threshold: float,
    min_region_area: int,
    morph_close_size: int,
) -> list[dict[str, Any]]:
    """Extract connected-component bounding boxes from unmasked Model B anomalies."""
    if not novel_mask.any():
        return []

    work_mask = novel_mask.astype(np.uint8)
    if morph_close_size >= 2:
        kernel = np.ones((morph_close_size, morph_close_size), dtype=np.uint8)
        work_mask = cv2.morphologyEx(work_mask, cv2.MORPH_CLOSE, kernel)
        # Keep strictly within pixels that were valid and unmasked
        work_mask = work_mask & np.isfinite(error_map_orig).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        work_mask, connectivity=8
    )

    candidates: list[dict[str, Any]] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_region_area:
            continue

        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])

        comp_mask = (labels == label_id) & np.isfinite(error_map_orig)
        if not comp_mask.any():
            continue
        vals = error_map_orig[comp_mask]
        err_mean = float(vals.mean())
        err_max = float(vals.max())
        err_p95 = float(np.percentile(vals, 95))
        severity = err_max / max(float(threshold), 1e-12)

        cx, cy = centroids[label_id]
        candidates.append(
            {
                "id": 0,  # Assigned after sorting
                "class_name": "novel_anomaly",
                "fusion_label": "newly_identified_defect",
                "source_model": "model_b",
                "bbox": [float(x), float(y), float(x + w), float(y + h)],
                "area_px": area,
                "centroid": [round(float(cx), 1), round(float(cy), 1)],
                "error_mean": round(err_mean, 6),
                "error_max": round(err_max, 6),
                "error_p95": round(err_p95, 6),
                "severity_ratio": round(float(severity), 3),
            }
        )

    candidates.sort(key=lambda item: (item["error_max"], item["area_px"]), reverse=True)
    for idx, item in enumerate(candidates):
        item["id"] = idx
    return candidates


def fuse_predictions(
    *,
    model_a_result: ModelInferenceResult,
    model_b_result: AutoencoderInferenceResult,
    error_map: np.ndarray | None,
    orig_size: tuple[int, int] | None,
    calibration: dict[str, Any] | None,
    config: FusionConfig,
) -> CombinedInferenceResult:
    """Fuse Model A supervised detections and Model B anomaly map for one image."""
    config.validate()

    a_ok = model_a_result.status == "success"
    b_ok = model_b_result.status == "success" and error_map is not None

    # Determine original image dimensions (prefer Model A since it always records orig size)
    image_size: dict[str, int] | None = None
    if model_a_result.image_size:
        image_size = dict(model_a_result.image_size)
    elif orig_size is not None:
        image_size = {"width": int(orig_size[1]), "height": int(orig_size[0])}
    elif model_b_result.image_size:
        image_size = dict(model_b_result.image_size)

    threshold, threshold_source = resolve_anomaly_threshold(
        calibration=calibration,
        vmax=model_b_result.vmax,
        config=config,
    )

    if not a_ok and not b_ok:
        err_parts = [
            f"Model A: {model_a_result.error}" if model_a_result.error else None,
            f"Model B: {model_b_result.error}" if model_b_result.error else None,
        ]
        combined_err = " | ".join(p for p in err_parts if p) or "Both models failed."
        return CombinedInferenceResult(
            model_id="combined",
            filename=model_a_result.filename or model_b_result.filename,
            path=model_a_result.path or model_b_result.path,
            status="error",
            error=combined_err,
            image_size=image_size,
            decision="error",
            num_known_defects=0,
            num_novel_defects=0,
            num_corroborated_known=0,
            known_defects=[],
            novel_defects=[],
            fusion_metadata={
                "anomaly_threshold": round(threshold, 6),
                "threshold_source": threshold_source,
                "min_region_area": config.min_region_area,
                "box_margin_px": config.box_margin_px,
                "total_anomaly_pixels": 0,
                "suppressed_anomaly_pixels": 0,
                "novel_anomaly_pixels": 0,
            },
            model_a={
                "status": model_a_result.status,
                "error": model_a_result.error,
                "num_detections": 0,
            },
            model_b={
                "status": model_b_result.status,
                "error": model_b_result.error,
                "error_mean": model_b_result.error_mean,
                "error_p99": model_b_result.error_p99,
                "error_max": model_b_result.error_max,
                "vmax": model_b_result.vmax,
                "tiles_scored": model_b_result.tiles_scored,
                "tiles_dropped": model_b_result.tiles_dropped,
                "heatmap_png": model_b_result.heatmap_png,
                "heatmap_overlay_png": None,
            },
        )

    assert image_size is not None
    orig_w = int(image_size["width"])
    orig_h = int(image_size["height"])

    error_map_orig = (
        align_error_map_to_image(error_map, orig_h, orig_w) if b_ok else None
    )
    anomaly_mask = (
        (np.isfinite(error_map_orig) & (error_map_orig >= threshold))
        if error_map_orig is not None
        else None
    )

    known_defects, corroborated_count = _enrich_known_defects(
        model_a_detections=model_a_result.detections if a_ok else [],
        error_map_orig=error_map_orig,
        anomaly_mask=anomaly_mask,
        width=orig_w,
        height=orig_h,
        corroboration_min_ratio=config.corroboration_min_ratio,
    )

    total_anomaly_pixels = 0
    suppressed_anomaly_pixels = 0
    novel_anomaly_pixels = 0
    novel_defects: list[dict[str, Any]] = []

    if anomaly_mask is not None and error_map_orig is not None:
        total_anomaly_pixels = int(np.count_nonzero(anomaly_mask))
        novel_mask = anomaly_mask.copy()

        for det in known_defects:
            mx1, my1, mx2, my2 = _clamp_box_coords(
                det["bbox"], orig_w, orig_h, margin=config.box_margin_px
            )
            if mx2 > mx1 and my2 > my1:
                novel_mask[my1:my2, mx1:mx2] = False

        novel_anomaly_pixels = int(np.count_nonzero(novel_mask))
        suppressed_anomaly_pixels = total_anomaly_pixels - novel_anomaly_pixels

        novel_defects = _extract_novel_defects(
            novel_mask=novel_mask,
            error_map_orig=error_map_orig,
            threshold=threshold,
            min_region_area=config.min_region_area,
            morph_close_size=config.morph_close_size,
        )

    overlay_png = (
        render_heatmap_overlay_png(
            error_map_orig=error_map_orig,
            vmax=model_b_result.vmax,
            anomaly_threshold=threshold,
        )
        if (config.render_heatmap_overlay and error_map_orig is not None)
        else None
    )

    if known_defects and novel_defects:
        decision = "known_and_novel"
    elif known_defects:
        decision = "known_only"
    elif novel_defects:
        decision = "novel_only"
    else:
        decision = "clean"

    status = "success" if (a_ok and b_ok) else "partial_error"
    partial_err = None
    if not a_ok:
        partial_err = f"Model A failed: {model_a_result.error}"
    elif not b_ok:
        partial_err = f"Model B failed: {model_b_result.error}"

    return CombinedInferenceResult(
        model_id="combined",
        filename=model_a_result.filename or model_b_result.filename,
        path=model_a_result.path or model_b_result.path,
        status=status,
        error=partial_err,
        image_size=image_size,
        decision=decision,
        num_known_defects=len(known_defects),
        num_novel_defects=len(novel_defects),
        num_corroborated_known=corroborated_count,
        known_defects=known_defects,
        novel_defects=novel_defects,
        fusion_metadata={
            "anomaly_threshold": round(threshold, 6),
            "threshold_source": threshold_source,
            "min_region_area": config.min_region_area,
            "box_margin_px": config.box_margin_px,
            "total_anomaly_pixels": total_anomaly_pixels,
            "suppressed_anomaly_pixels": suppressed_anomaly_pixels,
            "novel_anomaly_pixels": novel_anomaly_pixels,
        },
        model_a={
            "status": model_a_result.status,
            "error": model_a_result.error,
            "num_detections": model_a_result.num_detections,
        },
        model_b={
            "status": model_b_result.status,
            "error": model_b_result.error,
            "error_mean": model_b_result.error_mean,
            "error_p99": model_b_result.error_p99,
            "error_max": model_b_result.error_max,
            "vmax": model_b_result.vmax,
            "tiles_scored": model_b_result.tiles_scored,
            "tiles_dropped": model_b_result.tiles_dropped,
            "heatmap_png": model_b_result.heatmap_png,
            "heatmap_overlay_png": overlay_png,
        },
    )
