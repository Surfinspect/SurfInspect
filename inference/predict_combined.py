"""Unified concurrent inference CLI for SurfInspect Combined flow.

Loads both Model A (supervised ResNet-34 FPN) and Model B (unsupervised
autoencoder), executes both models concurrently per image, and applies the
Decision Fusion Module to separate:
  - Already-known defects identified by Model A
  - Newly identified defects discovered by Model B
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import json
import os
import sys
from typing import Iterable

# Ensure sibling imports work regardless of current working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cli_utils import resolve_input_paths  # noqa: E402
from decision_fusion import (  # noqa: E402
    FusionConfig,
    fuse_predictions,
    resolve_anomaly_threshold,
)
from model_a_supervised import SupervisedDefectModel  # noqa: E402
from model_b_autoencoder import AutoencoderAnomalyModel  # noqa: E402
from model_loader import (  # noqa: E402
    DEFAULT_CHECKPOINT_PATH as DEFAULT_MODEL_A_CHECKPOINT,
    load_supervised_model,
)


def _emit(payload: dict, stream: bool) -> None:
    if stream:
        sys.stdout.write(json.dumps(payload) + "\n")
        sys.stdout.flush()


def run_batch(
    image_paths: Iterable[str],
    checkpoint_a: str | None = None,
    checkpoint_b: str | None = None,
    device: str | None = None,
    obj_thresh: float = 0.35,
    nms_thresh: float = 0.4,
    max_dets: int = 100,
    max_size: int | None = None,
    stride: int | None = None,
    calibration_quantile: float = 99.5,
    anomaly_threshold: float | None = None,
    min_region_area: int = 64,
    box_margin_px: int = 8,
    render_panel_heatmap: bool = True,
    render_heatmap_overlay: bool = True,
    stream: bool = False,
) -> dict:
    image_list = list(image_paths)
    total = len(image_list)

    fusion_config = FusionConfig(
        calibration_quantile=calibration_quantile,
        anomaly_threshold=anomaly_threshold,
        min_region_area=min_region_area,
        box_margin_px=box_margin_px,
        render_heatmap_overlay=render_heatmap_overlay,
    )
    fusion_config.validate()

    # Guard stdout during model loading so --stream remains pure NDJSON.
    with contextlib.redirect_stdout(sys.stderr):
        loaded_a = load_supervised_model(
            checkpoint_path=checkpoint_a or DEFAULT_MODEL_A_CHECKPOINT,
            device=device,
        )
        model_a = SupervisedDefectModel(
            detector=loaded_a,
            obj_thresh=obj_thresh,
            nms_thresh=nms_thresh,
            max_dets=max_dets,
        )
        model_b = AutoencoderAnomalyModel(
            checkpoint_path=checkpoint_b,
            device=device,
            max_size=max_size,
            stride=stride,
        )

    resolved_threshold, threshold_source = resolve_anomaly_threshold(
        calibration=model_b.calibration,
        vmax=model_b.vmax,
        config=fusion_config,
    )
    quantiles = (model_b.calibration or {}).get("pixel_error_quantiles") or {}

    _emit(
        {
            "event": "init",
            "total": total,
            "model_id": "combined",
            "device": str(loaded_a.device),
            "device_a": str(loaded_a.device),
            "device_b": str(model_b.device),
            "classes": loaded_a.class_names,
            "vmax": model_b.vmax,
            "calibration_quantiles": quantiles,
            "anomaly_threshold": round(resolved_threshold, 6),
            "threshold_source": threshold_source,
            "min_region_area": fusion_config.min_region_area,
            "box_margin_px": fusion_config.box_margin_px,
        },
        stream=stream,
    )

    results = []
    succeeded = 0
    partial_errors = 0
    failed = 0
    total_known_defects = 0
    total_novel_defects = 0
    total_corroborated_known = 0
    decision_counts = {
        "clean": 0,
        "known_only": 0,
        "novel_only": 0,
        "known_and_novel": 0,
        "error": 0,
    }

    with ThreadPoolExecutor(max_workers=2) as executor:
        for idx, img_path in enumerate(image_list, start=1):
            _emit(
                {
                    "event": "progress",
                    "current": idx,
                    "total": total,
                    "filename": os.path.basename(img_path),
                    "path": img_path,
                    "percent": round((idx - 1) * 100.0 / max(1, total), 1),
                },
                stream=stream,
            )

            future_a = executor.submit(model_a.predict_image, img_path)
            future_b = executor.submit(
                model_b.predict_image_with_map,
                img_path,
                render_heatmap=render_panel_heatmap,
            )

            res_a = future_a.result()
            res_b, error_map, orig_size = future_b.result()

            fused = fuse_predictions(
                model_a_result=res_a,
                model_b_result=res_b,
                error_map=error_map,
                orig_size=orig_size,
                calibration=model_b.calibration,
                config=fusion_config,
            ).to_dict()
            results.append(fused)

            if fused["status"] == "success":
                succeeded += 1
            elif fused["status"] == "partial_error":
                partial_errors += 1
            else:
                failed += 1

            total_known_defects += int(fused["num_known_defects"])
            total_novel_defects += int(fused["num_novel_defects"])
            total_corroborated_known += int(fused["num_corroborated_known"])
            decision = fused["decision"]
            decision_counts[decision] = decision_counts.get(decision, 0) + 1

            _emit(
                {
                    "event": "result",
                    "current": idx,
                    "total": total,
                    "percent": round(idx * 100.0 / max(1, total), 1),
                    "result": fused,
                },
                stream=stream,
            )

    summary = {
        "event": "done",
        "total": total,
        "succeeded": succeeded,
        "partial_errors": partial_errors,
        "failed": failed,
        "total_known_defects": total_known_defects,
        "total_novel_defects": total_novel_defects,
        "total_corroborated_known": total_corroborated_known,
        "decision_counts": decision_counts,
        "model_id": "combined",
        "device": str(loaded_a.device),
        "device_a": str(loaded_a.device),
        "device_b": str(model_b.device),
        "vmax": model_b.vmax,
        "anomaly_threshold": round(resolved_threshold, 6),
        "threshold_source": threshold_source,
    }
    if not stream:
        summary["results"] = results
    _emit(summary, stream=stream)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SurfInspect Combined (Model A + Model B + Decision Fusion) CLI"
    )
    parser.add_argument("--images", nargs="*", help="Explicit image paths to inspect")
    parser.add_argument("--folder", help="Folder containing steel surface images")
    parser.add_argument("--manifest", help="JSON file listing image paths")
    parser.add_argument(
        "--stdin-json",
        action="store_true",
        help="Read JSON image list or {'images': [...]} from stdin",
    )
    parser.add_argument(
        "--checkpoint-a",
        default=DEFAULT_MODEL_A_CHECKPOINT,
        help="Model A supervised detector checkpoint path",
    )
    parser.add_argument(
        "--checkpoint-b",
        default=None,
        help="Model B calibrated autoencoder checkpoint path",
    )
    parser.add_argument("--device", default=None, help="Force 'cpu' or 'cuda'")
    parser.add_argument("--obj-thresh", type=float, default=0.35)
    parser.add_argument("--nms-thresh", type=float, default=0.4)
    parser.add_argument("--max-dets", type=int, default=100)
    parser.add_argument("--max-size", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument(
        "--calibration-quantile",
        type=float,
        default=99.5,
        help="Clean-val calibration quantile for Model B anomaly threshold (e.g. 99, 99.5, 99.9)",
    )
    parser.add_argument(
        "--anomaly-threshold",
        type=float,
        default=None,
        help="Explicit pixel error threshold override (takes precedence over --calibration-quantile)",
    )
    parser.add_argument(
        "--min-region-area",
        type=int,
        default=64,
        help="Minimum pixel area in original image coordinates for novel defect boxes",
    )
    parser.add_argument(
        "--box-margin-px",
        type=int,
        default=8,
        help="Pixel margin around Model A boxes when masking known defect regions",
    )
    parser.add_argument(
        "--no-panel-heatmap",
        action="store_true",
        help="Skip generating Model B 3-panel figure PNG to speed up batch runs",
    )
    parser.add_argument(
        "--no-heatmap-overlay",
        action="store_true",
        help="Skip generating aligned RGBA heatmap overlay PNG",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Emit JSON lines for init/progress/result/done events",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        image_paths = resolve_input_paths(args)
        if not image_paths:
            raise ValueError(
                "No input images provided. Use --images, --folder, --manifest, or --stdin-json."
            )
        summary = run_batch(
            image_paths=image_paths,
            checkpoint_a=args.checkpoint_a,
            checkpoint_b=args.checkpoint_b,
            device=args.device,
            obj_thresh=args.obj_thresh,
            nms_thresh=args.nms_thresh,
            max_dets=args.max_dets,
            max_size=args.max_size,
            stride=args.stride,
            calibration_quantile=args.calibration_quantile,
            anomaly_threshold=args.anomaly_threshold,
            min_region_area=args.min_region_area,
            box_margin_px=args.box_margin_px,
            render_panel_heatmap=not args.no_panel_heatmap,
            render_heatmap_overlay=not args.no_heatmap_overlay,
            stream=args.stream,
        )
        if not args.stream:
            sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return 0
    except Exception as exc:
        err_payload = {"event": "fatal_error", "error": str(exc)}
        if args.stream:
            _emit(err_payload, stream=True)
        else:
            sys.stderr.write(json.dumps(err_payload) + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
